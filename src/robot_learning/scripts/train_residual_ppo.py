"""Train bounded PPO corrections to a frozen Pioneer policy on a scored MuJoCo scene."""

import argparse
import hashlib
import json
import math
from functools import partial
from pathlib import Path
from shutil import copy2

import gymnasium as gym
import mujoco
import numpy as np
import torch
from humanoid_mujoco_scenes import list_scenes, scene_success
from humanoid_robot_learning.recording.schema import ARM_SETS
from humanoid_robot_learning.sim.evaluate import (
    ACTION_DIM, CONTROL_DT, HOLD_S, SceneEnv, SeededNoise, _queued_actions, load_policy, predict_scene_action,
    training_task, wilson,
)
from humanoid_robot_learning.sim.residual_selection import (
    BENCHMARK_DEVELOPMENT_TRIALS, BENCHMARK_EVALUATION_TRIALS, BENCHMARK_MIN_SUCCESS_RATE, MAX_SUCCESS_MOTION_COST,
    benchmark_motion_key, benchmark_result, compare_trials, passes_gate, prefer_checkpoint, success_motion_cost,
)
from pioneer_humanoid.arm_8dof_params import LEFT_EE_BODY, RIGHT_EE_BODY
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

DEFAULT_SCENE = "rubiks_markers"
ROLLOUT_STEPS = 1024
TRAINING_LAYOUT_START = 100_000
SUCCESS_BONUS = 6.0
WRIST_COST_PER_CM = 0.002
JOINT_COST_PER_RAD = 0.01
MOTION_GAINS = (1.0, 0.5, 0.25, 0.125)
BENCHMARK_CONFIG_KEYS = ("scene", "arms", "task", "fps", "max_seconds", "arm_jitter_deg")


class ResidualEnv(gym.Env):
    """The frozen policy drives the task. PPO observes its command, proprioception and scene progress."""

    def __init__(self, policy_path, device, *, scene, arms, task, fps, max_seconds, arm_jitter_deg,
                 wrist_cost_per_cm, joint_cost_per_rad, training_layout_count=None):
        self.device = torch.device(device)
        self.wrist_cost_per_cm = wrist_cost_per_cm
        self.joint_cost_per_rad = joint_cost_per_rad
        self.motion_dense_fraction = 0.0
        self.fps = fps
        self.max_steps = round(fps * max_seconds)
        self.ctrl_steps = round(1 / (fps * CONTROL_DT))
        self.hold_steps = math.ceil(HOLD_S * self.fps)
        self.arm_jitter_deg = arm_jitter_deg
        self.training_layout_stop = TRAINING_LAYOUT_START + training_layout_count if training_layout_count else 2**31

        policy, self.pre, self.post = load_policy(policy_path, str(self.device))
        cfg = policy.config
        action_dim = len(ARM_SETS[arms]) * ACTION_DIM
        state = (cfg.input_features or {}).get("observation.state")
        action = (cfg.output_features or {}).get("action")
        if action is None or tuple(action.shape) != (action_dim,) or (state is not None and tuple(state.shape) != (action_dim,)):
            raise ValueError(f"--arms {arms} requires {action_dim} values in the policy action and any joint state input.")
        self.policy = SeededNoise(policy.requires_grad_(False))
        self.use_act_queue = (cfg.type == "act" and cfg.temporal_ensemble_coeff is None
                              and not getattr(cfg, "use_relative_actions", False))
        self._layout_plans = {} if (
            cfg.type == "pi05"
            and cfg.n_action_steps >= self.max_steps
            and not getattr(cfg, "use_relative_actions", False)
            and not getattr(cfg, "use_visual_memory", False)
            and not getattr(cfg, "use_proprioceptive_memory", False)
            and not getattr(getattr(cfg, "rtc_config", None), "enabled", False)
        ) else None
        self.task_override = task
        self.dataset_task = training_task(policy_path) if task is None and cfg.type != "act" else None

        cameras = {key.removeprefix("observation.images."): tuple(feature.shape[1:])
                   for key, feature in cfg.image_features.items()}
        self.scene = SceneEnv(scene, cameras, arms=arms)
        model = self.scene.model
        arm_joints = model.actuator_trnid[self.scene.arm_acts, 0]
        self.arm_vel = model.jnt_dofadr[arm_joints]
        ee_bodies = {"left": LEFT_EE_BODY, "right": RIGHT_EE_BODY}
        self.wrists = [model.body(ee_bodies[side]).id for side in self.scene.sides]
        self.residual_limit = np.tile([0.14] * (ACTION_DIM - 1) + [0.30], len(self.scene.sides)).astype(np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (action_dim,), np.float32)
        # State, arm velocity, frozen command, task progress and elapsed fraction.
        observation_dim = 2 * action_dim + len(arm_joints) + 2
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (observation_dim,), np.float32)

    @torch.inference_mode()
    def _policy_action(self) -> np.ndarray:
        if self._plan is not None:
            return self._plan[self.steps]
        # Absolute ACT chunks can reuse queued actions without rendering another frame.
        if self.use_act_queue and self.policy._action_queue:
            action = self.post(self.policy._action_queue.popleft())
        else:
            task = self.task_override or self.instruction or self.dataset_task
            action = predict_scene_action(self.scene, self.policy, self.device, self.pre, self.post, task=task)
        command = action.reshape(-1).cpu().numpy()
        if command.shape != self.action_space.shape or not np.isfinite(command).all():
            raise ValueError("The frozen policy must return one finite command in the selected arm layout.")
        return command

    def _read_progress(self):
        if self.scene.progress is None:
            return 0.0, None
        completed, total, instruction = self.scene.progress(self.scene.model, self.scene.data)
        return float(np.clip(completed / total, 0.0, 1.0)) if total > 0 else 0.0, instruction

    def _observation(self) -> np.ndarray:
        return np.concatenate((
            self.scene.state(), 0.2 * self.scene.data.qvel[self.arm_vel], self.base_action,
            [self.progress, self.steps / self.max_steps],
        )).astype(np.float32)

    def _perturb_arm(self, seed: int):
        scene = self.scene
        home = scene.data.qpos[scene.arm_qpos]
        rng = np.random.default_rng([seed, 3])
        offsets = rng.uniform(-self.arm_jitter_deg, self.arm_jitter_deg, size=len(home))
        arm = np.clip(home + np.deg2rad(offsets), scene.arm_lo, scene.arm_hi)
        scene.data.qpos[scene.arm_qpos] = arm
        scene.data.ctrl[scene.arm_acts] = arm
        mujoco.mj_forward(scene.model, scene.data)
        return {"arm_joint_delta_deg": np.rad2deg(arm - home).tolist()}

    def _start_plan(self, layout, *, repeatable_layout):
        self._plan = None
        if not repeatable_layout or self._layout_plans is None:
            return self._policy_action()
        if layout in self._layout_plans:
            self._plan = self._layout_plans[layout]
            return self._plan[0]
        first = self._policy_action()
        if _queued_actions(self.policy) >= self.max_steps - 1:
            # Both policies start from the same layout and consume one frozen action chunk.
            remaining = [self._policy_action() for _ in range(self.max_steps - 1)]
            self._plan = np.stack([first, *remaining])
            self._layout_plans[layout] = self._plan
        return first

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        layout = options.get("layout_seed")
        repeatable_layout = layout is not None or self.training_layout_stop < 2**31
        if layout is None:
            layout = int(self.np_random.integers(TRAINING_LAYOUT_START, self.training_layout_stop))
        self.scene.reset(layout)
        self.offsets = self._perturb_arm(layout) if self.arm_jitter_deg else {}
        self.steps, self.held_steps = 0, 0
        self.progress, self.instruction = self._read_progress()
        self.best_progress = self.progress
        self.previous_wrist = self.scene.data.xpos[self.wrists]
        self.previous_joints = self.scene.data.qpos[self.scene.arm_qpos]
        self.wrist_travel_cm = 0.0
        self.joint_travel_rad = 0.0
        self.previous_motion_cost = 0.0
        self.policy.reset(layout)
        self.base_action = self._start_plan(layout, repeatable_layout=repeatable_layout)
        return self._observation(), {}

    def step(self, action):
        correction = np.clip(action, -1, 1) * self.residual_limit
        self.scene.step(self.base_action + correction, self.ctrl_steps)
        self.steps += 1
        data = self.scene.data
        wrist = data.xpos[self.wrists]
        joints = data.qpos[self.scene.arm_qpos]
        self.wrist_travel_cm += 100 * float(np.linalg.norm(wrist - self.previous_wrist, axis=1).sum())
        self.joint_travel_rad += float(np.abs(joints - self.previous_joints).sum())
        self.previous_wrist = wrist
        self.previous_joints = joints
        self.held_steps = self.held_steps + 1 if self.scene.success(self.scene.model, data) else 0
        success = self.held_steps >= self.hold_steps
        truncated = not success and self.steps >= self.max_steps

        self.progress, self.instruction = self._read_progress()
        progress_gain = max(0.0, self.progress - self.best_progress)
        self.best_progress += progress_gain
        motion_cost = 0.0
        motion_deduction = 0.0
        if success or self.motion_dense_fraction:
            cost = success_motion_cost(self.wrist_cost_per_cm * self.wrist_travel_cm
                                       + self.joint_cost_per_rad * self.joint_travel_rad)
            dense = self.motion_dense_fraction * (cost - self.previous_motion_cost)
            completion = (1 - self.motion_dense_fraction) * cost if success else 0.0
            motion_deduction = dense + completion
            motion_cost = self.motion_dense_fraction * cost + completion
            self.previous_motion_cost = cost
        reward = 1.5 * progress_gain + SUCCESS_BONUS * success - motion_deduction - 0.002 - 0.01 * np.mean(np.square(action))
        if not (success or truncated):
            self.base_action = self._policy_action()
        info = {"is_success": success, "progress": 1.0 if success else self.progress,
                "elapsed_s": round(float(data.time), 2), "wrist_travel_cm": self.wrist_travel_cm,
                "joint_travel_rad": self.joint_travel_rad, "motion_cost": motion_cost}
        return self._observation(), float(reward), success, truncated, info

    def close(self):
        self.scene.close()


def trial(env, model, seed):
    obs, _ = env.reset(options={"layout_seed": seed})
    predict = partial(deterministic_action, model) if hasattr(model, "predict") else model
    while True:
        action = np.zeros(env.action_space.shape, dtype=np.float32) if predict is None else predict(obs)
        obs, _, done, truncated, info = env.step(action)
        if done or truncated:
            return {"seed": seed, "success": info.pop("is_success"), **info, **env.offsets}


def score(env, model, seeds, label):
    rows = []
    for seed in seeds:
        row = trial(env, model, seed)
        rows.append(row)
        print(json.dumps({"suite": label, **row}), flush=True)
    successes = sum(row["success"] for row in rows)
    print(f"{label}: {successes}/{len(rows)}", flush=True)
    return {"successes": successes, "trial_count": len(rows), "wilson_95": wilson(successes, len(rows)), "trials": rows}


def deterministic_action(model, observation):
    return model.predict(observation, deterministic=True)[0]


def blended_action(normal, reduced, gain, observation):
    reduced_action = deterministic_action(reduced, observation)
    if gain == 1:
        return reduced_action
    normal_action = deterministic_action(normal, observation)
    return normal_action + gain * (reduced_action - normal_action)


def reduced_controller(env, normal, reduced, gain, reversal_damping):
    predict = partial(blended_action, normal, reduced, gain)
    if reversal_damping == 0:
        return predict

    previous = previous_delta = None

    def damped_action(observation):
        nonlocal previous, previous_delta
        action = predict(observation)
        target = env.base_action + action * env.residual_limit
        delta = target - previous if env.steps else np.zeros_like(target)
        if env.steps >= 2:
            # Attenuate alternating joint target changes while keeping the gripper command.
            reversal = previous_delta * delta < 0
            reversal[ACTION_DIM - 1::ACTION_DIM] = False
            action -= reversal_damping * np.where(reversal, delta, 0) / env.residual_limit
        previous, previous_delta = target, delta
        return action

    return damped_action


def new_ppo(env, task_config, *, motion=False):
    model = PPO("MlpPolicy", env, n_steps=ROLLOUT_STEPS, batch_size=128, n_epochs=5,
                learning_rate=1e-4 if motion else 3e-4, target_kl=0.02 if motion else None,
                gamma=0.99, seed=90210, device="cpu", verbose=1,
                policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.25})
    # Begin at zero deterministic correction while keeping stochastic exploration available.
    torch.nn.init.zeros_(model.policy.action_net.weight)
    torch.nn.init.zeros_(model.policy.action_net.bias)
    model.residual_task = task_config
    return model


def train_checkpoints(model, horizon, save_every, output, checkpoint_prefix="residual"):
    checkpoints = []
    for start in range(0, horizon, save_every):
        model.learn(min(save_every, horizon - start), reset_num_timesteps=False)
        path = output / f"{checkpoint_prefix}-{model.num_timesteps}.zip"
        model.save(path)
        checkpoints.append(path)
        print(f"Saved {path}", flush=True)
    return checkpoints


def save_report(path, report):
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(path)


def frozen_policy_fingerprint(path):
    checkpoint = Path(path)
    if not (checkpoint / "model.safetensors").is_file():
        return None
    files = [checkpoint / "config.json", checkpoint / "model.safetensors", *sorted(checkpoint.glob("policy_*"))]
    digest = hashlib.sha256()
    for file in files:
        if file.is_file():
            with file.open("rb") as stream:
                digest.update(file.name.encode())
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def same_benchmark_configuration(source, configuration):
    fingerprint = configuration["base_checkpoint_fingerprint"]
    return (Path(source["base_checkpoint"]).resolve() == Path(configuration["base_checkpoint"])
            and all(source[key] == configuration[key] for key in (*BENCHMARK_CONFIG_KEYS, "policy_type"))
            and source.get("base_checkpoint_fingerprint", fingerprint) == fingerprint)


def benchmark_normal(env, args, task_config, configuration, development_seeds, evaluation_suites):
    selection_seeds = set(development_seeds)
    training_layout_count = args.training_layout_count
    prior_run = args.benchmark_rescore_run or args.benchmark_normal_run
    if prior_run is None:
        model = new_ppo(env, task_config)
        normal_checkpoints = train_checkpoints(model, args.steps, args.save_every, args.output, "normal")
    else:
        source_report = prior_run / "normal.json"
        if args.benchmark_rescore_run is not None or not source_report.exists():
            source_report = prior_run / "benchmark.json"
        source = json.loads(source_report.read_text())
        training_layout_count = source.get("normal_training_layout_count")
        if not same_benchmark_configuration(source, configuration):
            raise ValueError("The normal run must use the same frozen checkpoint and benchmark configuration.")
        name = source["normal_checkpoint"]
        if Path(name).name != name or Path(name).suffix != ".zip":
            raise ValueError("Expected a normal checkpoint filename within the previous run.")
        selection_seeds.update(source.get("normal_selection_seeds", ()))
        selection_seeds.update(row["seed"] for row in source["normal_development"][name]["trials"])
        if any(selection_seeds.intersection(seeds) for seeds in evaluation_suites.values()):
            raise ValueError("Held-out layouts overlap the earlier normal checkpoint selection.")
        checkpoint = prior_run / name
        copied = args.output / checkpoint.name
        copy2(checkpoint, copied)
        normal_checkpoints = [copied]
        print(f"Reusing trained normal checkpoint {checkpoint}.", flush=True)

    normal_development = {}
    for path in normal_checkpoints:
        model = PPO.load(path, device="cpu")
        normal_development[path.name] = score(env, model, development_seeds, f"development/{path.stem}")
    normal_path = max(normal_checkpoints, key=lambda path: normal_development[path.name]["successes"])
    report = {**configuration, "normal_checkpoint": normal_path.name, "normal_development": normal_development,
              "normal_selection_seeds": sorted(selection_seeds), "normal_training_layout_count": training_layout_count}
    save_report(args.output / "normal.json", report)
    return PPO.load(normal_path, device="cpu"), report


def train_benchmark_reduced(env, args, task_config, normal, reference, motion_costs):
    # Calibrate the default deduction to the typical successful path in this scene.
    env.wrist_cost_per_cm = motion_costs["wrist_cost_per_cm"]
    env.joint_cost_per_rad = motion_costs["joint_cost_per_rad"]
    env.motion_dense_fraction = args.motion_dense_fraction
    costs = [
        env.wrist_cost_per_cm * row["wrist_travel_cm"] + env.joint_cost_per_rad * row["joint_travel_rad"]
        for row in reference["trials"] if row["success"]
    ]
    if args.wrist_cost_per_cm is None and args.joint_cost_per_rad is None and costs:
        median_cost = float(np.median(costs))
        if median_cost > 0:
            scale = 0.15 / median_cost
            env.wrist_cost_per_cm *= scale
            env.joint_cost_per_rad *= scale
    print(f"Reduced reward weights {env.wrist_cost_per_cm:.6g} per wrist cm and "
          f"{env.joint_cost_per_rad:.6g} per joint rad.", flush=True)

    reduced = new_ppo(env, task_config, motion=True)
    reduced.policy.load_state_dict(normal.policy.state_dict())
    with torch.no_grad():
        reduced.policy.log_std.clamp_(max=-2.25)
    return train_checkpoints(reduced, args.steps, args.save_every, args.output, "reduced")


def reuse_benchmark_reduced(env, args, previous):
    costs = previous["motion_costs"]
    env.wrist_cost_per_cm = costs["wrist_cost_per_cm"]
    env.joint_cost_per_rad = costs["joint_cost_per_rad"]
    env.motion_dense_fraction = costs.get("dense_fraction", 0.0)
    names = sorted({f"{candidate.split('/')[0]}.zip" for candidate in previous["reduced_development"]})
    if not names or any(not Path(name).stem.removeprefix("reduced-").isdigit()
                        or not name.startswith("reduced-") for name in names):
        raise ValueError("Expected reduced checkpoint filenames within the previous benchmark run.")
    checkpoints = [args.output / name for name in names]
    for path in checkpoints:
        copy2(args.benchmark_rescore_run / path.name, path)
        print(f"Reusing trained reduced checkpoint {path.name}.", flush=True)
    return checkpoints


def train_benchmark_pair(env, args, task_config, development_seeds, evaluation_suites, motion_costs):
    """Train a success-only reference and fine-tune it for reduced travel."""
    configuration = {
        **task_config, "base_checkpoint": str(Path(args.policy).resolve()), "policy_type": env.policy.config.type,
        "base_checkpoint_fingerprint": frozen_policy_fingerprint(args.policy),
        "fps": args.fps, "max_seconds": args.max_seconds, "arm_jitter_deg": args.arm_jitter_deg,
    }
    previous = None
    previous_evaluation_seeds = set()
    if args.benchmark_rescore_run is not None:
        previous = json.loads((args.benchmark_rescore_run / "benchmark.json").read_text())
        if not same_benchmark_configuration(previous, configuration):
            raise ValueError("Rescoring requires the same frozen checkpoint and benchmark configuration.")
        previous_evaluation_seeds.update(previous.get("previous_evaluation_seeds", ()))
        for name in evaluation_suites:
            previous_evaluation_seeds.update(row["seed"] for row in previous["evaluation"][name]["normal"]["trials"])
        if any(previous_evaluation_seeds.intersection(seeds) for seeds in evaluation_suites.values()):
            raise ValueError("Rescoring requires held-out layouts that were not evaluated in earlier runs.")

    normal, normal_report = benchmark_normal(env, args, task_config, configuration, development_seeds, evaluation_suites)
    normal_path = normal_report["normal_checkpoint"]
    reference = normal_report["normal_development"][normal_path]

    print(f"Normal checkpoint {normal_path}.", flush=True)
    if previous is None:
        reduced_checkpoints = train_benchmark_reduced(env, args, task_config, normal, reference, motion_costs)
    else:
        reduced_checkpoints = reuse_benchmark_reduced(env, args, previous)
    reduced_development = {}
    selected = None
    best_key = None
    for path in reduced_checkpoints:
        model = PPO.load(path, device="cpu")
        for gain in args.motion_gains:
            action = reduced_controller(env, normal, model, gain, args.motion_reversal_damping)
            label = f"{path.stem}/gain-{gain:g}"
            result = score(env, action, development_seeds, f"development/{label}")
            comparison = benchmark_result(reference, result)
            reduced_development[label] = {"result": result, "comparison": comparison}
            # Always evaluate a candidate on held-out starts, including when development fails.
            # Failed development candidates remain diagnostics and cannot pass the benchmark.
            if comparison["passed"]:
                key = (0, benchmark_motion_key(comparison), -result["successes"])
            else:
                key = (1, len(comparison["regressions"]), -result["successes"])
            if best_key is None or key < best_key:
                best_key = key
                selected = path, gain, comparison["passed"]

    path, gain, passed_development = selected
    reduced_action = reduced_controller(env, normal, PPO.load(path, device="cpu"), gain, args.motion_reversal_damping)
    selected_reduced = {"checkpoint": path.name, "gain": gain, "reversal_damping": args.motion_reversal_damping,
                        "passed_development": passed_development}

    reduced_costs = env.wrist_cost_per_cm, env.joint_cost_per_rad
    evaluation = {}
    for name, seeds in evaluation_suites.items():
        env.wrist_cost_per_cm = env.joint_cost_per_rad = 0.0
        before = score(env, normal, seeds, f"{name}/normal")
        env.wrist_cost_per_cm, env.joint_cost_per_rad = reduced_costs
        after = score(env, reduced_action, seeds, f"{name}/reduced")
        comparison = benchmark_result(before, after)
        evaluation[name] = {"normal": before, "reduced": after, "comparison": comparison}

    return {
        **normal_report,
        "minimum_success_rate": BENCHMARK_MIN_SUCCESS_RATE,
        "motion_costs": {"wrist_cost_per_cm": env.wrist_cost_per_cm, "joint_cost_per_rad": env.joint_cost_per_rad,
                         "dense_fraction": env.motion_dense_fraction},
        "selected_reduced": selected_reduced, "reduced_development": reduced_development,
        "previous_evaluation_seeds": sorted(previous_evaluation_seeds),
        "reduced_training_layout_count": (args.training_layout_count if previous is None
                                          else previous.get("reduced_training_layout_count")),
        "evaluation": evaluation,
        "passed": passed_development and all(suite["comparison"]["passed"] for suite in evaluation.values()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default=DEFAULT_SCENE, choices=[name for name in list_scenes() if scene_success(name) is not None])
    parser.add_argument("--arms", choices=ARM_SETS, default="left", help="Arm layout of the policy checkpoint")
    parser.add_argument("--policy", required=True, help="LeRobot pretrained_model directory for the selected scene and arms")
    parser.add_argument("--task", help="Language instruction overriding the scene and training dataset instructions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda", help="Device for frozen policy inference")
    parser.add_argument("--fps", type=int, default=25, help="Control rate matching the training data")
    parser.add_argument("--max-seconds", type=float, default=40, help="Episode time limit (default: 40)")
    parser.add_argument("--arm-jitter-deg", type=float, default=0.0, help="Maximum starting joint offset in randomized layouts")
    parser.add_argument("--training-layout-count", type=int,
                        help="Draw PPO training layouts from this many seeds starting at 100000")
    parser.add_argument("--reference-seed", type=int, default=0, help="Layout seed for the zero-correction reference (default: 0)")
    parser.add_argument("--require-reference-success", action="store_true", help="Stop if the zero-correction reference fails the task")
    parser.add_argument("--development-seed", type=int, default=4000,
                        help="First checkpoint selection layout (12 layouts, or 24 with --benchmark-pair)")
    parser.add_argument("--eval-seed", type=int, default=2026, help="First of 40 matched evaluation layouts")
    parser.add_argument("--fresh-seed", type=int, default=8000, help="First of 40 additional evaluation layouts")
    parser.add_argument("--benchmark-pair", action="store_true",
                        help="Train normal and reduced-motion residuals on π0.5 and verify the "
                             f"{BENCHMARK_MIN_SUCCESS_RATE * 100:g}%% benchmark floor")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--benchmark-normal-run", type=Path,
                       help="Reuse the selected trained normal checkpoint from this benchmark directory")
    reuse.add_argument("--benchmark-rescore-run", type=Path,
                       help="Tune blends of an earlier trained pair on development layouts and verify on new held-out layouts")
    parser.add_argument("--motion-gains", type=float, nargs="+",
                        help="Reduced-checkpoint blend factors to compare on development layouts")
    parser.add_argument("--motion-reversal-damping", type=float, default=0.0,
                        help="Fraction of alternating arm target changes to damp in the reduced benchmark policy")
    parser.add_argument("--motion-dense-fraction", type=float, default=0.0,
                        help="Fraction of the reduced benchmark motion cost charged as the arm moves")
    parser.add_argument("--steps", type=int, default=24576, help="Training steps to run, including when fine-tuning")
    parser.add_argument("--save-every", type=int, default=8192)
    parser.add_argument("--optimize-motion", nargs="?", const="selection", default="off",
                        choices=("off", "selection", "reward", "both"),
                        help="Use motion in checkpoint selection, the PPO reward, or both. "
                             "Motion modes protect frozen-policy successes on paired layouts. "
                             "With no value, use selection. With the flag omitted, use success only.")
    parser.add_argument("--wrist-cost-per-cm", type=float,
                        help=f"Reward-mode wrist weight before smoothly bounding the deduction (default: {WRIST_COST_PER_CM})")
    parser.add_argument("--joint-cost-per-rad", type=float,
                        help=f"Reward-mode joint weight before smoothly bounding the deduction (default: {JOINT_COST_PER_RAD})")
    parser.add_argument("--resume-from", type=Path, help="Saved PPO checkpoint to fine-tune for --steps additional steps")
    parser.add_argument("--smoke", action="store_true", help="Run environment checks and one PPO update")
    args = parser.parse_args()
    if args.fps <= 0 or 1 / CONTROL_DT % args.fps:
        parser.error(f"--fps must be a positive divisor of {1 / CONTROL_DT:g} Hz")
    max_seconds = args.max_seconds
    if not math.isfinite(max_seconds) or max_seconds < 1 / args.fps:
        parser.error("--max-seconds must allow at least one control step")
    if not math.isfinite(args.arm_jitter_deg) or args.arm_jitter_deg < 0:
        parser.error("--arm-jitter-deg must be finite and nonnegative")
    if args.training_layout_count is not None and not 0 < args.training_layout_count < 2**31 - TRAINING_LAYOUT_START:
        parser.error("--training-layout-count must cover a positive number of training seeds")
    if args.reference_seed < 0:
        parser.error("--reference-seed must be nonnegative")
    development_count = BENCHMARK_DEVELOPMENT_TRIALS if args.benchmark_pair else 12
    development_seeds = range(args.development_seed, args.development_seed + development_count)
    evaluation_suites = {
        name: range(first, first + BENCHMARK_EVALUATION_TRIALS)
        for name, first in (("matched", args.eval_seed), ("fresh", args.fresh_seed))
    }
    splits = (development_seeds, *evaluation_suites.values())
    if any(split.start < 0 for split in splits) or len(set().union(*splits)) != sum(map(len, splits)):
        parser.error("Development and evaluation layout seed ranges must be nonnegative and disjoint")
    if min(args.steps, args.save_every) < ROLLOUT_STEPS or args.steps % ROLLOUT_STEPS or args.save_every % ROLLOUT_STEPS:
        parser.error(f"step counts must be positive multiples of {ROLLOUT_STEPS}")
    motion_costs = {
        "wrist_cost_per_cm": WRIST_COST_PER_CM if args.wrist_cost_per_cm is None else args.wrist_cost_per_cm,
        "joint_cost_per_rad": JOINT_COST_PER_RAD if args.joint_cost_per_rad is None else args.joint_cost_per_rad,
    }
    if any(not math.isfinite(cost) or cost < 0 for cost in motion_costs.values()):
        parser.error("motion costs must be finite and nonnegative")
    if args.benchmark_pair and (args.resume_from is not None or args.optimize_motion != "off"):
        parser.error("--benchmark-pair trains both modes and cannot be combined with --resume-from or --optimize-motion")
    if args.benchmark_rescore_run is not None:
        if args.training_layout_count is not None:
            parser.error("--training-layout-count applies when training PPO checkpoints")
        if (not args.benchmark_pair or args.benchmark_rescore_run.resolve() == args.output.resolve()
                or args.wrist_cost_per_cm is not None or args.joint_cost_per_rad is not None or args.motion_dense_fraction):
            parser.error("--benchmark-rescore-run requires --benchmark-pair, a separate output directory and the original motion costs")
    if args.benchmark_normal_run is not None and (
            not args.benchmark_pair or args.benchmark_normal_run.resolve() == args.output.resolve()):
        parser.error("--benchmark-normal-run requires --benchmark-pair and a separate output directory")
    if args.motion_gains is not None and (
            not args.benchmark_pair or not all(0 < gain <= 1 for gain in args.motion_gains)
            or len({f"{gain:g}" for gain in args.motion_gains}) != len(args.motion_gains)):
        parser.error("--motion-gains requires --benchmark-pair and distinct gains in (0, 1]")
    args.motion_gains = args.motion_gains or MOTION_GAINS
    if not 0 <= args.motion_reversal_damping <= 1 or (args.motion_reversal_damping and not args.benchmark_pair):
        parser.error("--motion-reversal-damping must be in [0, 1] and requires --benchmark-pair")
    if not 0 <= args.motion_dense_fraction <= 1 or (args.motion_dense_fraction and not args.benchmark_pair):
        parser.error("--motion-dense-fraction must be in [0, 1] and requires --benchmark-pair")
    if args.benchmark_pair and any(split.stop > TRAINING_LAYOUT_START for split in splits):
        parser.error("Benchmark layout seeds must be below 100000 to keep them disjoint from PPO training layouts")
    if args.training_layout_count is not None and any(
            split.start < TRAINING_LAYOUT_START + args.training_layout_count and split.stop > TRAINING_LAYOUT_START
            for split in splits):
        parser.error("Training layouts must be disjoint from development and held-out layouts")
    if args.benchmark_pair and not args.smoke and (args.output / "benchmark.json").exists():
        parser.error("Use a new output directory for another benchmark run")
    initial_costs = motion_costs if args.optimize_motion in ("reward", "both") else dict.fromkeys(motion_costs, 0.0)
    guard_success = args.optimize_motion != "off"
    select_for_motion = args.optimize_motion in ("selection", "both")
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            parser.error(f"PPO checkpoint does not exist: {args.resume_from}")
        if args.output.resolve() == args.resume_from.resolve().parent:
            parser.error("Use a separate output directory when fine-tuning a checkpoint.")

    args.output.mkdir(parents=True, exist_ok=True)
    task_config = {"scene": args.scene, "arms": args.arms, "task": args.task}
    env = ResidualEnv(args.policy, args.device, fps=args.fps, max_seconds=max_seconds,
                      arm_jitter_deg=args.arm_jitter_deg, training_layout_count=args.training_layout_count,
                      **task_config, **initial_costs)
    print(f"Scene: {args.scene}. Arms: {args.arms}. Frozen policy: {env.policy.config.type}", flush=True)
    print(f"Motion optimization: {'paired benchmark' if args.benchmark_pair else args.optimize_motion}. "
          f"Initial reward costs: {initial_costs}", flush=True)
    try:
        if args.benchmark_pair and env.policy.config.type != "pi05":
            parser.error("--benchmark-pair requires a π0.5 checkpoint")
        if not args.benchmark_pair or args.smoke or args.require_reference_success:
            reference = trial(env, None, args.reference_seed)
            print(f"Zero-correction reference: {reference}", flush=True)
            if args.require_reference_success and not reference["success"]:
                raise RuntimeError("The frozen policy failed on the reference layout")
        if args.benchmark_pair and not args.smoke:
            report = train_benchmark_pair(env, args, task_config, development_seeds, evaluation_suites, motion_costs)
            save_report(args.output / "benchmark.json", report)
            print(f"Paired benchmark passed: {report['passed']}", flush=True)
            return 0 if report["passed"] else 1
        if args.smoke:
            check_env(env, warn=True, skip_render_check=True)
        checkpoints = []
        if args.resume_from is None:
            model = new_ppo(env, task_config)
        else:
            model = PPO.load(args.resume_from, env=env, device="cpu")
            if getattr(model, "residual_task", None) != task_config:
                raise ValueError("Resume a residual checkpoint from the same scene, arm layout and task instruction.")
            if not args.smoke:
                # Keep the starting policy eligible if fine-tuning reduces development success.
                path = args.output / f"residual-{model.num_timesteps}.zip"
                model.save(path)
                checkpoints.append(path)

        horizon = ROLLOUT_STEPS if args.smoke else args.steps
        checkpoints.extend(train_checkpoints(model, horizon, args.save_every, args.output))
        if args.smoke:
            reload = PPO.load(checkpoints[0], device="cpu")
            print(f"Reloaded trained rollout: {trial(env, reload, development_seeds.start)}", flush=True)
            return

        # Select on development seeds only, then compare both policies on held-out layouts.
        base_development = score(env, None, development_seeds, "development/base") if guard_success else None
        development = {}
        development_comparisons = {}
        best = None
        for path in checkpoints:
            candidate = PPO.load(path, device="cpu")
            result = score(env, candidate, development_seeds, f"development/{path.stem}")
            development[path.name] = result
            if guard_success:
                comparison = compare_trials(base_development, result)
                eligible = passes_gate(comparison, select_for_motion=select_for_motion)
                development_comparisons[path.name] = {**comparison, "eligible": eligible}
                if not eligible:
                    continue
            if best is None or prefer_checkpoint(result, development[best.name], optimize_motion=select_for_motion):
                best = path
        selected_residual = best.name if best is not None else None
        chosen = PPO.load(best, device="cpu") if best is not None else None
        print(f"Development selection: {selected_residual or 'frozen policy'}", flush=True)
        report = {**task_config, "base_checkpoint": args.policy, "policy_type": env.policy.config.type,
                  "fps": args.fps, "max_seconds": max_seconds, "arm_jitter_deg": args.arm_jitter_deg,
                  "training_layout_count": args.training_layout_count,
                  "optimize_motion": args.optimize_motion, "motion_costs": initial_costs,
                  "resume_from": str(args.resume_from.resolve()) if args.resume_from is not None else None,
                  "selected_residual": selected_residual, "reference": reference,
                  "success_bonus": SUCCESS_BONUS, "max_success_motion_cost": MAX_SUCCESS_MOTION_COST,
                  "corrected_reference": trial(env, chosen, args.reference_seed) if chosen is not None else reference,
                  "base_development": base_development, "development": development,
                  "development_comparisons": development_comparisons, "evaluation": {}}
        for name, seeds in evaluation_suites.items():
            base = score(env, None, seeds, f"{name}/base")
            corrected = score(env, chosen, seeds, f"{name}/corrected") if chosen is not None else base
            comparison = compare_trials(base, corrected)
            passed = None
            if guard_success:
                passed = chosen is not None and passes_gate(comparison, select_for_motion=True)
            report["evaluation"][name] = {"base": base, "corrected": corrected, "comparison": comparison, "passed_gate": passed}
        held_out_passes = all(suite["passed_gate"] for suite in report["evaluation"].values())
        report["recommended_residual"] = selected_residual if not guard_success or held_out_passes else None
        print(f"Recommended after evaluation: {report['recommended_residual'] or 'frozen policy'}", flush=True)
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
