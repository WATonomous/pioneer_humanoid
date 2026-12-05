"""Train bounded PPO corrections to a frozen Pioneer policy on a scored MuJoCo scene."""

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from humanoid_mujoco_scenes import list_scenes, scene_success
from humanoid_robot_learning.recording.schema import ARM_SETS
from humanoid_robot_learning.sim.evaluate import ACTION_DIM, CONTROL_DT, HOLD_S, SceneEnv, SeededNoise, load_policy, training_task, wilson
from humanoid_robot_learning.sim.residual_selection import (
    MAX_SUCCESS_MOTION_COST, compare_trials, passes_gate, prefer_checkpoint, success_motion_cost,
)
from pioneer_humanoid.arm_8dof_params import LEFT_EE_BODY, RIGHT_EE_BODY
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

try:
    from lerobot.common.control_utils import predict_action
except ImportError:
    from lerobot.utils.control_utils import predict_action

DEFAULT_SCENE = "rubiks_markers"
ROLLOUT_STEPS = 1024
SUCCESS_BONUS = 6.0
WRIST_COST_PER_CM = 0.002
JOINT_COST_PER_RAD = 0.01


class ResidualEnv(gym.Env):
    """The frozen policy drives the task. PPO observes its command, proprioception and scene progress."""

    def __init__(self, policy_path, device, *, scene, arms, task, fps, max_seconds, arm_jitter_deg,
                 wrist_cost_per_cm, joint_cost_per_rad):
        self.device = torch.device(device)
        self.wrist_cost_per_cm = wrist_cost_per_cm
        self.joint_cost_per_rad = joint_cost_per_rad
        self.fps = fps
        self.max_steps = round(fps * max_seconds)
        self.ctrl_steps = round(1 / (fps * CONTROL_DT))
        self.arm_jitter_deg = arm_jitter_deg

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
        # Absolute ACT chunks can reuse queued actions without rendering another frame.
        if self.use_act_queue and self.policy._action_queue:
            action = self.post(self.policy._action_queue.popleft())
        else:
            task = self.task_override or self.instruction or self.dataset_task
            action = predict_action(self.scene.observe(), self.policy, self.device, self.pre, self.post, False, task=task)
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

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        layout = options.get("layout_seed")
        if layout is None:
            layout = int(self.np_random.integers(100_000, 2**31))
        self.scene.reset(layout)
        self.offsets = self._perturb_arm(layout) if self.arm_jitter_deg else {}
        self.steps, self.held = 0, 0.0
        self.progress, self.instruction = self._read_progress()
        self.best_progress = self.progress
        self.previous_wrist = self.scene.data.xpos[self.wrists]
        self.previous_joints = self.scene.data.qpos[self.scene.arm_qpos]
        self.wrist_travel_cm = 0.0
        self.joint_travel_rad = 0.0
        self.policy.reset(layout)
        self.base_action = self._policy_action()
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
        self.held = self.held + 1 / self.fps if self.scene.success(self.scene.model, data) else 0.0
        success = self.held >= HOLD_S
        truncated = not success and self.steps >= self.max_steps

        self.progress, self.instruction = self._read_progress()
        progress_gain = max(0.0, self.progress - self.best_progress)
        self.best_progress += progress_gain
        motion_cost = 0.0
        if success:
            motion_cost = success_motion_cost(self.wrist_cost_per_cm * self.wrist_travel_cm
                                              + self.joint_cost_per_rad * self.joint_travel_rad)
        reward = 1.5 * progress_gain + SUCCESS_BONUS * success - motion_cost - 0.002 - 0.01 * np.mean(np.square(action))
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
    while True:
        action = np.zeros(env.action_space.shape, dtype=np.float32) if model is None else model.predict(obs, deterministic=True)[0]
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
    parser.add_argument("--reference-seed", type=int, default=0, help="Layout seed for the zero-correction reference (default: 0)")
    parser.add_argument("--require-reference-success", action="store_true", help="Stop if the zero-correction reference fails the task")
    parser.add_argument("--development-seed", type=int, default=4000, help="First of 12 checkpoint selection layouts")
    parser.add_argument("--eval-seed", type=int, default=2026, help="First of 40 matched evaluation layouts")
    parser.add_argument("--fresh-seed", type=int, default=8000, help="First of 40 additional evaluation layouts")
    parser.add_argument("--steps", type=int, default=24576, help="Training steps to run, including when fine-tuning")
    parser.add_argument("--save-every", type=int, default=8192)
    parser.add_argument("--optimize-motion", nargs="?", const="selection", default="off",
                        choices=("off", "selection", "reward", "both"),
                        help="Use motion in checkpoint selection, the PPO reward, or both. "
                             "Motion modes protect frozen-policy successes on paired layouts. "
                             "With no value, use selection. With the flag omitted, use success only.")
    parser.add_argument("--wrist-cost-per-cm", type=float, default=WRIST_COST_PER_CM,
                        help="Reward-mode wrist weight before smoothly bounding the deduction (default: %(default)s)")
    parser.add_argument("--joint-cost-per-rad", type=float, default=JOINT_COST_PER_RAD,
                        help="Reward-mode joint weight before smoothly bounding the deduction (default: %(default)s)")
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
    if args.reference_seed < 0:
        parser.error("--reference-seed must be nonnegative")
    development_seeds = range(args.development_seed, args.development_seed + 12)
    evaluation_suites = {"matched": range(args.eval_seed, args.eval_seed + 40), "fresh": range(args.fresh_seed, args.fresh_seed + 40)}
    splits = (development_seeds, *evaluation_suites.values())
    if any(split.start < 0 for split in splits) or len(set().union(*splits)) != sum(map(len, splits)):
        parser.error("Development and evaluation layout seed ranges must be nonnegative and disjoint")
    if min(args.steps, args.save_every) < ROLLOUT_STEPS or args.steps % ROLLOUT_STEPS or args.save_every % ROLLOUT_STEPS:
        parser.error(f"step counts must be positive multiples of {ROLLOUT_STEPS}")
    motion_costs = {"wrist_cost_per_cm": args.wrist_cost_per_cm, "joint_cost_per_rad": args.joint_cost_per_rad}
    if any(not math.isfinite(cost) or cost < 0 for cost in motion_costs.values()):
        parser.error("motion costs must be finite and nonnegative")
    if args.optimize_motion not in ("reward", "both"):
        motion_costs = dict.fromkeys(motion_costs, 0.0)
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
                      arm_jitter_deg=args.arm_jitter_deg, **task_config, **motion_costs)
    print(f"Scene: {args.scene}. Arms: {args.arms}. Frozen policy: {env.policy.config.type}", flush=True)
    print(f"Motion optimization: {args.optimize_motion}. Reward costs: {motion_costs}", flush=True)
    try:
        reference = trial(env, None, args.reference_seed)
        print(f"Zero-correction reference: {reference}", flush=True)
        if args.require_reference_success and not reference["success"]:
            raise RuntimeError("The frozen policy failed on the reference layout")
        if args.smoke:
            check_env(env, warn=True, skip_render_check=True)
        checkpoints = []
        if args.resume_from is None:
            model = PPO("MlpPolicy", env, n_steps=ROLLOUT_STEPS, batch_size=128, n_epochs=5,
                        learning_rate=3e-4, gamma=0.99, seed=90210, device="cpu", verbose=1,
                        policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.25})
            # Begin at zero deterministic correction while keeping stochastic exploration available.
            torch.nn.init.zeros_(model.policy.action_net.weight)
            torch.nn.init.zeros_(model.policy.action_net.bias)
            model.residual_task = task_config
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
        for start in range(0, horizon, args.save_every):
            end = min(horizon, start + args.save_every)
            model.learn(end - start, reset_num_timesteps=False)
            path = args.output / f"residual-{model.num_timesteps}.zip"
            model.save(path)
            checkpoints.append(path)
            print(f"Saved {path}", flush=True)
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
                  "optimize_motion": args.optimize_motion, "motion_costs": motion_costs,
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
    main()
