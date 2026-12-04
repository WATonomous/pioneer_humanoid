"""Train bounded PPO corrections to a frozen ACT cube policy in MuJoCo."""

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
import torch
from humanoid_mujoco_scenes.rubiks_markers.scene import CUBE_GEOM, CUBE_YAW, LIFT_MIN, cube_height
from humanoid_robot_learning.sim.evaluate import ACTION_DIM, CONTROL_DT, HOLD_S, SceneEnv, load_policy, wilson
from pioneer_humanoid.arm_8dof_params import LEFT_EE_BODY, TCP_LOCAL
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

try:
    from lerobot.common.control_utils import predict_action
except ImportError:
    from lerobot.utils.control_utils import predict_action

FPS = 25
MAX_SECONDS = 8
RESIDUAL_LIMIT = np.array([0.14] * (ACTION_DIM - 1) + [0.30], dtype=np.float32)
SCENE = "rubiks_markers"
TASK = "sim leader teleop demonstration"
ROLLOUT_STEPS = 1024
SUCCESS_BONUS = 6.0
MAX_SUCCESS_MOTION_COST = 0.25
WRIST_COST_PER_CM = 0.002
JOINT_COST_PER_RAD = 0.01


def perturb_start(scene: SceneEnv, seed: int) -> dict:
    """Perturb the cube pose and the seven starting arm joints."""
    rng = np.random.default_rng(seed)
    cube_start = scene.model.joint("rubiks_cube").qposadr[0]
    cube = scene.data.qpos[cube_start:cube_start + 7]
    xy = rng.uniform(-0.02, 0.02, size=2)
    yaw_deg = float(rng.uniform(-10.0, 10.0))
    arm_delta_deg = rng.uniform(-3.0, 3.0, size=len(scene.arm_qpos))
    cube[:2] += xy
    half_yaw = (CUBE_YAW + np.deg2rad(yaw_deg)) / 2
    cube[3:] = [np.cos(half_yaw), 0, 0, np.sin(half_yaw)]
    home = scene.data.qpos[scene.arm_qpos]
    arm = np.clip(home + np.deg2rad(arm_delta_deg), scene.arm_lo, scene.arm_hi)
    scene.data.qpos[scene.arm_qpos] = arm
    scene.data.ctrl[scene.arm_acts] = arm
    mujoco.mj_forward(scene.model, scene.data)
    return {"cube_xy_m": xy.tolist(), "cube_yaw_deg": yaw_deg, "arm_joint_delta_deg": np.rad2deg(arm - home).tolist()}


class RubiksResidual(gym.Env):
    """ACT supplies absolute targets. PPO sees the simulator pose and adds a small offset."""

    def __init__(self, policy_path: str, device: str, *, wrist_cost_per_cm: float, joint_cost_per_rad: float):
        self.device = torch.device(device)
        self.wrist_cost_per_cm = wrist_cost_per_cm
        self.joint_cost_per_rad = joint_cost_per_rad
        self.act, self.pre, self.post = load_policy(policy_path, str(self.device))
        cfg = self.act.config
        if cfg.type != "act" or cfg.temporal_ensemble_coeff is not None or getattr(cfg, "use_relative_actions", False):
            raise ValueError("Use an ACT checkpoint with absolute actions and temporal ensembling disabled.")
        state = cfg.input_features.get("observation.state")
        action = cfg.output_features.get("action")
        if state is None or tuple(state.shape) != (ACTION_DIM,) or action is None or tuple(action.shape) != (ACTION_DIM,):
            raise ValueError("Use a current Pioneer left-arm ACT checkpoint with seven joints and one gripper value in state and action.")
        self.act.requires_grad_(False)
        cameras = {key.removeprefix("observation.images."): tuple(f.shape[1:]) for key, f in cfg.image_features.items()}
        self.scene = SceneEnv(SCENE, cameras)
        model = self.scene.model
        self.cube = model.body("rubiks_cube").id
        self.cube_geom = model.geom(CUBE_GEOM).id
        cube_joint = model.joint("rubiks_cube").id
        self.cube_vel = slice(model.jnt_dofadr[cube_joint], model.jnt_dofadr[cube_joint] + 6)
        arm_joints = model.actuator_trnid[self.scene.arm_acts, 0]
        self.arm_vel = model.jnt_dofadr[arm_joints]
        self.wrist_body = model.body(LEFT_EE_BODY).id
        self.fingers = {model.body(name).id for name in ("left_finger_a", "left_finger_b")}
        self.ctrl_steps = round(1 / (FPS * CONTROL_DT))
        self.action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_DIM,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (39,), np.float32)

    @torch.inference_mode()
    def _act_action(self) -> np.ndarray:
        # The pinned ACT implementation consumes queued actions without looking at a new frame.
        # Apply the same postprocessor while avoiding render and image preprocessing until replanning.
        if self.act._action_queue:
            action = self.post(self.act._action_queue.popleft())
        else:
            action = predict_action(self.scene.observe(), self.act, self.device, self.pre, self.post, False, task=TASK)
        return action.reshape(-1).cpu().numpy()

    def _relative_cube(self) -> np.ndarray:
        data = self.scene.data
        wrist = data.xpos[self.wrist_body]
        tcp = wrist + data.xmat[self.wrist_body].reshape(3, 3) @ TCP_LOCAL
        return data.xpos[self.cube] - tcp

    def _two_finger_contact(self) -> bool:
        model, data = self.scene.model, self.scene.data
        touched = set()
        for contact in data.contact[: data.ncon]:
            if self.cube_geom in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == self.cube_geom else contact.geom1
                touched.add(model.geom_bodyid[other])
        return self.fingers.issubset(touched)

    def _observation(self) -> np.ndarray:
        scene, data = self.scene, self.scene.data
        closure = np.mean((data.qpos[scene.grip_qpos] - scene.grip_open) / (scene.grip_closed - scene.grip_open))
        return np.concatenate((
            data.qpos[scene.arm_qpos], 0.2 * data.qvel[self.arm_vel], [np.clip(closure, 0, 1)], self.base_action,
            10 * self._relative_cube(), data.xquat[self.cube], 0.2 * data.qvel[self.cube_vel],
            [self.steps / (FPS * MAX_SECONDS), np.clip(cube_height(scene.model, data) / LIFT_MIN, -1, 2),
             min(data.userdata[0] / LIFT_MIN, 2)],
        )).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.layout_seed = options.get("layout_seed") if "layout_seed" in options else int(self.np_random.integers(100_000, 2**31))
        self.scene.reset(0 if self.layout_seed is None else self.layout_seed)
        self.offsets = {} if self.layout_seed is None else perturb_start(self.scene, self.layout_seed)
        self.steps, self.held = 0, 0.0
        self.best_lift = 0.0
        self.best_approach = 0.0
        self.grasp_seen = False
        self.previous_wrist = self.scene.data.xpos[self.wrist_body].copy()
        self.previous_joints = self.scene.data.qpos[self.scene.arm_qpos]
        self.wrist_travel_cm = 0.0
        self.joint_travel_rad = 0.0
        self.act.reset()
        self.base_action = self._act_action()
        return self._observation(), {}

    def step(self, action):
        correction = np.clip(action, -1, 1) * RESIDUAL_LIMIT
        self.scene.step(self.base_action + correction, self.ctrl_steps)
        self.steps += 1
        data = self.scene.data
        wrist = data.xpos[self.wrist_body]
        joints = data.qpos[self.scene.arm_qpos]
        wrist_cm = 100 * float(np.linalg.norm(wrist - self.previous_wrist))
        joint_rad = float(np.abs(joints - self.previous_joints).sum())
        self.previous_wrist[:] = wrist
        self.previous_joints = joints
        self.wrist_travel_cm += wrist_cm
        self.joint_travel_rad += joint_rad
        self.held = self.held + 1 / FPS if self.scene.success(self.scene.model, data) else 0.0
        success = self.held >= HOLD_S
        truncated = not success and self.steps >= FPS * MAX_SECONDS

        approach = max(self.best_approach, 1 - np.linalg.norm(self._relative_cube()) / 0.18)
        lift = max(self.best_lift, min(max(data.userdata[0], 0.0) / LIFT_MIN, 1.0))
        first_grasp = not self.grasp_seen and self._two_finger_contact()
        motion_cost = 0.0
        if success:
            # Only completed pick-and-place episodes earn a motion-adjusted bonus.
            motion_cost = min(MAX_SUCCESS_MOTION_COST, self.wrist_cost_per_cm * self.wrist_travel_cm
                              + self.joint_cost_per_rad * self.joint_travel_rad)
        # Pay these bonuses once as the episode reaches a new best, never for repeated contact.
        reward = (0.4 * (approach - self.best_approach) + 1.5 * (lift - self.best_lift)
                  + 0.35 * first_grasp + SUCCESS_BONUS * success - motion_cost - 0.002 - 0.01 * np.mean(np.square(action)))
        self.best_approach, self.best_lift = approach, lift
        self.grasp_seen |= first_grasp
        if not (success or truncated):
            self.base_action = self._act_action()
        info = {"is_success": success, "peak_lift_cm": round(float(data.userdata[0]) * 100, 2),
                "elapsed_s": round(float(data.time), 2), "wrist_travel_cm": self.wrist_travel_cm,
                "joint_travel_rad": self.joint_travel_rad, "motion_cost": motion_cost}
        return self._observation(), float(reward), success, truncated, info

    def close(self):
        self.scene.close()


def trial(env, model, seed):
    obs, _ = env.reset(options={"layout_seed": seed})
    while True:
        action = np.zeros(ACTION_DIM, dtype=np.float32) if model is None else model.predict(obs, deterministic=True)[0]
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


def prefer_checkpoint(candidate, incumbent, *, optimize_motion: bool):
    """Favor success count and optionally break ties by travel on shared successes."""
    if candidate["successes"] != incumbent["successes"]:
        return candidate["successes"] > incumbent["successes"]
    if not optimize_motion:
        return False

    candidate_trials = {row["seed"]: row for row in candidate["trials"] if row["success"]}
    incumbent_trials = {row["seed"]: row for row in incumbent["trials"] if row["success"]}
    shared_seeds = sorted(candidate_trials.keys() & incumbent_trials.keys())
    if not shared_seeds:
        return False

    def travel(trials):
        return tuple(math.fsum(trials[seed][metric] for seed in shared_seeds)
                     for metric in ("wrist_travel_cm", "joint_travel_rad"))

    return travel(candidate_trials) < travel(incumbent_trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="ACT checkpoint trained for the current Pioneer arm in rubiks_markers")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="Device for frozen ACT inference")
    parser.add_argument("--steps", type=int, default=24576, help="Training steps to run, including when fine-tuning")
    parser.add_argument("--save-every", type=int, default=8192)
    parser.add_argument("--optimize-motion", nargs="?", const="selection", default="off",
                        choices=("off", "selection", "reward", "both"),
                        help="Use motion in checkpoint selection, the PPO reward, or both. "
                        "With no value, use selection. With the flag omitted, use success only.")
    parser.add_argument("--wrist-cost-per-cm", type=float, default=WRIST_COST_PER_CM,
                        help="Reward-mode deduction per cm of measured wrist travel (default: %(default)s)")
    parser.add_argument("--joint-cost-per-rad", type=float, default=JOINT_COST_PER_RAD,
                        help="Reward-mode deduction per rad of measured arm joint travel (default: %(default)s)")
    parser.add_argument("--resume-from", type=Path, help="Saved PPO checkpoint to fine-tune for --steps additional steps")
    parser.add_argument("--smoke", action="store_true", help="Run environment checks and one PPO update")
    args = parser.parse_args()
    if min(args.steps, args.save_every) < ROLLOUT_STEPS or args.steps % ROLLOUT_STEPS or args.save_every % ROLLOUT_STEPS:
        parser.error(f"step counts must be positive multiples of {ROLLOUT_STEPS}")
    motion_costs = {"wrist_cost_per_cm": args.wrist_cost_per_cm, "joint_cost_per_rad": args.joint_cost_per_rad}
    if any(not math.isfinite(cost) or cost < 0 for cost in motion_costs.values()):
        parser.error("motion costs must be finite and nonnegative")
    if args.optimize_motion not in ("reward", "both"):
        motion_costs = dict.fromkeys(motion_costs, 0.0)
    select_for_motion = args.optimize_motion in ("selection", "both")
    if args.resume_from is not None:
        if not args.resume_from.is_file():
            parser.error(f"PPO checkpoint does not exist: {args.resume_from}")
        if args.output.resolve() == args.resume_from.resolve().parent:
            parser.error("Use a separate output directory when fine-tuning a checkpoint.")

    args.output.mkdir(parents=True, exist_ok=True)
    env = RubiksResidual(args.policy, args.device, **motion_costs)
    print(f"Motion optimization: {args.optimize_motion}. Reward costs: {motion_costs}", flush=True)
    try:
        reference = trial(env, None, None)
        print(f"Zero-correction reference: {reference}", flush=True)
        if not reference["success"]:
            raise RuntimeError("Zero correction failed to reproduce the ACT reference success")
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
        else:
            model = PPO.load(args.resume_from, env=env, device="cpu")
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
            print(f"Reloaded trained rollout: {trial(env, reload, 4000)}", flush=True)
            return

        # Select on development seeds only, then compare both policies on held-out layouts.
        development = {}
        best = None
        for path in checkpoints:
            candidate = PPO.load(path, device="cpu")
            result = score(env, candidate, range(4000, 4012), f"development/{path.stem}")
            development[path.name] = result
            if best is None or prefer_checkpoint(result, development[best.name], optimize_motion=select_for_motion):
                best = path
        chosen = PPO.load(best, device="cpu")
        report = {"scene": SCENE, "act_checkpoint": args.policy, "optimize_motion": args.optimize_motion, "motion_costs": motion_costs,
                  "resume_from": str(args.resume_from.resolve()) if args.resume_from is not None else None,
                  "selected_residual": best.name, "reference": reference,
                  "success_bonus": SUCCESS_BONUS, "max_success_motion_cost": MAX_SUCCESS_MOTION_COST,
                  "corrected_reference": trial(env, chosen, None), "development": development, "evaluation": {}}
        for name, seeds in (("matched", range(2026, 2066)), ("fresh", range(8000, 8040))):
            report["evaluation"][name] = {
                "act": score(env, None, seeds, f"{name}/act"),
                "corrected": score(env, chosen, seeds, f"{name}/corrected"),
            }
        (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        env.close()


if __name__ == "__main__":
    main()
