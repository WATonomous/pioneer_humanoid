"""Evaluate a π₀.₅ Rubik's cube checkpoint in closed-loop MuJoCo rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np
import torch
from humanoid_mujoco_scenes.rubiks_cube.scene import LIFT_MIN
from humanoid_robot_learning.sim.evaluate import CONTROL_DT, HOLD_S, SceneEnv, wilson
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.policies.utils import prepare_observation_for_inference

FPS = 25
CONTROL_STEPS = round(1 / (FPS * CONTROL_DT))
DEFAULT_HOLD_FRAMES = round(HOLD_S * FPS)
TASK = "sim leader teleop demonstration"
SCENE = "rubiks_cube"
CAMERAS = ("ego", "wrist_left")
SUITES = {
    "nominal": {"nominal": (0, (0,))},
    "development": {"original_range": (1, range(53000, 53020, 2)), "wide_range": (3, range(53001, 53020, 2))},
    "test": {"original_range": (1, range(55000, 55100)), "wide_range": (3, range(56000, 56100))},
}


def reset_scene(env: SceneEnv, seed: int, scale: int) -> dict:
    env.reset(seed)
    if not scale:
        return {}
    # Draw the same layout offsets as the existing cube benchmark so starts are paired.
    rng = np.random.default_rng(seed)
    xy = scale * rng.uniform(-0.02, 0.02, size=2)
    yaw = scale * float(rng.uniform(-10.0, 10.0))
    joints = env.data.qpos[env.arm_qpos].copy()
    arm = np.clip(joints + np.deg2rad(rng.uniform(-3.0, 3.0, size=6)), env.arm_lo, env.arm_hi)
    address = env.model.joint(SCENE).qposadr[0]
    env.data.qpos[address:address + 2] += xy
    half_yaw = np.deg2rad(yaw) / 2
    env.data.qpos[address + 3:address + 7] = [np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)]
    env.data.qpos[env.arm_qpos] = env.data.ctrl[env.arm_acts] = arm
    mujoco.mj_forward(env.model, env.data)
    return {"cube_xy_m": xy.tolist(), "cube_yaw_deg": yaw, "arm_joint_delta_deg": np.rad2deg(arm - joints).tolist()}


class CubeMetrics:
    def __init__(self, env: SceneEnv):
        self.env = env
        self.cube = env.model.geom(SCENE).id
        self.fingers = {env.model.body(name).id for name in ("link7l", "link8l")}
        self.pads = np.flatnonzero(np.isin(env.model.geom_bodyid, list(self.fingers)) & (env.model.geom_contype != 0))

    def measure(self) -> tuple[float, bool]:
        model, data = self.env.model, self.env.data
        midpoint = data.geom_xpos[self.pads].mean(axis=0)
        distance = float(np.linalg.norm(midpoint - data.geom_xpos[self.cube]))
        touching = set()
        for contact in data.contact[:data.ncon]:
            if contact.efc_address >= 0 and self.cube in (contact.geom1, contact.geom2):
                other = contact.geom2 if contact.geom1 == self.cube else contact.geom1
                touching.add(model.geom_bodyid[other])
        return distance, self.fingers <= touching


@contextmanager
def video_writer(path: Path, cameras: dict[str, tuple[int, int]]):
    import av

    height = max(h for h, _ in cameras.values())
    width = sum(w for _, w in cameras.values())
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=FPS)
        stream.width, stream.height = width + width % 2, height + height % 2
        stream.pix_fmt = "yuv420p"

        def write(observation: dict):
            frame = np.zeros((stream.height, stream.width, 3), dtype=np.uint8)
            x = 0
            for name, (h, w) in cameras.items():
                frame[:h, x:x + w] = observation[f"observation.images.{name}"]
                x += w
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                output.mux(packet)

        yield write
        for packet in stream.encode():
            output.mux(packet)


def predict_targets(policy, pre, post, observation, device, generator, action_steps):
    config = policy.config
    batch = pre(prepare_observation_for_inference(observation.copy(), device, TASK))
    noise = torch.randn((1, config.chunk_size, config.max_action_dim), device=device, generator=generator)
    chunk = policy.predict_action_chunk(batch, noise=noise)[:, :action_steps]
    # Decode the prefix against its planning observation, including relative actions.
    targets = post(chunk).float().cpu().numpy()[0]
    if targets.shape != (action_steps, 7) or not np.isfinite(targets).all():
        raise ValueError(f"Expected {action_steps} finite seven-value targets, got {targets.shape}")
    return targets


@torch.inference_mode()
def rollout(env, policy, pre, post, metrics, *, device, seed, action_steps, steps, write_video=None, trace=None,
            correct_targets=None, hold_steps=DEFAULT_HOLD_FRAMES):
    policy.reset()
    generator = torch.Generator(device=device).manual_seed(seed)
    lower = np.r_[env.arm_lo, 0.0]
    upper = np.r_[env.arm_hi, 1.0]
    stable, clipped = 0, 0
    closest, initial_contact, first_lift = float("inf"), None, None
    plan_ms = []
    for step in range(steps):
        replan = step % action_steps == 0
        if replan or write_video is not None:
            observation = env.observe()
        if write_video is not None:
            write_video(observation)
        if replan:
            started = perf_counter()
            targets = predict_targets(policy, pre, post, observation, device, generator, action_steps)
            if correct_targets is not None:
                targets = correct_targets(targets, observation, step)
            plan_ms.append(1000 * (perf_counter() - started))

        raw = targets[step % action_steps]
        action = np.clip(raw, lower, upper)
        clipped += bool(np.any(action != raw))
        env.step(action, CONTROL_STEPS)
        distance, contact = metrics.measure()
        closest = min(closest, distance)
        elapsed = float(env.data.time)
        lift = float(env.data.userdata[0])
        if contact and initial_contact is None:
            initial_contact = elapsed
        if lift >= LIFT_MIN and first_lift is None:
            first_lift = elapsed
        stable = stable + 1 if env.success(env.model, env.data) else 0
        if trace is not None:
            closure = np.mean((env.data.qpos[env.grip_qpos] - env.grip_open) / (env.grip_closed - env.grip_open))
            trace.append({
                "time_s": elapsed, "replan": replan, "target": raw.tolist(), "applied": action.tolist(),
                "state": np.r_[env.data.qpos[env.arm_qpos], np.clip(closure, 0.0, 1.0)].tolist(),
                "cube_xyz_m": env.data.geom_xpos[metrics.cube].tolist(),
                "gripper_distance_cm": 100 * distance, "two_finger_contact": contact, "stable_steps": stable,
            })
        if stable >= hold_steps:
            break
    if write_video is not None:
        write_video(env.observe())
    return {
        "success": stable >= hold_steps, "elapsed_s": round(elapsed, 2), "peak_lift_cm": round(100 * lift, 2),
        "first_two_finger_contact_s": initial_contact, "first_lift_s": first_lift,
        "closest_gripper_center_cm": round(100 * closest, 2), "clipped_action_frames": clipped,
        "action_frames": step + 1, "plans": len(plan_ms), "median_plan_ms": round(float(np.median(plan_ms)), 1),
    }


def summarize(trials: list[dict], layout_count: int) -> dict:
    successes = sum(trial["success"] for trial in trials)
    result = {
        "successes": successes, "trials": len(trials), "layout_count": layout_count,
        "two_finger_contacts": sum(trial["first_two_finger_contact_s"] is not None for trial in trials),
        "lifts": sum(trial["first_lift_s"] is not None for trial in trials),
        "median_closest_gripper_center_cm": float(np.median([trial["closest_gripper_center_cm"] for trial in trials])),
    }
    # Repeated samples on the same layout are grouped by seed in trials.jsonl.
    if layout_count == len(trials) and layout_count > 1:
        result["wilson_95"] = wilson(successes, len(trials))
    return result


def load_policy_config(policy_path: Path):
    for filename in ("model.safetensors", "config.json", "policy_preprocessor.json", "policy_postprocessor.json"):
        if not (policy_path / filename).is_file():
            raise ValueError(f"Missing checkpoint file {policy_path / filename}")
    config = PreTrainedConfig.from_pretrained(policy_path)
    if config.type != "pi05":
        raise ValueError(f"Expected a π₀.₅ checkpoint, got {config.type!r}")
    if config.use_visual_memory or config.use_proprioceptive_memory or (config.rtc_config and config.rtc_config.enabled):
        raise ValueError("The cube scene requires single-observation π₀.₅ with RTC disabled")
    state = config.input_features.get("observation.state")
    action = config.output_features.get("action")
    if state is None or action is None or tuple(state.shape) != (7,) or tuple(action.shape) != (7,):
        raise ValueError("The cube scene requires six arm joints and one gripper value in the state and action")
    camera_features = {name.removeprefix("observation.images."): feature.shape for name, feature in config.image_features.items()}
    expected = {name for name in camera_features if not name.startswith("empty_camera_")}
    if expected != set(CAMERAS) or any(len(camera_features[name]) != 3 or camera_features[name][0] != 3 for name in CAMERAS):
        raise ValueError("The cube scene requires RGB ego and wrist_left checkpoint cameras")
    return config, {name: tuple(camera_features[name][1:]) for name in CAMERAS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Local LeRobot π₀.₅ pretrained_model directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory for reports and recordings")
    parser.add_argument("--suite", choices=SUITES, default="nominal")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--action-steps", type=int, nargs="+", help="Prefixes to execute before sampling a fresh chunk")
    parser.add_argument("--policy-seeds", type=int, nargs="+", help="Noise seeds for each layout and action prefix")
    parser.add_argument("--max-seconds", type=int, default=8, help="Maximum simulated seconds per trial")
    parser.add_argument("--hold-frames", type=int, default=DEFAULT_HOLD_FRAMES,
                        help="Consecutive stable frames required for placement")
    parser.add_argument("--record-trials", type=int, default=0, help="Record this many trials per range and action prefix")
    args = parser.parse_args()
    if args.max_seconds < 1 or args.record_trials < 0:
        parser.error("--max-seconds must be positive and --record-trials must be nonnegative")
    if not 1 <= args.hold_frames <= FPS * args.max_seconds:
        parser.error("--hold-frames must be positive and fit within the rollout")
    seeds = args.policy_seeds or ([0, 1, 2] if args.suite == "nominal" else [0])
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**63 for seed in seeds):
        parser.error("--policy-seeds must be unique nonnegative integers below 2^63")

    policy_path = args.policy.resolve()
    try:
        config, cameras = load_policy_config(policy_path)
    except ValueError as error:
        parser.error(str(error))
    horizons = args.action_steps or [config.n_action_steps]
    if len(set(horizons)) != len(horizons) or any(not 1 <= n <= config.chunk_size for n in horizons):
        parser.error(f"--action-steps must be unique and between 1 and {config.chunk_size}")

    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    config.device = args.device
    policy = PI05Policy.from_pretrained(policy_path, config=config).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=policy_path,
                                         preprocessor_overrides={"device_processor": {"device": args.device}})
    with (policy_path / "model.safetensors").open("rb") as weights:
        checkpoint_hash = hashlib.file_digest(weights, "sha256").hexdigest()
    report = {
        "policy": str(policy_path), "checkpoint_sha256": checkpoint_hash, "lerobot": version("lerobot"),
        "device": args.device, "suite": args.suite, "fps": FPS, "max_seconds": args.max_seconds,
        "hold_frames": args.hold_frames,
        "task": TASK, "policy_seeds": seeds, "relative_actions": config.use_relative_actions, "evaluation": {},
    }
    env = SceneEnv(SCENE, cameras)
    try:
        metrics = CubeMetrics(env)
        with (args.output / "trials.jsonl").open("w") as trial_log:
            for horizon in horizons:
                results = {}
                for name, (scale, layouts) in SUITES[args.suite].items():
                    trials = []
                    for layout_seed in layouts:
                        for seed in seeds:
                            offsets = reset_scene(env, layout_seed, scale)
                            record = len(trials) < args.record_trials
                            stem = f"replan-{horizon}-{name}-layout-{layout_seed}-policy-{seed}"
                            trace = [] if record else None
                            video = video_writer(args.output / f"{stem}.mp4", cameras) if record else nullcontext()
                            with video as write:
                                trial = rollout(env, policy, pre, post, metrics, device=device, seed=seed, action_steps=horizon,
                                                steps=FPS * args.max_seconds, write_video=write, trace=trace,
                                                hold_steps=args.hold_frames)
                            trial.update(range=name, layout_seed=layout_seed, policy_seed=seed, action_steps=horizon, **offsets)
                            if trace is not None:
                                trace_path = args.output / f"{stem}.json"
                                trace_path.write_text(json.dumps(trace, indent=2) + "\n")
                                trial.update(trace=trace_path.name, video=f"{stem}.mp4")
                            trials.append(trial)
                            print(json.dumps(trial), file=trial_log, flush=True)
                            print(json.dumps(trial), flush=True)
                    results[name] = summarize(trials, len(layouts))
                report["evaluation"][str(horizon)] = results
    finally:
        env.close()
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["evaluation"], indent=2), flush=True)


if __name__ == "__main__":
    main()
