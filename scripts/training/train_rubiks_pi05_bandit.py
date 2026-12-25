"""Fit and evaluate camera-conditioned corrections to a recorded π₀.₅ cube trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import chain, islice, repeat
from pathlib import Path

import numpy as np
from eval_rubiks_retarget import (
    CUBE,
    FPS,
    MAX_SECONDS,
    RetargetedTrajectory,
    rollout,
    summarize,
)
from humanoid_mujoco_scenes.rubiks_cube.scene import REST_Z
from humanoid_robot_learning.sim.evaluate import SceneEnv
from train_rubiks_camera_pose import (
    DEVELOPMENT_SUITES,
    EGO_SIZE,
    TEST_SUITES,
    design_matrix,
    ego_frame,
    image_features,
    set_start,
)

POSE_MODEL = Path(__file__).resolve().parents[2] / "models/rubiks_camera_pose/ego-pose.npz"
CONTEXT_SCALE = np.array([0.06, 0.06, np.deg2rad(30)])
FIRST_TRAIN_SEED = 51120


@dataclass(frozen=True)
class Correction:
    name: str
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    close_shift: int = 0
    grip_boost: float = 0.0
    keep_open: bool = False


CORRECTIONS = (
    Correction("base"),
    Correction("open_after_release", keep_open=True),
    Correction("closer", (-0.006, 0.0, 0.0)),
    Correction("farther", (0.006, 0.0, 0.0)),
    Correction("right", (0.0, -0.006, 0.0)),
    Correction("left", (0.0, 0.006, 0.0)),
    Correction("lower", (0.0, 0.0, -0.004)),
    Correction("raise", (0.0, 0.0, 0.004)),
    Correction("negative_yaw", yaw_deg=-6.0),
    Correction("positive_yaw", yaw_deg=6.0),
    Correction("close_early", close_shift=-3),
    Correction("close_late", close_shift=3),
    Correction("grip_firmer", grip_boost=0.10, keep_open=True),
)


def estimate_pose(env, pose_model):
    features = (image_features(ego_frame(env)) - pose_model["center"]) / pose_model["scale"]
    features = design_matrix(features[None, :], bool(pose_model["quadratic"].item()))
    return (features @ pose_model["weights"])[0]


def run(env, trajectory, pose, arm_joints, correction):
    position = np.r_[pose[:2], REST_Z] + correction.offset
    yaw = pose[2] + np.deg2rad(correction.yaw_deg)
    actions = trajectory.actions_for_pose(position, yaw, arm_joints)
    if correction.close_shift or correction.grip_boost or correction.keep_open:
        adjusted = np.array(list(islice(actions, len(trajectory.actions))))
        grip = adjusted[:, -1].copy()
        closed = np.flatnonzero(grip >= 0.5)[0]
        released = closed + np.flatnonzero(grip[closed:] < 0.5)[0]
        if correction.close_shift:
            selection = np.arange(max(0, closed - 5), min(len(grip), closed + 5))
            adjusted[selection, -1] = grip[np.clip(selection - correction.close_shift, 0, len(grip) - 1)]
        if correction.grip_boost:
            adjusted[closed:released, -1] = np.clip(grip[closed:released] + correction.grip_boost, 0.0, 1.0)
        if correction.keep_open:
            adjusted[released:, -1] = np.minimum(grip[released:], 0.25)
        actions = chain(adjusted, repeat(adjusted[-1]))
    return rollout(env, actions)


def collect_rewards(env, trajectory, pose_model, layouts):
    contexts = np.empty((layouts, 3))
    rewards = np.empty((layouts, len(CORRECTIONS)), dtype=bool)
    scales = np.empty(layouts, dtype=np.int8)
    for index in range(layouts):
        seed = FIRST_TRAIN_SEED + index
        scale = 1 if index % 4 == 0 else 3
        set_start(env, seed, scale)
        pose = estimate_pose(env, pose_model)
        arm_joints = env.data.qpos[env.arm_qpos].copy()
        contexts[index], scales[index] = pose, scale
        for arm_index in np.random.default_rng(seed).permutation(len(CORRECTIONS)):
            set_start(env, seed, scale)
            result = run(env, trajectory, pose, arm_joints, CORRECTIONS[arm_index])
            rewards[index, arm_index] = result["success"]
        if (index + 1) % 12 == 0:
            print(f"Collected {index + 1}/{layouts} training layouts", flush=True)
    return contexts, rewards, scales


def choose_correction(pose, width, contexts, rewards):
    prior = rewards.mean(axis=0)
    if width == 0:
        return int(prior.argmax())
    distance = np.square((contexts - pose) / CONTEXT_SCALE).sum(axis=1)
    weights = np.exp(-distance / (2 * width**2))
    local_rewards = (weights[:, None] * rewards).sum(axis=0)
    return int((local_rewards + 3.0 * prior).argmax())


def select_width(contexts, rewards, scales):
    cutoff = len(contexts) * 3 // 4
    validation = {}
    for width in (0.0, 0.25, 0.4, 0.65, 0.9):
        choices = [choose_correction(pose, width, contexts[:cutoff], rewards[:cutoff]) for pose in contexts[cutoff:]]
        successes = rewards[cutoff:][np.arange(len(choices)), choices]
        validation[width] = {
            "original_range": int(successes[scales[cutoff:] == 1].sum()),
            "wide_range": int(successes[scales[cutoff:] == 3].sum()),
        }
    selected = max(validation, key=lambda width: (sum(validation[width].values()), validation[width]["wide_range"]))
    return selected, validation


def evaluate(env, trajectory, pose_model, suite, choose: Callable[[np.ndarray], int], nominal):
    report = {}
    for name, (seeds, scale) in suite.items():
        selected_trials, base_trials = [], []
        for seed in seeds:
            offsets = set_start(env, seed, scale)
            pose = estimate_pose(env, pose_model)
            arm_joints = env.data.qpos[env.arm_qpos].copy()
            correction = CORRECTIONS[choose(pose)]
            base = run(env, trajectory, pose, arm_joints, CORRECTIONS[0])
            if correction == CORRECTIONS[0]:
                selected = base
            else:
                set_start(env, seed, scale)
                selected = run(env, trajectory, pose, arm_joints, correction)
            context = {"seed": seed, **offsets, "estimated_pose": pose.tolist()}
            base_trials.append({**context, **base})
            selected_trials.append({**context, "correction": correction.name, **selected})
        report[name] = {
            "base": summarize(base_trials, nominal),
            "bandit": summarize(selected_trials, nominal),
        }
    return report


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(trace_path, summary_path):
    trace = json.loads(trace_path.read_text())
    report = json.loads(summary_path.read_text())
    if report["suite"] != "nominal" or report["fps"] != FPS:
        raise ValueError("The reference must come from a nominal 25 Hz π₀.₅ rollout.")
    actions = np.asarray([frame["applied"] for frame in trace], dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
        raise ValueError("The reference must contain finite seven-value actions.")
    closed = np.flatnonzero(actions[:, -1] >= 0.5)
    if not len(closed) or not np.any(actions[closed[0]:, -1] < 0.5):
        raise ValueError("The reference must close and release the gripper.")
    return actions, {
        "trace_sha256": digest(trace_path),
        "pi05_checkpoint_sha256": report["checkpoint_sha256"],
        "source_summary_sha256": digest(summary_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--pose-model", type=Path, default=POSE_MODEL)
    parser.add_argument("--trace", type=Path, help="Successful nominal π₀.₅ trace recorded by eval_rubiks_pi05.py")
    parser.add_argument("--source-summary", type=Path, help="Summary from the same π₀.₅ evaluator run")
    parser.add_argument("--checkpoint", type=Path, help="Previously fitted bandit checkpoint")
    parser.add_argument("--fit-layouts", type=int, default=96)
    parser.add_argument("--suite", choices=("development", "test"), default="development")
    args = parser.parse_args()
    corrections = json.loads(json.dumps([asdict(correction) for correction in CORRECTIONS]))
    pose_sha256 = digest(args.pose_model)
    if args.checkpoint:
        if args.trace or args.source_summary:
            parser.error("A fitted checkpoint already contains the nominal trajectory.")
        with np.load(args.checkpoint) as checkpoint:
            actions, contexts, rewards = (checkpoint[name] for name in ("actions", "contexts", "rewards"))
            metadata = json.loads(checkpoint["metadata"].item())
        if metadata["pose_model_sha256"] != pose_sha256 or metadata["corrections"] != corrections:
            parser.error("The checkpoint requires its original camera pose model and correction definitions.")
    else:
        if not (args.trace and args.source_summary) or args.suite != "development":
            parser.error("Fit on development with --trace and --source-summary before evaluating on test.")
        if not 32 <= args.fit_layouts <= 512 or args.fit_layouts % 16:
            parser.error("--fit-layouts must be a multiple of 16 between 32 and 512.")
        actions, provenance = load_reference(args.trace, args.source_summary)
        metadata = {**provenance, "pose_model_sha256": pose_sha256, "corrections": corrections}

    args.output.mkdir(parents=True, exist_ok=False)
    env = SceneEnv(CUBE, {"ego": EGO_SIZE})
    try:
        env.reset(0)
        nominal = rollout(env, chain(actions, repeat(actions[-1])))
        if not nominal["success"]:
            raise RuntimeError("The reference did not reproduce nominal stable placement.")
        env.reset(0)
        trajectory = RetargetedTrajectory(env, actions)
        with np.load(args.pose_model) as pose_model:
            if not args.checkpoint:
                contexts, rewards, scales = collect_rewards(env, trajectory, pose_model, args.fit_layouts)
                width, validation = select_width(contexts, rewards, scales)
                metadata.update(width=width, validation=validation, training_layouts=args.fit_layouts,
                                training_seed_start=FIRST_TRAIN_SEED)
                checkpoint_path = args.output / "checkpoint.npz"
                np.savez_compressed(checkpoint_path, actions=actions, contexts=contexts, rewards=rewards,
                                    metadata=json.dumps(metadata, sort_keys=True))
            else:
                checkpoint_path = args.checkpoint

            def choose(pose):
                return choose_correction(pose, metadata["width"], contexts, rewards)

            suite = TEST_SUITES if args.suite == "test" else DEVELOPMENT_SUITES
            evaluation = evaluate(env, trajectory, pose_model, suite, choose, nominal)
    finally:
        env.close()

    report = {"suite": args.suite, "checkpoint_sha256": digest(checkpoint_path), "mujoco": version("mujoco"),
              "fps": FPS, "max_seconds": MAX_SECONDS, "hold_frames": 11, **metadata, "evaluation": evaluation}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, results in evaluation.items():
        print(name, {method: (row["successes"], row["trial_count"]) for method, row in results.items()})


if __name__ == "__main__":
    main()
