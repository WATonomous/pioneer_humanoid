"""Fit a camera-guided grasp approach for the recorded π₀.₅ cube trajectory."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import repeat
from pathlib import Path

import numpy as np

from eval_rubiks_retarget import CONTROL_STEPS, CUBE, FPS, MAX_SECONDS, RetargetedTrajectory, rollout, summarize
from train_rubiks_camera_pose import EGO_SIZE, FRESH_TEST_SUITES, REST_Z, TEST_SUITES, SceneEnv, set_start
from train_rubiks_pi05_bandit import POSE_MODEL, digest, estimate_pose


TRAIN_SUITES = {"original_range": (range(53700, 53740), 1), "wide_range": (range(53800, 53900), 3)}
SOURCE = Path(__file__).resolve().parents[2] / "models/rubiks_camera_pose/pi05-residual-bandit.npz"
MIN_SUCCESS = 0.85


@dataclass(frozen=True)
class Approach:
    height_m: float
    yaw_gain: float


APPROACHES = (Approach(0.0, 0.0), Approach(0.006, 0.0), Approach(0.006, 0.5))


def interpolate_joints(start, end, steps, grip):
    for fraction in np.linspace(0, 1, steps + 1)[1:]:
        blend = fraction**2 * (3 - 2 * fraction)
        yield np.r_[start + blend * (end - start), grip]


class GraspApproachTrajectory(RetargetedTrajectory):
    def __init__(self, env, actions, grasp_joints, grasp_cube):
        super().__init__(env, actions)
        self.closed = int(np.flatnonzero(actions[:, -1] >= 0.5)[0])
        self.released = self.closed + int(np.flatnonzero(actions[self.closed:, -1] < 0.5)[0])
        self.grasp_joints = grasp_joints
        self.grasp_cube = grasp_cube
        self.grasp_position, self.grasp_rotation = self._wrist_pose(grasp_joints)

    def controls(self, pose, arm_joints, approach):
        yaw = approach.yaw_gain * (pose[2] - self.reference_yaw)
        cosine, sine = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        anchor = np.r_[pose[:2], REST_Z + approach.height_m]
        target = anchor + rotation @ (self.grasp_position - self.grasp_cube)
        orientation = rotation @ self.grasp_rotation

        # Move above the grasp before descending with the gripper open.
        clearance = 0.12
        joints = self._solve(self.grasp_joints, target + [0, 0, clearance], orientation)
        grasp = self._solve(joints, target, orientation)
        yield from interpolate_joints(arm_joints, joints, 20, 0.03)
        for raised in np.linspace(clearance, 0, 25)[1:]:
            joints = self._solve(joints, target + [0, 0, raised], orientation)
            yield np.r_[joints, 0.03]
        yield from repeat(np.r_[grasp, 0.03], 5)
        yield from repeat(np.r_[grasp, 1.0], 12)

        # Follow the π₀.₅ carry and release segment in the same frame as the grasp.
        joints = grasp
        end = min(self.released + 6, len(self.actions))
        for index in range(self.closed + 5, end):
            position, rotation_at_step = self.reference_poses[index]
            target = anchor + rotation @ (position - self.grasp_cube)
            orientation = rotation @ rotation_at_step
            joints = self._solve(joints, target, orientation)
            yield np.r_[joints, 1.0 if index < self.released else 0.08]

        retreat = self._solve(joints, target + [0, 0, 0.10], orientation)
        yield from interpolate_joints(joints, retreat, 18, 0.03)
        yield from repeat(np.r_[retreat, 0.03])


def calibrate(env, actions):
    """Measure the successful nominal reference at the first closing command."""
    closed = int(np.flatnonzero(actions[:, -1] >= 0.5)[0])
    env.reset(0)
    for action in actions[:closed + 1]:
        env.step(action, CONTROL_STEPS)
    cube = env.model.body(CUBE).id
    return env.data.qpos[env.arm_qpos].copy(), env.data.xpos[cube].copy()


def evaluate(env, trajectory, pose_model, suites, approaches):
    reports = {}
    for name, (seeds, scale) in suites.items():
        trials = [[] for _ in approaches]
        env.reset(0)
        nominal_pose = estimate_pose(env, pose_model)
        references = []
        for approach in approaches:
            env.reset(0)
            references.append(rollout(env, trajectory.controls(nominal_pose, trajectory.home, approach)))

        for seed in seeds:
            offsets = set_start(env, seed, scale)
            pose = estimate_pose(env, pose_model)
            joints = env.data.qpos[env.arm_qpos].copy()
            context = {"seed": seed, **offsets, "estimated_pose": pose.tolist()}
            for index, approach in enumerate(approaches):
                if index:
                    set_start(env, seed, scale)
                result = rollout(env, trajectory.controls(pose, joints, approach))
                trials[index].append({**context, **result})

        reports[name] = [summarize(rows, reference) for rows, reference in zip(trials, references, strict=True)]
        for approach, row in zip(approaches, reports[name], strict=True):
            print(f"{name} {approach}: {row['successes']}/{row['trial_count']}", flush=True)
    return reports


def select_approach(reports):
    def score(index):
        original, wide = (reports[name][index] for name in TRAIN_SUITES)
        original_rate = original["successes"] / original["trial_count"]
        wide_rate = wide["successes"] / wide["trial_count"]
        return original_rate >= MIN_SUCCESS, wide_rate, original_rate

    return max(range(len(APPROACHES)), key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("train", "test", "fresh-test"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--pose-model", type=Path, default=POSE_MODEL)
    parser.add_argument("--source", type=Path, help="π₀.₅ bandit checkpoint supplying the recorded reference")
    parser.add_argument("--checkpoint", type=Path, help="Fitted grasp approach checkpoint")
    args = parser.parse_args()
    fitting = args.suite == "train"
    if (fitting and args.checkpoint) or (not fitting and (args.source or not args.checkpoint)):
        parser.error("Use --source with train and --checkpoint with either test suite.")

    source = (args.source or SOURCE) if fitting else args.checkpoint
    pose_digest = digest(args.pose_model)
    with np.load(source) as saved:
        actions = saved["actions"]
        metadata = json.loads(saved["metadata"].item())
        if not fitting:
            if metadata["pose_model_sha256"] != pose_digest:
                parser.error("Evaluation requires the camera pose estimator used for fitting.")
            grasp_joints, grasp_cube = saved["grasp_joints"], saved["grasp_cube"]

    args.output.mkdir(parents=True, exist_ok=False)
    env = SceneEnv(CUBE, {"ego": EGO_SIZE})
    try:
        if fitting:
            grasp_joints, grasp_cube = calibrate(env, actions)
        env.reset(0)
        trajectory = GraspApproachTrajectory(env, actions, grasp_joints, grasp_cube)
        with np.load(args.pose_model) as pose_model:
            pose_parameters = dict(pose_model)
        if fitting:
            approaches = APPROACHES
            evaluation = evaluate(env, trajectory, pose_parameters, TRAIN_SUITES, approaches)
            selected = select_approach(evaluation)
            metadata = {
                "source_checkpoint_sha256": digest(source),
                "pi05_checkpoint_sha256": metadata["pi05_checkpoint_sha256"],
                "trace_sha256": metadata["trace_sha256"],
                "pose_model_sha256": pose_digest,
                "approach": asdict(approaches[selected]),
                "training_seeds": {name: list(seeds) for name, (seeds, _) in TRAIN_SUITES.items()},
            }
            checkpoint = args.output / "checkpoint.npz"
            np.savez_compressed(checkpoint, actions=actions, grasp_joints=grasp_joints, grasp_cube=grasp_cube,
                                metadata=json.dumps(metadata, sort_keys=True))
        else:
            checkpoint = source
            approaches = (Approach(**metadata["approach"]),)
            suites = TEST_SUITES if args.suite == "test" else FRESH_TEST_SUITES
            evaluation = evaluate(env, trajectory, pose_parameters, suites, approaches)
    finally:
        env.close()

    report = {
        "suite": args.suite,
        "checkpoint_sha256": digest(checkpoint),
        "mujoco": version("mujoco"),
        "lerobot": version("lerobot"),
        "fps": FPS,
        "max_seconds": MAX_SECONDS,
        "hold_frames": 11,
        **metadata,
        "candidates": [asdict(approach) for approach in approaches],
        "evaluation": evaluation,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
