"""Fit a camera-guided grasp approach for the recorded π₀.₅ cube trajectory."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import chain, repeat
from pathlib import Path
from statistics import mean, median

import numpy as np
from eval_rubiks_retarget import (
    CONTROL_STEPS,
    CUBE,
    FPS,
    MAX_SECONDS,
    CubeHoldMonitor,
    ElevatedHold,
    RetargetedTrajectory,
    rollout,
    summarize,
)
from train_rubiks_camera_pose import (
    EGO_SIZE,
    FRESH_TEST_SUITES,
    REST_Z,
    TEST_SUITES,
    SceneEnv,
    set_start,
)
from train_rubiks_pi05_bandit import POSE_MODEL, digest, estimate_pose

TRAIN_SUITES = {"original_range": (range(53700, 53740), 1), "wide_range": (range(53800, 53900), 3)}
SOURCE = Path(__file__).resolve().parents[2] / "models/rubiks_camera_pose/pi05-residual-bandit.npz"
APPROACH_SOURCE = SOURCE.with_name("pi05-grasp-approach.npz")
HOLD_SOURCE = SOURCE.with_name("pi05-elevated-hold.npz")
MIN_SUCCESS = 0.85
SPAWN_PLACEMENT_TOLERANCE_M = 0.005
# Counter the measured sideways shift as the gripper opens in the recording-era scene.
SPAWN_RELEASE_OFFSET_XY_M = (0.0, 0.0055)


@dataclass(frozen=True)
class Approach:
    height_m: float
    yaw_gain: float
    close_frames: int = 12
    lift_travel_m: float | None = None
    lift_frames: int = 12
    replay_lift: bool = False
    clearance_m: float = 0.12
    lower_frames: int | None = None
    retreat_m: float = 0.10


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

    def controls(self, pose, arm_joints, approach, hold_goal=None):
        yaw = approach.yaw_gain * (pose[2] - self.reference_yaw)
        cosine, sine = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        anchor = np.r_[pose[:2], REST_Z + approach.height_m]
        target = anchor + rotation @ (self.grasp_position - self.grasp_cube)
        orientation = rotation @ self.grasp_rotation

        # Move above the grasp before descending with the gripper open.
        clearance = approach.clearance_m
        joints = self._solve(self.grasp_joints, target + [0, 0, clearance], orientation)
        grasp = self._solve(joints, target, orientation)
        yield from interpolate_joints(arm_joints, joints, 20, 0.03)
        for raised in np.linspace(clearance, 0, 25)[1:]:
            joints = self._solve(joints, target + [0, 0, raised], orientation)
            yield np.r_[joints, 0.03]
        yield from repeat(np.r_[grasp, 0.03], 5)
        yield from repeat(np.r_[grasp, 1.0], approach.close_frames)

        if approach.lift_travel_m is not None:
            yield from self.lift_and_hold(grasp, target, rotation, approach, hold_goal)
            return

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

    def lift_and_hold(self, grasp, target, rotation, approach, hold_goal):
        if hold_goal is not None and hold_goal.placement_tolerance_m is not None:
            joints = grasp
            orientation = rotation @ self.grasp_rotation
            for fraction in np.linspace(0, 1, approach.lift_frames + 1)[1:]:
                blend = fraction**2 * (3 - 2 * fraction)
                joints = self._solve(joints, target + [0, 0, blend * approach.lift_travel_m], orientation)
                yield np.r_[joints, 1.0]
        elif approach.replay_lift:
            start = min(self.closed + 5, self.released - 1)
            peak = max(range(start, self.released), key=lambda index: self.reference_poses[index][0][2])
            reference_travel_m = self.reference_poses[peak][0][2] - self.grasp_position[2]
            if reference_travel_m <= 0:
                raise ValueError("The reference lift must rise above the grasp.")
            scale = approach.lift_travel_m / reference_travel_m
            joints = grasp
            for index in np.linspace(start, peak, approach.lift_frames).round().astype(int):
                position, orientation = self.reference_poses[index]
                offset = position - self.grasp_position
                offset[2] *= scale
                joints = self._solve(joints, target + rotation @ offset, rotation @ orientation)
                yield np.r_[joints, 1.0]
        else:
            joints = self._solve(grasp, target + [0, 0, approach.lift_travel_m], rotation @ self.grasp_rotation)
            yield from interpolate_joints(grasp, joints, approach.lift_frames, 1.0)
        hold = np.r_[joints, 1.0]
        if approach.lower_frames is None:
            yield from repeat(hold)
            return

        monitor = CubeHoldMonitor(self.env, hold_goal)
        while not monitor.update(monitor.height() >= hold_goal.height_m and monitor.gripping(monitor.contacts())):
            yield hold

        orientation = rotation @ self.grasp_rotation
        if monitor.placement_xy is not None:
            descent = self.return_to_spawn(joints, target[2] - 0.01, approach.lower_frames, monitor)
        else:
            # Aim just below the grasp pose and stop as soon as the table supports the cube.
            lowered = self._solve(grasp, target - [0, 0, 0.01], orientation)
            descent = chain(interpolate_joints(joints, lowered, approach.lower_frames, 1.0),
                            repeat(np.r_[lowered, 1.0]))
        for action in descent:
            yield action
            contacts = monitor.contacts()
            if monitor.gripping(contacts) and monitor.supported(contacts):
                break

        joints = action[:-1]
        yield from repeat(np.r_[joints, 0.03], 4)
        position, _ = self._wrist_pose(joints)
        retreat = self._solve(joints, position + [0, 0, approach.retreat_m], orientation)
        yield from interpolate_joints(joints, retreat, 12, 0.03)
        yield from repeat(np.r_[retreat, 0.03])

    def return_to_spawn(self, joints, lower_z, lower_frames, monitor):
        position, orientation = self._wrist_pose(joints)
        release_xy = monitor.placement_xy + SPAWN_RELEASE_OFFSET_XY_M
        offset = np.r_[release_xy - monitor.cube_xy(), 0]
        # Reserve time for the gripper to open and placement to settle after a late hold.
        carry_frames = 16
        available = round((MAX_SECONDS - self.env.data.time) * FPS) - 14
        scale = min(1.0, available / (carry_frames + lower_frames))
        carry_frames = max(6, round(carry_frames * scale))
        lower_frames = max(13, round(lower_frames * scale))
        # Carry at the verified hold height before starting a vertical descent.
        for fraction in np.linspace(0, 1, carry_frames + 1)[1:]:
            blend = fraction**2 * (3 - 2 * fraction)
            joints = self._solve(joints, position + blend * offset, orientation)
            yield np.r_[joints, 1.0]

        position += offset
        heights = np.linspace(position[2], lower_z, lower_frames + 1)[1:]
        for height in chain(heights, repeat(lower_z)):
            # Follow the cube center while lowering to correct for slip and wrist tracking error.
            correction = 0.25 * (release_xy - monitor.cube_xy())
            position[:2] += np.clip(correction, -0.002, 0.002)
            position[2] = height
            joints = self._solve(joints, position, orientation)
            yield np.r_[joints, 1.0]


def calibrate(env, actions):
    """Measure the successful nominal reference at the first closing command."""
    closed = int(np.flatnonzero(actions[:, -1] >= 0.5)[0])
    env.reset(0)
    for action in actions[:closed + 1]:
        env.step(action, CONTROL_STEPS)
    cube = env.model.body(CUBE).id
    return env.data.qpos[env.arm_qpos].copy(), env.data.xpos[cube].copy()


def evaluate(env, trajectory, pose_model, suites, approaches, hold_goal=None):
    reports = {}
    for name, (seeds, scale) in suites.items():
        trials = [[] for _ in approaches]
        env.reset(0)
        nominal_pose = estimate_pose(env, pose_model)
        references = []
        for approach in approaches:
            env.reset(0)
            references.append(rollout(env, trajectory.controls(nominal_pose, trajectory.home, approach, hold_goal),
                                      hold_goal=hold_goal))

        for seed in seeds:
            offsets = set_start(env, seed, scale)
            pose = estimate_pose(env, pose_model)
            joints = env.data.qpos[env.arm_qpos].copy()
            context = {"seed": seed, **offsets, "estimated_pose": pose.tolist()}
            for index, approach in enumerate(approaches):
                if index:
                    set_start(env, seed, scale)
                result = rollout(env, trajectory.controls(pose, joints, approach, hold_goal), hold_goal=hold_goal)
                trials[index].append({**context, **result})

        reports[name] = []
        for approach, rows, reference in zip(approaches, trials, references, strict=True):
            row = summarize(rows, reference)
            reports[name].append(row)
            outcome = f"{name} {approach}: {row['successes']}/{row['trial_count']}"
            if hold_goal:
                successful = [trial for trial in rows if trial["success"]]
                for metric in ("grasp_to_still_s", "height_to_still_s"):
                    row[f"median_{metric}"] = median(trial[metric] for trial in successful) if successful else None
                row["mean_grasp_to_still_cost_s"] = mean(
                    trial["grasp_to_still_s"] if trial["success"] else MAX_SECONDS for trial in rows
                )
                outcome += f", median grasp to still {row['median_grasp_to_still_s']} s"
                if hold_goal.place_after_hold:
                    row["mean_wrist_travel_cm"] = mean(trial["wrist_travel_cm"] for trial in successful) if successful else None
                    row["mean_joint_travel_rad"] = mean(trial["joint_travel_rad"] for trial in successful) if successful else None
                    outcome += f", mean wrist travel {row['mean_wrist_travel_cm']} cm"
                if hold_goal.placement_tolerance_m is not None:
                    row["verified_holds"] = sum(trial["still_height_cm"] is not None for trial in rows)
                    errors = [trial["placement_error_cm"] for trial in successful]
                    row["median_placement_error_cm"] = median(errors) if errors else None
                    outcome += f", median placement error {row['median_placement_error_cm']} cm"
            print(outcome, flush=True)
    return reports


def select_approach(reports):
    def score(index):
        original, wide = (reports[name][index] for name in TRAIN_SUITES)
        original_rate = original["successes"] / original["trial_count"]
        wide_rate = wide["successes"] / wide["trial_count"]
        return original_rate >= MIN_SUCCESS, wide_rate, original_rate

    return max(range(len(APPROACHES)), key=score)


def lift_candidates(baseline, goal):
    return (baseline,) + tuple(
        replace(baseline, close_frames=close, lift_travel_m=goal.height_m + margin, lift_frames=lift,
                replay_lift=replay)
        for replay, margin, close, lift in (
            (False, 0.02, 4, 8),
            (False, 0.04, 6, 12),
            (True, 0.05, 4, 9),
            (True, 0.05, 6, 12),
            (True, 0.05, 8, 15),
            (True, 0.06, 12, 15),
        )
    )


def motion_candidates(baseline, goal):
    # Preserve phase speeds as the lift increases, then compare faster and slower timings.
    lift_scale = (goal.height_m + 0.02) / 0.07
    descent_scale = (goal.height_m + 0.03) / 0.08
    candidates = tuple(
        replace(baseline, lift_travel_m=goal.height_m + lift_margin, clearance_m=clearance,
                lower_frames=max(1, round(lower * descent_scale)), retreat_m=retreat, close_frames=4,
                lift_frames=max(1, round(8 * lift_scale**lift_timing)), replay_lift=False)
        for lift_margin, clearance, lower, retreat, lift_timing in (
            (0.02, 0.12, 18, 0.10, 1.0),
            (0.02, 0.08, 18, 0.045, 0.5),
            (0.02, 0.06, 18, 0.035, 1.0),
            (0.02, 0.08, 26, 0.045, 1.25),
            (0.03, 0.07, 22, 0.040, 1.0),
        )
    )
    if goal.height_m > 0.10:
        # Try partial yaw alignment on taller lifts to improve grip across rotated starts.
        candidates += tuple(replace(candidates[-1], yaw_gain=gain) for gain in (0.25, 0.5))
    if goal.placement_tolerance_m is not None:
        # Compare shorter descents to leave more time for the verified hold and transfer.
        candidates += tuple(
            replace(candidate, lower_frames=max(1, round(candidate.lower_frames * 0.75)))
            for candidate in candidates[-2:]
        )
    return candidates


def select_lift(reports, approaches, minimize_motion=False):
    def score(index):
        rows = [suite[index] for suite in reports.values()]
        motion = ()
        if minimize_motion:
            motion = tuple(mean(row[metric] if row[metric] is not None else float("inf") for row in rows)
                           for metric in ("mean_wrist_travel_cm", "mean_joint_travel_rad"))
        return (
            -min(row["successes"] / row["trial_count"] for row in rows),
            -sum(row["successes"] for row in rows),
            *motion,
            mean(row["mean_grasp_to_still_cost_s"] for row in rows),
        )

    return min(range(len(approaches)), key=score)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("train", "test", "fresh-test"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for results")
    parser.add_argument("--pose-model", type=Path, default=POSE_MODEL)
    parser.add_argument("--source", type=Path, help="Reference or fitted checkpoint supplying the grasp")
    parser.add_argument("--checkpoint", type=Path, help="Fitted grasp approach checkpoint")
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument("--optimize-hold", action="store_true",
                        help="Fit the fastest lift to a stationary grasp at or above the target height")
    objective.add_argument("--optimize-motion", action="store_true",
                           help="Minimize travel while lifting, holding still, and setting down the cube")
    parser.add_argument("--lift-height-cm", type=float,
                        help="Target height above the resting cube (defaults to 15 cm when fitting return-to-spawn)")
    parser.add_argument("--return-to-spawn", action="store_true",
                        help="Return the cube to the nominal spawn point within 5 mm in XY")
    args = parser.parse_args()
    fitting = args.suite == "train"
    fitting_hold = args.optimize_hold or args.optimize_motion
    if (fitting and args.checkpoint) or (not fitting and (args.source or not args.checkpoint)):
        parser.error("Use --source with train and --checkpoint with either test suite.")
    if fitting_hold and not fitting:
        parser.error("Optimization requires --suite train.")
    if args.return_to_spawn and fitting and not args.optimize_motion:
        parser.error("--return-to-spawn requires --optimize-motion when fitting.")
    if args.lift_height_cm is not None and (
        not fitting_hold or not np.isfinite(args.lift_height_cm) or args.lift_height_cm <= 0
    ):
        parser.error("--lift-height-cm must be positive and requires a hold or motion fit.")

    default_source = HOLD_SOURCE if args.optimize_motion else APPROACH_SOURCE if args.optimize_hold else SOURCE
    source = (args.source or default_source) if fitting else args.checkpoint
    pose_digest = digest(args.pose_model)
    with np.load(source) as saved:
        actions = saved["actions"]
        metadata = json.loads(saved["metadata"].item())
        if fitting_hold or not fitting:
            if metadata["pose_model_sha256"] != pose_digest:
                parser.error("The source checkpoint requires its original camera pose estimator.")
            grasp_joints, grasp_cube = saved["grasp_joints"], saved["grasp_cube"]

    hold_goal = None
    if fitting_hold:
        previous_goal = ElevatedHold(**metadata.get("hold_goal", {}))
        height_m = previous_goal.height_m if args.lift_height_cm is None else args.lift_height_cm / 100
        if args.return_to_spawn and args.lift_height_cm is None:
            height_m = 0.15
        hold_goal = replace(
            previous_goal, height_m=height_m, place_after_hold=args.optimize_motion,
            placement_tolerance_m=previous_goal.placement_tolerance_m if args.optimize_motion else None,
        )
    elif not fitting and "hold_goal" in metadata:
        hold_goal = ElevatedHold(**metadata["hold_goal"])
    if args.return_to_spawn:
        if hold_goal is None or not hold_goal.place_after_hold:
            parser.error("--return-to-spawn requires a lift, hold, and placement checkpoint.")
        hold_goal = replace(hold_goal, placement_tolerance_m=SPAWN_PLACEMENT_TOLERANCE_M)
        metadata["hold_goal"] = asdict(hold_goal)

    args.output.mkdir(parents=True, exist_ok=False)
    env = SceneEnv(CUBE, {"ego": EGO_SIZE})
    try:
        if fitting and not fitting_hold:
            grasp_joints, grasp_cube = calibrate(env, actions)
        env.reset(0)
        trajectory = GraspApproachTrajectory(env, actions, grasp_joints, grasp_cube)
        with np.load(args.pose_model) as pose_model:
            pose_parameters = dict(pose_model)
        if fitting:
            if hold_goal:
                baseline = Approach(**metadata["approach"])
                approaches = motion_candidates(baseline, hold_goal) if args.optimize_motion else lift_candidates(baseline, hold_goal)
            else:
                approaches = APPROACHES
            evaluation = evaluate(env, trajectory, pose_parameters, TRAIN_SUITES, approaches, hold_goal)
            selected = select_lift(evaluation, approaches, args.optimize_motion) if hold_goal else select_approach(evaluation)
            metadata = {
                "source_checkpoint_sha256": digest(source),
                "pi05_checkpoint_sha256": metadata["pi05_checkpoint_sha256"],
                "trace_sha256": metadata["trace_sha256"],
                "pose_model_sha256": pose_digest,
                "approach": asdict(approaches[selected]),
                "training_seeds": {name: list(seeds) for name, (seeds, _) in TRAIN_SUITES.items()},
            }
            if hold_goal:
                baseline = approaches[0] if args.optimize_motion else baseline
                metadata.update(baseline_approach=asdict(baseline), hold_goal=asdict(hold_goal))
            checkpoint = args.output / "checkpoint.npz"
            np.savez_compressed(checkpoint, actions=actions, grasp_joints=grasp_joints, grasp_cube=grasp_cube,
                                metadata=json.dumps(metadata, sort_keys=True))
        else:
            checkpoint = source
            approaches = (Approach(**metadata["approach"]),)
            if "baseline_approach" in metadata and metadata["baseline_approach"] != metadata["approach"]:
                approaches = (Approach(**metadata["baseline_approach"]), *approaches)
            suites = TEST_SUITES if args.suite == "test" else FRESH_TEST_SUITES
            evaluation = evaluate(env, trajectory, pose_parameters, suites, approaches, hold_goal)
    finally:
        env.close()

    report = {
        "suite": args.suite,
        "checkpoint_sha256": digest(checkpoint),
        "mujoco": version("mujoco"),
        "lerobot": version("lerobot"),
        "fps": FPS,
        "max_seconds": MAX_SECONDS,
        "hold_frames": hold_goal.still_frames if hold_goal else 11,
        **metadata,
        "candidates": [asdict(approach) for approach in approaches],
        "evaluation": evaluation,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
