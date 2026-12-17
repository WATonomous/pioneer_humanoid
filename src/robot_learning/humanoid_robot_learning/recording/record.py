"""Record teleoperation data from ROS 2 (real arm) or dry-run tests."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

from humanoid_robot_learning.recording.record_loop import run_record_loop
from humanoid_robot_learning.recording.recorder import RecordSettings
from humanoid_robot_learning.recording.record_utils import resolve_config_path, resolve_dataset_root
from humanoid_robot_learning.recording.arm_pose_io import arm_pose_joint_names
from humanoid_robot_learning.recording.schema import enabled_images, load_yaml, select_arms, select_cameras
from humanoid_robot_learning.recording.sinks import parse_sink_names
from humanoid_robot_learning.recording.snapshot import ObservationSnapshot

logger = logging.getLogger(__name__)

_PKG_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCHEMA = _PKG_ROOT / "config" / "pioneer_8dof_dataset_schema.yaml"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Record demonstrations to LeRobot and/or HDF5 (WATO humanoid arm, ROS 2). "
        "Keys: S start a take, N stop and save it, D delete the last saved take, ESC quit. "
        "Each take is its own dataset folder; combine them with humanoid-merge-takes."
    )
    parser.add_argument(
        "--schema",
        type=str,
        default=str(_DEFAULT_SCHEMA),
        help="dataset_schema YAML (default: config/pioneer_8dof_dataset_schema.yaml)",
    )
    parser.add_argument(
        "--arms",
        choices=("left", "right"),
        default="left",
        help="the arm to record: its ArmPose topic, joint names, gripper and dataset name (default: left)",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default=None,
        help="cameras to record, e.g. 'wrist_right' or 'none' (default: the recorded arm's wrist camera)",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Output directory; each run adds a session folder NNN/ of take_NNN/ datasets "
        "(default: <repo>/<schema record.root>_<arm>_arm/real)",
    )
    parser.add_argument(
        "--sink",
        type=str,
        default="lerobot",
        help="Output sinks: lerobot, hdf5, or comma-separated (e.g. lerobot,hdf5)",
    )
    parser.add_argument("--num_episodes", type=int, default=10,
                        help="Takes to save this session (deleted takes don't count)")
    parser.add_argument("--task_description", type=str, default="humanoid demonstration")
    parser.add_argument(
        "--episode_time_s",
        type=float,
        default=None,
        help="Auto-stop and save each take after N seconds (as if N were pressed)",
    )
    parser.add_argument(
        "--reset_time_s",
        type=float,
        default=5.0,
        help="Pause between takes, --auto_start only",
    )
    parser.add_argument(
        "--auto_start",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Start each take without pressing S (on automatically when no keyboard is available)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Synthetic data only; no ROS (tests write path)",
    )
    parser.add_argument(
        "--gripper_state",
        choices=("feedback", "action"),
        default="feedback",
        help="gripper state: the gripper motor's measured closure (default; frames without a "
        "fresh reading are skipped), or a copy of the commanded closure (gripper unpowered)",
    )
    parser.add_argument(
        "--gripper_calibration",
        type=str,
        default=None,
        help="arm_calibration.yaml for the gripper feedback (default: same lookup as joint_command)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args(argv)


def _check_real_support(cfg: dict[str, Any], side: str) -> None:
    """Fail fast on schema fields the real arm cannot supply yet."""
    problems = []
    names = list(cfg["joint_names"])
    supplied = [*arm_pose_joint_names(side), f"{side}_gripper"]  # GripperRecordBuffer's 8 values
    if names != supplied:
        missing = [n for n in names if n not in supplied]
        problems.append(f"joint_names {missing or names} have no ROS source (the recorder supplies {supplied})")
    no_topic = [k for k, spec in enabled_images(cfg).items() if not spec.get("topic")]
    if no_topic:
        problems.append(f"cameras {no_topic} have no ROS topic (use --cameras to pick others)")
    if problems:
        raise SystemExit("Real recording not supported for this schema yet:\n  " + "\n  ".join(problems))


class _SnapshotSource:
    def maybe_spin(self) -> None:
        pass

    def cleanup(self) -> None:
        pass


class _DryRunSource(_SnapshotSource):
    def __init__(self, image_shapes: dict[str, tuple[int, int]], dim: int) -> None:
        self._image_shapes = image_shapes
        self._dim = dim
        self._t0 = time.monotonic()

    def __call__(self) -> ObservationSnapshot:
        from humanoid_robot_learning.recording.record_loop import dry_snapshot

        return dry_snapshot(time.monotonic() - self._t0, self._image_shapes, self._dim)


class _RosSource(_SnapshotSource):
    def __init__(self, cfg: dict[str, Any], *, gripper_state: str, gripper_calibration: str | None,
                 arm_side: str) -> None:
        import rclpy
        from rclpy.node import Node

        from humanoid_robot_learning.recording.record_gripper import GripperRecordBuffer

        self._rclpy = rclpy
        rclpy.init()
        self._node = Node("humanoid_record")
        self._buffer = GripperRecordBuffer(
            self._node, cfg, gripper_state=gripper_state, calibration=gripper_calibration, arm_side=arm_side
        )

    def maybe_spin(self) -> None:
        # spin_once handles one message: read every waiting one (at most 50), or images queue up and go stale.
        for _ in range(50):
            self._rclpy.spin_once(self._node, timeout_sec=0.0)

    def __call__(self) -> ObservationSnapshot:
        return self._buffer.snapshot()

    def cleanup(self) -> None:
        self._node.destroy_node()
        self._rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    schema_path = resolve_config_path(args.schema, anchor=_PKG_ROOT)
    side = args.arms
    try:
        cfg = select_cameras(load_yaml(schema_path), args.cameras or f"wrist_{side}")
    except ValueError as exc:
        raise SystemExit(f"--cameras: {exc}") from exc
    cfg = select_arms(cfg, [side])  # one ArmPose topic carries one arm
    ros_cfg = cfg.get("ros") or {}
    if ros_cfg.get("action_topic"):
        cfg["ros"] = {**ros_cfg, "action_topic": ros_cfg["action_topic"].format(side=side)}
    if not args.dry_run:
        _check_real_support(cfg, side)
    image_shapes = {k: (int(v["height"]), int(v["width"])) for k, v in enabled_images(cfg).items()}
    dim = len(cfg["joint_names"])

    record_root = resolve_dataset_root(cfg, args.dataset_root, subdir="real")

    settings = RecordSettings(
        num_episodes=args.num_episodes,
        task_description=args.task_description,
        episode_time_s=args.episode_time_s,
        reset_time_s=args.reset_time_s,
        auto_start=args.auto_start,
    )
    sink_names = parse_sink_names(args.sink)

    if args.dry_run:
        source: _SnapshotSource = _DryRunSource(image_shapes, dim)
    else:
        source = _RosSource(cfg, gripper_state=args.gripper_state, gripper_calibration=args.gripper_calibration,
                            arm_side=side)

    output_dir = run_record_loop(
        cfg,
        source,
        settings,
        record_root=record_root,
        sink_names=sink_names,
        dry_run=args.dry_run,
    )
    print(f"Takes saved under: {output_dir} (combine them with humanoid-merge-takes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
