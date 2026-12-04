"""Arm and leg limits (<limb>_calibration.yaml, <limb>_actuators.yaml), read the way
joint_command reads them. Used by roundtrip.py, telemetry_record.py and calibrate_actuators.py.
No ROS imports.

Frames (see joint_command_core.cpp applyCalibration):
  command frame  degrees, what ArmPose carries and what the limits are written in. It IS the
                 URDF frame: zero = hanging (URDF zero), direction = the URDF's positive way
  motor frame    direction * (q_cmd - zero_offset) degrees; MIT drives take it in radians
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# The seven ArmPose slots, in message order -- identical to joint_command_core.cpp's armJointPaths().
# On pioneer_bimanual_arm_8dof: shoulder_pitch, shoulder_roll, shoulder_yaw, elbow, forearm_roll
# (elbow.yaw), wrist_pitch, wrist_yaw.
ARM_POSE_JOINTS = [
    ("shoulder", "pitch"), ("shoulder", "roll"), ("shoulder", "yaw"),
    ("elbow", "pitch"), ("elbow", "yaw"), ("wrist", "pitch"), ("wrist", "yaw"),
]
ARM_POSE_NAMES = [f"{group}.{joint}" for group, joint in ARM_POSE_JOINTS]


def arm_pose_topic(arm_side: str) -> str:
    """The ArmPose topic joint_command listens on for this arm (joint_command_node.cpp)."""
    return f"/arm/{arm_side}/joint_targets"


# The six LegPose slots, in message order (LegPose.msg) -- joint_command_core.cpp's legJointPaths().
LEG_POSE_JOINTS = [
    ("hip", "pitch"), ("hip", "roll"), ("hip", "yaw"),
    ("knee", "pitch"), ("ankle", "pitch"), ("ankle", "roll"),
]
LEG_POSE_NAMES = [f"{group}.{joint}" for group, joint in LEG_POSE_JOINTS]


def pose_joints(limb: str) -> List[Tuple[str, str]]:
    return LEG_POSE_JOINTS if limb == "leg" else ARM_POSE_JOINTS


def pose_topic(limb: str, side: str) -> str:
    """The ArmPose / LegPose topic joint_command listens on for this limb."""
    return f"/{limb}/{side}/joint_targets"


# The repo copy, found relative to this file (src/interfacing/can/scripts -> src/interfacing).
_REPO_CONFIG = Path(__file__).resolve().parents[2] / "joint_command" / "config"

DEFAULT_CALIBRATIONS = [
    "/calibration/arm_calibration.yaml",  # bind-mounted in both containers
    "/opt/joint_command_config/arm_calibration.yaml",  # config dir, mounted in both containers
    "/root/ament_ws/src/interfacing/joint_command/config/arm_calibration.yaml",
    "/root/ament_ws/src/joint_command/config/arm_calibration.yaml",
    str(_REPO_CONFIG / "arm_calibration.yaml"),
]


def actuator_configs(limb: str) -> List[str]:
    filename = f"{limb}_actuators.yaml"
    return [
        f"/opt/joint_command_config/{filename}",
        f"/root/ament_ws/src/joint_command/config/{filename}",
        f"/root/ament_ws/src/interfacing/joint_command/config/{filename}",
        str(_REPO_CONFIG / filename)
    ]


# can/config/mit_profiles.yaml: which protocol family each drive speaks (gl2 | akv2 | akv3).
MIT_PROFILES = [
    str(Path(__file__).resolve().parent.parent / "config" / "mit_profiles.yaml"),
    "/opt/watonomous/can/share/can/config/mit_profiles.yaml",
]

# Keys a joint block may override; anything missing falls back to safety.global, exactly as
# JointCommandCore::loadJointSafetyConfig does.
_SAFETY_KEYS = ("active", "velocity_max", "delta_max", "control_type", "mit_kp", "mit_kd",
                "mit_max_torque", "mit_max_track_err", "mit_feedback_timeout",
                "mit_max_temperature", "mit_family",
                "mit_fault_kd", "enable_position_clamp", "enable_velocity_limit",
                "gravity_ff_scale", "gravity_ff_max_torque", "gravity_assume_deg")


def _first_existing(candidates: List[str]) -> Optional[Path]:
    for path in candidates:
        try:
            if path and Path(path).exists():
                return Path(path)
        except PermissionError:  # e.g. /root/... as a non-root container user (py3.10 raises)
            continue
    return None


def calibration_configs(limb: str) -> List[str]:
    return [p.replace("arm_calibration.yaml", f"{limb}_calibration.yaml")
            for p in DEFAULT_CALIBRATIONS]


def find_calibration(explicit: Optional[str], limb: str = "arm") -> Path:
    candidates = calibration_configs(limb)
    found = _first_existing([explicit] if explicit else candidates)
    if found is None:
        raise SystemExit(f"could not find {limb}_calibration.yaml; pass --calibration PATH "
                         f"(looked in: {', '.join(candidates)})")
    return found


def find_actuators(explicit: Optional[str], limb: str = "arm") -> Optional[Path]:
    return _first_existing([explicit] if explicit else actuator_configs(limb))


def load_mit_profiles(path: Path) -> dict:
    """{"<id>": profile} from mit_profiles.yaml's upper and lower bus sections."""
    root = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return {**(root.get("upper") or {}), **(root.get("lower") or {})}


def drive_family(motor_id: int) -> Optional[str]:
    """mit_profiles.yaml family for this id (gl2 / akv2 / akv3), or None if unknown."""
    path = _first_existing(MIT_PROFILES)
    if path is None:
        return None
    return (load_mit_profiles(path).get(str(motor_id)) or {}).get("family")


def installed_joint_command_config() -> Optional[Path]:
    """joint_command_node's INSTALLED config dir -- what it enforces until rebuilt (needs ROS)."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return Path(get_package_share_directory("joint_command")) / "config"
    except Exception:  # noqa: BLE001 - no ROS, or the package is not installed here
        return None


def same_yaml(a: Path, b: Path) -> bool:
    """Equal content, ignoring comments and formatting."""
    return (yaml.safe_load(a.read_text(encoding="utf-8")) ==
            yaml.safe_load(b.read_text(encoding="utf-8")))


def load_joint_map(path: Path, arm_side: str, limb: str = "arm") -> Dict[int, dict]:
    """-> {motor_id: {"name", "side", "direction", "zero_offset", "lower", "upper", "slot",
    "calibrated"}}. A null direction / zero_offset (a joint not calibrated yet) gives
    calibrated=False with direction 1 and zero_offset 0 as placeholders: never move it."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if arm_side not in data:
        raise SystemExit(f"arm side '{arm_side}' not in {path} (have {list(data)})")

    out: Dict[int, dict] = {}

    def walk(node, prefix: str) -> None:
        if not isinstance(node, dict):
            return
        if "can_id" in node:
            calibrated = node.get("direction", 1) is not None and \
                node.get("zero_offset", 0.0) is not None
            out[int(node["can_id"])] = {
                "name": prefix,
                "side": arm_side,
                "direction": float(node.get("direction") or 1) if calibrated else 1.0,
                "zero_offset": float(node.get("zero_offset", 0.0)) if calibrated else 0.0,
                "calibrated": calibrated,
                "lower": float(node.get("lower_limit", float("-inf"))),
                "upper": float(node.get("upper_limit", float("inf"))),
                "limit_range": bool(node.get("limit_range", False)),
                "slot": None,
            }
            return
        for key, child in node.items():
            walk(child, f"{prefix}.{key}" if prefix else key)

    walk(data[arm_side], "")
    # Tag the joints an ArmPose (seven) / LegPose (six) carries, so their setpoints can be matched up.
    for slot, (group, joint) in enumerate(pose_joints(limb)):
        node = data[arm_side].get(group, {}).get(joint)
        if node and int(node["can_id"]) in out:
            out[int(node["can_id"])]["slot"] = slot
    return out


def load_joint_safety(path: Optional[Path],
                      arm_side: str) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """-> (global block, {"group.joint": arm_side's joint block merged over global})."""
    if path is None:
        return {}, {}
    cfg = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("safety", {}) or {}
    default = cfg.get("global", {}) or {}
    joints: Dict[str, Dict[str, Any]] = {}
    for group, members in (cfg.get(arm_side) or {}).items():
        for joint, node in (members or {}).items():
            node = node or {}
            joints[f"{group}.{joint}"] = {key: node.get(key, default.get(key))
                                          for key in _SAFETY_KEYS}
    return default, joints


def joint_safety(path: Optional[Path], arm_side: str, name: str) -> Dict[str, Any]:
    """One joint's effective block; a joint with no entry (e.g. the gripper) gets global."""
    default, joints = load_joint_safety(path, arm_side)
    if name in joints:
        return joints[name]
    return {key: default.get(key) for key in _SAFETY_KEYS}


def load_actuator_limits(explicit: Optional[str], arm_side: str):
    """({joint: velocity_max_dps}, {joint: mit thresholds}) for the plots; empty if missing."""
    _, joints = load_joint_safety(find_actuators(explicit), arm_side)
    vmax, mit = {}, {}
    for name, block in joints.items():
        vmax[name] = float(block.get("velocity_max") or 0)
        if int(block.get("control_type") if block.get("control_type") is not None else -1) == 0:
            mit[name] = {
                "mit_kp": block.get("mit_kp"),
                "mit_kd": block.get("mit_kd"),
                "max_torque_nm": block.get("mit_max_torque"),
                "max_track_err_deg": block.get("mit_max_track_err"),
                "max_temperature_c": block.get("mit_max_temperature"),
            }
    return vmax, mit


def max_torque_by_joint(explicit: Optional[str], arm_side: str) -> Dict[str, float]:
    """Every joint's mit_max_torque, MIT or not -- the cap a run is judged against."""
    _, joints = load_joint_safety(find_actuators(explicit), arm_side)
    return {name: float(block["mit_max_torque"]) for name, block in joints.items()
            if block.get("mit_max_torque") is not None}


def motor_to_cmd_deg(info: dict, motor_deg: float) -> float:
    """Inverse of joint_command's calibration: cmd = zero_offset + motor / direction."""
    return info["zero_offset"] + motor_deg / (info["direction"] or 1.0)


def gripper_position(info: dict, cmd_deg: float) -> float:
    """Gripper command angle -> position, 0 = open (its calibrated zero) .. 1 = closed
    (upper_limit), as joint_command maps it. Not clamped, so a bad calibration shows. NaN while
    the gripper has no closed limit yet (upper_limit 0: not calibrated)."""
    return cmd_deg / info["upper"] if info["upper"] else float("nan")


def cmd_to_motor_deg(info: dict, cmd_deg: float) -> float:
    """joint_command's calibration: motor = direction * (cmd - zero_offset)."""
    return (info["direction"] or 1.0) * (cmd_deg - info["zero_offset"])


def motor_frame_limits_deg(info: dict) -> Tuple[Optional[float], Optional[float]]:
    """Command-frame limits in the motor frame (deg, low first); (None, None) without limits."""
    if not info.get("limit_range"):
        return (None, None)
    a = cmd_to_motor_deg(info, info["lower"])
    b = cmd_to_motor_deg(info, info["upper"])
    return (min(a, b), max(a, b))
