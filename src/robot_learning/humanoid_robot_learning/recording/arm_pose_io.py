"""Convert common_msgs/ArmPose to flat joint vectors for LeRobot datasets."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    pass

# Same order as joint_command_core.cpp armPoseToMotorCmds.
JOINT_ORDER_DOC = (
    "shoulder pitch, roll, yaw; elbow pitch, forearm roll (ArmPose elbow[1]); wrist pitch, yaw"
)
# Schema joint names ArmPose can supply, in arm_pose_to_vector order.
ARM_POSE_JOINT_NAMES = (
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_forearm_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
)


def deg_to_rad(values: np.ndarray) -> np.ndarray:
    return values.astype(np.float32) * (math.pi / 180.0)


def rad_to_deg(values: np.ndarray) -> np.ndarray:
    return values.astype(np.float64) * (180.0 / math.pi)


def arm_pose_to_vector_deg(msg: Any) -> np.ndarray:
    """Extract the seven arm joint angles in degrees from ArmPose."""
    if len(msg.shoulder.position) < 3:
        raise ValueError("ArmPose.shoulder.position needs 3 elements")
    if len(msg.elbow.position) < 2:
        raise ValueError("ArmPose.elbow.position needs 2 elements")
    if len(msg.wrist.position) < 2:
        raise ValueError("ArmPose.wrist.position needs 2 elements (pitch, yaw)")

    return np.array(
        [
            float(msg.shoulder.position[0]),
            float(msg.shoulder.position[1]),
            float(msg.shoulder.position[2]),
            float(msg.elbow.position[0]),
            float(msg.elbow.position[1]),
            float(msg.wrist.position[0]),
            float(msg.wrist.position[1]),
        ],
        dtype=np.float64,
    )


def arm_pose_to_vector(
    msg: Any,
    *,
    input_unit: str = "deg",
    output_unit: str = "rad",
) -> np.ndarray:
    """Flatten ArmPose to (7,) float32 in the requested output unit."""
    vec = arm_pose_to_vector_deg(msg)
    if input_unit == output_unit:
        return vec.astype(np.float32)
    if input_unit == "deg" and output_unit == "rad":
        return deg_to_rad(vec)
    if input_unit == "rad" and output_unit == "deg":
        return rad_to_deg(vec).astype(np.float32)
    raise ValueError(f"Unsupported unit conversion: {input_unit} -> {output_unit}")


def vector_to_arm_pose(msg_type: Any, q_deg: np.ndarray, *, is_left: bool = True, gripper: float | None = None, name: str = "") -> Any:
    """Inverse of arm_pose_to_vector_deg: an ArmPose of seven joint targets (deg, command frame).

    gripper: 0 open .. 1 closed; None leaves the gripper where it is.
    """
    q = [float(a) for a in np.asarray(q_deg, dtype=np.float64).reshape(-1)]
    if len(q) != len(ARM_POSE_JOINT_NAMES):
        raise ValueError(f"an ArmPose is {len(ARM_POSE_JOINT_NAMES)} joint targets, got {len(q)}")
    msg = msg_type()
    msg.name = name
    msg.is_left = is_left
    msg.shoulder.position, msg.elbow.position, msg.wrist.position = q[0:3], q[3:5], q[5:7]
    msg.include_gripper = gripper is not None
    msg.gripper_position = 0.0 if gripper is None else float(np.clip(gripper, 0.0, 1.0))
    return msg
