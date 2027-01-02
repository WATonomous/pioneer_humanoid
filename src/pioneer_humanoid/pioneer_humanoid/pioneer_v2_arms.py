"""The arms of the whole humanoid (assets/pioneer_v2_humanoid, grippers version) in joint_command's command frame.

Policies, the dataset schema, ArmPose and arm_calibration.yaml all use pioneer_bimanual_arm_8dof's angles: zero = arm hanging
with the elbow straight, + = flexion / abduction. pioneer_v2_humanoid has the same seven joints and gripper, but at its zero the
upper arm leans 7.8 deg forward with the forearm vertical, and four joints turn the other way. Never pass one model's angles to
the other unconverted:

    v2 = SIGN * command + OFFSET        (rad; the same for both arms: each model mirrors its right arm)

CPU only; mujoco is needed for humanoid_spec() alone.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .arm_8dof_params import ARM_JOINT_SUFFIXES

MODEL_DIR = Path(__file__).resolve().parents[3] / "assets" / "pioneer_v2_humanoid"
URDF_PATH = MODEL_DIR / "pioneer_grippers.urdf"
MJCF_PATH = MODEL_DIR / "pioneer_grippers.xml"

# In the ArmPose slots' order, which is ARM_JOINT_SUFFIXES': only shoulder_yaw has another name here.
V2_SUFFIXES = tuple({"shoulder_yaw": "upper_arm_yaw"}.get(j, j) for j in ARM_JOINT_SUFFIXES)
UPPER_ARM_TILT = math.atan2(0.135729, 0.990746)  # 7.8 deg: the upper_arm_yaw axis against vertical, at v2's zero
SIGN = np.array([-1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0])
OFFSET = np.array([UPPER_ARM_TILT, 0.0, 0.0, -UPPER_ARM_TILT, 0.0, 0.0, 0.0])
JAW_CLOSED = math.radians(22.5)  # jaw_a and jaw_b: 0 open


def joint_names(side: str) -> list[str]:
    return [f"{side[0]}_{j}" for j in V2_SUFFIXES]


def command_to_v2(q: np.ndarray) -> np.ndarray:
    """Seven command-frame angles (rad) -> this model's joint angles."""
    return SIGN * np.asarray(q, dtype=np.float64) + OFFSET


def v2_to_command(q: np.ndarray) -> np.ndarray:
    return SIGN * (np.asarray(q, dtype=np.float64) - OFFSET)


def command_limits(side: str) -> np.ndarray:
    """(7, 2) rad: this model's joint limits in the command frame."""
    joints = {j.get("name"): j.find("limit") for j in ET.parse(URDF_PATH).getroot().findall("joint")}
    ends = np.array([[float(joints[n].get(k)) for n in joint_names(side)] for k in ("lower", "upper")])
    return np.sort(np.stack([v2_to_command(q) for q in ends], axis=1), axis=1)


def humanoid_spec():
    """MjSpec of the whole robot, pelvis fixed, with gravity acting on it: the .xml has gravcomp=1 on every link, so its arms
    weigh nothing and would never show the sag the real ones have."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(MJCF_PATH))
    for body in spec.bodies[1:]:
        body.gravcomp = 0.0
    return spec
