"""The fall-recovery humanoid's URDF, with no Isaac imports: shared by the Isaac config (getup.py) and the GMR
retargeting model (tools/retarget/gmr_pioneer.py), so both see the same joints, ranges and root.

The whole-body URDF, with:
  * free joints: legs (12), waist_yaw, neck (2), arms (2 x 7). Fingers baked into a closed fist and fixed.
  * the elbow range fixed (RANGE_FIXES), the hips widened (HIP_UNLOCKED),
  * (torque limits per motor group and joint speeds are set in the Isaac config, getup.py, not in the URDF)
  * re-rooted as the walking tasks are (urdf_utils.reroot): a ``base`` link at hip height, +X forward.
Conventions (checked by FK): Hip_F + thigh forward, Hip_A + abduct, Knee - flex (0 = straight), shoulder_pitch - arm
forward, shoulder_roll + abduct (both sides), elbow - flex (0 = straight).
"""
from __future__ import annotations

import math
import os
import re

from .urdf_utils import FIST, absolutize_meshes, bake_angle, reroot

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ASSET = os.path.join(_REPO, "assets", "pioneer_whole_body_humanoid")
OUT = os.path.join(_REPO, "outputs", "fall_recovery", "assets")

# rad; (lower, upper)
HIP_UNLOCKED = {
    "Hip_F": (math.radians(-35.0), math.radians(140.0)),
    "Hip_A": (math.radians(-30.0), math.radians(60.0)),
    "Hip_R": (math.radians(-90.0), math.radians(90.0)),
}

# URDF ranges that are wrong for this robot, fixed always. The whole-body URDF gives the elbows -125..+90 deg, but 0 is
# the straight arm (both sides flex negative), so everything above 0 bends the forearm backwards. (The asset's URDF
# still has it; the -125..+90 looks inherited from the bimanual arm model, whose arms have mirrored signs.)
RANGE_FIXES = {
    "[lr]_elbow": (math.radians(-125.0), 0.0),
}

# motor groups: joint regexes, torque limit (Nm, from measured use: TRAINING_NOTES.md), PD stiffness and damping (the
# walking tasks' gains); read by getup.py and tools/fall_recovery/measure_torque.py
SIM_MOTOR_GROUPS = {
    "hip_knee": ([r"Hip_F_.*", r"Knee_.*"], 200.0, 200.0, 5.0),
    "hip_abd": ([r"Hip_A_.*"], 120.0, 150.0, 5.0),
    "hip_rot": ([r"Hip_R_.*"], 120.0, 150.0, 5.0),
    "ankle": ([r"Ankle_P_.*", r"Ankle_R_.*"], 72.0, 40.0, 2.0),
    "waist": ([r"waist_yaw"], 100.0, 100.0, 5.0),
    "neck": ([r"neck_.*"], 8.0, 10.0, 0.5),
    "shoulder": ([r".*_shoulder_pitch", r".*_shoulder_roll"], 60.0, 40.0, 2.0),
    "upper_arm": ([r".*_upper_arm_yaw", r".*_elbow", r".*_forearm_roll"], 44.0, 40.0, 2.0),
    "wrist": ([r".*_wrist_dev", r".*_wrist_flex"], 15.0, 10.0, 0.5),
}

# joint speed limit (rad/s) for every joint, instead of the URDF's (Hip_F / Knee 3.67, Hip_A / Hip_R 7.85, ankles 10.3, arms 6):
# effectively unlimited. Retargeted human get-ups reach 5-8 rad/s at p99 on the hips and knees.
VELOCITY_LIMIT = 100.0

# the paper's nine contact bodies (feet, knees, hands, elbows, pelvis) + the torso (back / chest: the Pioneer can't bend
# at the waist to keep it off the floor), each a group of links: the contact point is the group's lowest box corner.
# Groups from where the retargeted clips actually touch: kneeling lands on the thigh box's lower end, side-lying on the
# upper arm and the side of the hip, lying on the shoulders (arm_link1/2) as much as on the torso box.
# (contact labels: tools/retarget/postprocess.py; tracking rewards / targets: humanoid_rl_tasks.getup)
CONTACT_GROUPS = {
    **{f"{s}_foot": [f"{s}_foot", f"{s}_ankle_cross"] for s in "lr"},
    **{f"{s}_knee": [f"{s}_thigh", f"{s}_shank_foot"] for s in "lr"},
    **{f"{s}_hand": [f"{s}_hand_H", f"{s}_hand_W"] for s in "lr"},
    **{f"{s}_elbow": [f"{s}_arm_link3", f"{s}_arm_link4", f"{s}_forearm"] for s in "lr"},
    "pelvis": ["base", "l_hip_pitch_link", "r_hip_pitch_link", "l_hip_roll_link", "r_hip_roll_link"],
    "torso": ["torso", "neck_link", "head", "l_arm_link1", "r_arm_link1", "l_arm_link2", "r_arm_link2"],
}

FREE = ["Hip_", "Knee_", "Ankle_", "waist_yaw", "neck_", "_shoulder_", "_upper_arm_yaw", "_elbow", "_forearm_roll", "_wrist_"]


def _set_range(src: str, name_re: str, lo: float, hi: float) -> str:
    return re.sub(rf'(<joint name="{name_re}".*?<limit[^>]*?)lower="[^"]*" upper="[^"]*"',
                  rf'\1lower="{lo:.4f}" upper="{hi:.4f}"', src, flags=re.S)


def getup_urdf_text() -> str:
    src = open(os.path.join(ASSET, "pioneer_whole_body_humanoid.urdf")).read()
    src = absolutize_meshes(src, ASSET)
    for joint, angle in FIST.items():
        src = bake_angle(src, joint, angle)
    free = "|".join(re.escape(f) for f in FREE)
    # every revolute joint whose name has none of the FREE fragments becomes fixed (the fingers)
    src = re.sub(r'(<joint name="(?![^"]*(?:' + free + r'))[^"]*" type=)"(revolute|prismatic|continuous)"', r'\1"fixed"', src)
    for prefix, (lo, hi) in HIP_UNLOCKED.items():
        src = _set_range(src, f"{prefix}_[LR]", lo, hi)
    for name_re, (lo, hi) in RANGE_FIXES.items():
        src = _set_range(src, name_re, lo, hi)
    return reroot(src)


def getup_urdf() -> str:
    """Write the URDF (only when its text changed, so Isaac's USD cache stays valid) and return its path."""
    src = getup_urdf_text()
    name = "pioneer_getup"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.urdf")
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    return path
