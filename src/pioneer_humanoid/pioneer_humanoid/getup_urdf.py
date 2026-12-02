"""The fall-recovery humanoid's URDF, with no Isaac imports: shared by the Isaac config (getup.py) and the GMR
retargeting model (tools/retarget/gmr_pioneer.py), so both see the same joints, ranges and root.

The whole-body URDF, with:
  * free joints: legs (12), waist_yaw, neck (2), arms (2 x 7). Fingers baked into a closed fist and fixed.
  * the elbow range fixed (RANGE_FIXES), the hips widened (HIP_UNLOCKED),
  * (motor torques and speeds (MOTORS) are set in the Isaac config, getup.py, not in the URDF)
  * re-rooted as the walking tasks are (urdf_utils.reroot): a ``base`` link at hip height, +X forward.
Conventions (checked by FK): Hip_F + thigh forward, Hip_A + abduct, Knee - flex (0 = straight), shoulder_pitch - arm
forward, shoulder_roll + abduct (both sides), elbow - flex (0 = straight).
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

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

# Motors, from CubeMars' product pages. The legs, waist and arms run off the battery, about 41 V in service, so their
# no-load speed is the 48 V figure x 41/48 (peak torque does not change with voltage).
BUS_VOLTAGE = 41.0
_V = BUS_VOLTAGE / 48.0
_RPM = math.pi / 30.0


@dataclass(frozen=True)
class Motor:
    peak: float             # Nm
    stall: float            # Nm: torque-speed line, torque(v) = min(peak, stall (1 - v / no_load))
    no_load: float          # rad/s, at BUS_VOLTAGE
    friction: float         # Nm: back-drive torque, the upper end of the joint friction randomization


def _motor(peak, rated_torque, rated_rpm, listed_rpm, no_load_rpm, friction, v=_V):
    # the line through the datasheet's rated point (rated torque at rated/no-load speed) and no-load speed: on the low side,
    # as the rated point is the continuous (thermal) rating
    return Motor(peak, max(peak, rated_torque / (1.0 - rated_rpm / listed_rpm)), no_load_rpm * _RPM * v, friction)


MOTORS = {
    "AKH70-48": _motor(222.0, 74.0, 28, 35, 35, 2.22),
    # listed no-load 75 rpm, but KV 80 x 48 V / 64 gives 60: the lower one
    "AK80-64": _motor(120.0, 48.0, 48, 75, 60, 4.7),
    "AK60-39": _motor(72.0, 24.0, 70, 98, 98, 1.4),
    "AK10-9": _motor(53.0, 18.0, 235, 320, 320, 0.8),            # friction: estimate (not listed)
    "AK80-9": _motor(22.0, 9.0, 390, 570, 533, 0.5),             # no-load: KV 100 x 48 V / 9 (listed 570)
    "AK45-10": _motor(7.0, 2.5, 120, 150, 150, 0.3, v=1.0),      # on the regulated 24 V rail; friction: estimate
    "neck": Motor(5.0, 10.0, 6.0, 0.2),                          # no motor chosen: the URDF's estimate
}

# motor groups: joint regexes, motor, PD stiffness and damping (the walking tasks' gains); read by getup.py and
# tools/fall_recovery/measure_torque.py. The hands' wrist motor is not settled: AK45-10, as the arm's wrist.
SIM_MOTOR_GROUPS = {
    "hip_knee": ([r"Hip_F_.*", r"Knee_.*"], "AKH70-48", 200.0, 5.0),
    "hip_abd": ([r"Hip_A_.*"], "AK80-64", 150.0, 5.0),
    "hip_rot": ([r"Hip_R_.*"], "AK80-64", 150.0, 5.0),
    "ankle": ([r"Ankle_P_.*", r"Ankle_R_.*"], "AK60-39", 40.0, 2.0),
    "waist": ([r"waist_yaw"], "AK80-64", 100.0, 5.0),
    "neck": ([r"neck_.*"], "neck", 10.0, 0.5),
    "shoulder": ([r".*_shoulder_pitch", r".*_shoulder_roll"], "AK10-9", 40.0, 2.0),
    "upper_arm": ([r".*_upper_arm_yaw", r".*_elbow", r".*_forearm_roll"], "AK80-9", 40.0, 2.0),
    "wrist": ([r".*_wrist_dev", r".*_wrist_flex"], "AK45-10", 10.0, 0.5),
}

# PhysX's hard joint speed limit: out of the way, as falls and hits back-drive joints past their motors' speed. What a motor
# can drive is the torque-speed line above.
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
