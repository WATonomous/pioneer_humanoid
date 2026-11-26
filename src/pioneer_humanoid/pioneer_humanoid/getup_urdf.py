"""The fall-recovery humanoid's URDF, with no Isaac imports: shared by the Isaac config (getup.py) and the GMR
retargeting model (tools/retarget/gmr_pioneer.py), so both see the same joints, ranges and root.

The whole-body URDF, with:
  * free joints: legs (12), waist_yaw, neck (2), arms (2 x 7). Fingers baked into a closed fist and fixed.
  * the elbow range fixed (RANGE_FIXES), the hips widened (HIP_UNLOCKED; unlock_hip=False keeps the URDF's),
  * efforts scaled by effort_scale, wrists at a fixed 15 Nm (FIXED_SCALE), joint speeds unlimited (VELOCITY_LIMIT),
  * re-rooted as pioneer_humanoid.leg_only does it: a ``base`` link at hip height, +X forward (the URDF's base_link has
    -Y forward; base_link = base * Rz(+90 deg), 0.847917 m below it).
Conventions (checked by FK): Hip_F + thigh forward, Hip_A + abduct, Knee - flex (0 = straight), shoulder_pitch - arm
forward, shoulder_roll + abduct (both sides), elbow - flex (0 = straight).
"""
from __future__ import annotations

import math
import os
import re

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ASSET = os.path.join(_REPO, "assets", "pioneer_whole_body_humanoid")
OUT = os.path.join(_REPO, "outputs", "fall_recovery", "assets")
HIP_HEIGHT = 0.847917     # as pioneer_humanoid.leg_only: hip pitch axes above the soles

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

# motor groups: joint regexes -> URDF effort (Nm)
GROUPS = {
    "hip_knee": ([r"Hip_F_.*", r"Knee_.*"], 222.0),
    "hip_abd": ([r"Hip_A_.*"], 120.0),
    "hip_rot": ([r"Hip_R_.*"], 60.0),
    "ankle": ([r"Ankle_P_.*", r"Ankle_R_.*"], 60.0),
    "waist": ([r"waist_yaw"], 60.0),
    "neck": ([r"neck_.*"], 5.0),
    "shoulder": ([r".*_shoulder_pitch", r".*_shoulder_roll"], 53.0),
    "upper_arm": ([r".*_upper_arm_yaw", r".*_elbow", r".*_forearm_roll"], 22.0),
    "wrist": ([r".*_wrist_dev", r".*_wrist_flex"], 2.0),
}

# groups whose cap is a fixed multiple of the URDF effort, whatever effort_scale says. The wrists: phase 0 showed every
# hand-loaded pose (push-up, all fours, sitting on the hands) needs 2-4.4x the URDF's 2 Nm (an estimate: no motor yet),
# and one-hand-loaded poses still hit 10 Nm, so 15 Nm (7.5x).
FIXED_SCALE = {"wrist": 7.5}

# joint speed limit (rad/s) for every joint, replacing the URDF's (Hip_F / Knee 3.67, arms 6, ankles / Hip_A / Hip_R ~20):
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

# a closed fist (as pioneer_humanoid.whole_body.FIST): knuckles, middle and tip joints curled, the thumb folded across
FIST = {
    f"{side}_{finger}{joint}": angle
    for side in ("l", "r")
    for finger in ("", "i_", "r_", "l_")
    for joint, angle in (("mcp", 1.4), ("pip", 1.5), ("dip", 1.2))
} | {f"{side}_th_{joint}": angle for side in ("l", "r") for joint, angle in (("c", 0.6), ("f", 0.9), ("mcp", 0.8), ("ip", 0.9))}


def effort_cap(group: str, effort_scale: float) -> float:
    """The torque limit (Nm) a group gets in a run with this effort_scale."""
    return GROUPS[group][1] * FIXED_SCALE.get(group, effort_scale)


def _bake_angle(src: str, joint: str, angle: float) -> str:
    """Give `joint`'s origin the rotation `angle` about its axis (as pioneer_humanoid.leg_only._bake_angle)."""
    block = re.search(rf'<joint name="{joint}" type="[^"]*">.*?</joint>', src, flags=re.S).group(0)
    x, y, z = (float(v) for v in re.search(r'<axis xyz="([^"]*)"', block).group(1).split())
    n = math.sqrt(x * x + y * y + z * z)
    x, y, z = x / n, y / n, z / n
    c, s_, t = math.cos(angle), math.sin(angle), 1 - math.cos(angle)
    r = [[t * x * x + c, t * x * y - s_ * z, t * x * z + s_ * y],
         [t * x * y + s_ * z, t * y * y + c, t * y * z - s_ * x],
         [t * x * z - s_ * y, t * y * z + s_ * x, t * z * z + c]]
    rpy = (math.atan2(r[2][1], r[2][2]), math.asin(-max(-1.0, min(1.0, r[2][0]))), math.atan2(r[1][0], r[0][0]))
    baked = re.sub(r'(<origin xyz="[^"]*")', rf'\1 rpy="{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"', block, count=1)
    return src.replace(block, baked)


def _set_range(src: str, name_re: str, lo: float, hi: float) -> str:
    return re.sub(rf'(<joint name="{name_re}".*?<limit[^>]*?)lower="[^"]*" upper="[^"]*"',
                  rf'\1lower="{lo:.4f}" upper="{hi:.4f}"', src, flags=re.S)


def getup_urdf_text(effort_scale: float = 2.0, unlock_hip: bool = True) -> str:
    src = open(os.path.join(ASSET, "pioneer_whole_body_humanoid.urdf")).read()
    src = re.sub(r'filename="([^"/][^"]*)"', lambda m: f'filename="{os.path.abspath(os.path.join(ASSET, m.group(1)))}"', src)
    for joint, angle in FIST.items():
        src = _bake_angle(src, joint, angle)
    free = "|".join(re.escape(f) for f in FREE)
    # every revolute joint whose name has none of the FREE fragments becomes fixed (the fingers)
    src = re.sub(r'(<joint name="(?![^"]*(?:' + free + r'))[^"]*" type=)"(revolute|prismatic|continuous)"', r'\1"fixed"', src)
    if unlock_hip:
        for prefix, (lo, hi) in HIP_UNLOCKED.items():
            src = _set_range(src, f"{prefix}_[LR]", lo, hi)
    for name_re, (lo, hi) in RANGE_FIXES.items():
        src = _set_range(src, name_re, lo, hi)
    src = re.sub(r'effort="([0-9.eE+-]+)"', lambda m: f'effort="{float(m.group(1)) * effort_scale:g}"', src)
    src = re.sub(r'velocity="[0-9.eE+-]+"', f'velocity="{VELOCITY_LIMIT:g}"', src)
    for group in FIXED_SCALE:
        for expr in GROUPS[group][0]:
            name_re = expr.replace(".*", '[^"]*')          # stay inside the name attribute (the sub runs with DOTALL)
            src = re.sub(rf'(<joint name="{name_re}".*?<limit[^>]*?)effort="[^"]*"',
                         rf'\1effort="{effort_cap(group, effort_scale):g}"', src, flags=re.S)
    root = ('<link name="base"/>\n  <joint name="base_to_base_link" type="fixed"><parent link="base"/><child link="base_link"/>'
            f'<origin xyz="0 0 {-HIP_HEIGHT}" rpy="0 0 1.5707963"/></joint>\n  <link name="base_link">')
    return src.replace('<link name="base_link">', root, 1)


def getup_urdf(effort_scale: float = 2.0, unlock_hip: bool = True) -> str:
    """Write the URDF (only when its text changed, so Isaac's USD cache stays valid) and return its path."""
    src = getup_urdf_text(effort_scale, unlock_hip)
    name = f"pioneer_getup_e{effort_scale:g}{'_hipfree' if unlock_hip else ''}"
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{name}.urdf")
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    return path
