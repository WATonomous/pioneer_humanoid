"""URDF text edits shared by the Isaac Lab configs, the GMR retargeting and the MuJoCo sim2sim. No Isaac imports."""
import math
import os
import re

HIP_HEIGHT = 0.847917  # hip pitch axes above the soles

# a closed fist: knuckles, middle and tip joints curled, the thumb folded across (all curl positive)
FIST = {
    f"{side}_{finger}{joint}": angle
    for side in ("l", "r")
    for finger in ("", "i_", "r_", "l_")
    for joint, angle in (("mcp", 1.4), ("pip", 1.5), ("dip", 1.2))
} | {f"{side}_th_{joint}": angle for side in ("l", "r") for joint, angle in (("c", 0.6), ("f", 0.9), ("mcp", 0.8), ("ip", 0.9))}


def absolutize_meshes(src: str, asset_dir: str) -> str:
    """Relative mesh paths -> absolute, so the URDF can be loaded from anywhere."""
    return re.sub(r'filename="([^"/][^"]*)"', lambda m: f'filename="{os.path.abspath(os.path.join(asset_dir, m.group(1)))}"', src)


def reroot(src: str) -> str:
    """Add a ``base`` root at hip height, +X forward (the URDF's base_link sits at the soles with -Y forward)."""
    root = (
        '<link name="base"/>\n'
        '  <joint name="base_to_base_link" type="fixed"><parent link="base"/><child link="base_link"/>'
        f'<origin xyz="0 0 {-HIP_HEIGHT}" rpy="0 0 1.5707963"/></joint>\n  <link name="base_link">'
    )
    return src.replace('<link name="base_link">', root, 1)


def bake_angle(src: str, joint: str, angle: float) -> str:
    """Give `joint`'s origin the rotation `angle` about its axis (its origin carries no rpy in these URDFs)."""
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
