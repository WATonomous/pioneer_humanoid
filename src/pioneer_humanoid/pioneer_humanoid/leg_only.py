"""Isaac Lab config of the Pioneer leg-only humanoid (assets/pioneer_leg_only_humanoid), for learning to walk.

The URDF's root frame sits at the soles with -Y forward. Isaac Lab's velocity tasks expect the root at the pelvis with
+X forward, so the URDF is loaded through a copy with a ``base`` root at hip height, turned 90 degrees about Z.
"""
import os
import re

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.spawners.from_files import spawn_from_urdf

from .leg_motors import ARMATURE, FRICTION, SPEED
from .urdf_utils import absolutize_meshes, bake_angle, reroot

_ASSET_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "assets", "pioneer_leg_only_humanoid"))
_OUT_DIR = os.path.abspath(os.path.join(_ASSET_DIR, "..", "..", "outputs", "rl", "assets", "pioneer_leg_only_humanoid"))


def _isaac_urdf(asset: str = "pioneer_leg_only_humanoid", urdf: str = "pioneer_leg_only_humanoid.urdf", legs_only: bool = False,
                keep: tuple[str, ...] = (), name: str | None = None, pose: dict[str, float] | None = None) -> str:
    """An Isaac copy of an asset's URDF, re-rooted; ``legs_only`` turns every joint but the 12 leg joints (and ``keep``) into
    fixed joints (the upper body held rigid in its zero pose: arms hanging at the sides). ``pose`` (joint -> angle) bakes an
    angle into a joint that becomes fixed, as a rotation of its frame about its axis (the fixed hands' fists)."""
    asset_dir = os.path.join(_ASSET_DIR, "..", asset)
    src = open(os.path.join(asset_dir, urdf)).read()
    src = absolutize_meshes(src, asset_dir)
    for joint, angle in (pose or {}).items():
        src = bake_angle(src, joint, angle)
    if legs_only:
        free = "|".join(["Hip_", "Knee_", "Ankle_"] + [f'{k}"' for k in keep])
        src = re.sub(rf'(<joint name="(?!{free})[^"]*" type=)"(revolute|prismatic|continuous)"', r'\1"fixed"', src)
    src = reroot(src)
    out_dir = os.path.join(_OUT_DIR, "..", asset)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name or asset}_isaac.urdf")
    if not os.path.exists(path) or open(path).read() != src:
        with open(path, "w") as f:
            f.write(src)
    return path


def _spawn_coloured(prim_path, cfg, *args, **kwargs):
    """spawn_from_urdf, then the URDF's CAD colours: the importer gives every STL mesh its own white material."""
    from pxr import Gf, Sdf

    prim = spawn_from_urdf(prim_path, cfg, *args, **kwargs)
    name = os.path.splitext(os.path.basename(cfg.asset_path))[0]
    layer = Sdf.Layer.FindOrOpen(os.path.join(cfg.usd_dir, "configuration", f"{name}_base.usd"))
    colours = re.findall(r'meshes/([^"/]+)\.stl".*?<color rgba="([^"]+)"', open(cfg.asset_path).read())
    for mesh, rgba in colours:
        attr = layer.GetAttributeAtPath(f"/meshes/{mesh}/node_STL_BINARY_/Looks/DefaultMaterial/DefaultMaterial.inputs:diffuse_color_constant")
        if attr is not None:
            attr.default = Gf.Vec3f(*map(float, rgba.split()[:3]))
    return prim


def _per_joint(values: dict[str, float], *joints: str) -> dict[str, float]:
    return {f"{j}_.*": values[j] for j in joints}


_LEGS, _FEET = ("Hip_F", "Hip_A", "Hip_R", "Knee"), ("Ankle_P", "Ankle_R")

LEG_ONLY_HUMANOID_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        func=_spawn_coloured,
        asset_path=_isaac_urdf(),
        usd_dir=os.path.join(_OUT_DIR, "usd"),
        force_usd_conversion=False,
        make_instanceable=True,
        fix_base=False,
        merge_fixed_joints=True,
        root_link_name="base",
        self_collision=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)
        ),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.84),
        # slight crouch, soles level: Hip_F > 0 swings the thigh forward, Knee < 0 bends the knee, Ankle_P = Hip_F + Knee
        joint_pos={"Hip_F_.*": 0.25, "Knee_.*": -0.5, "Ankle_P_.*": -0.25, "Hip_A_.*": 0.0, "Hip_R_.*": 0.0, "Ankle_R_.*": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    # effort limits are the motors' (URDF): AKH70-48 hip pitch and knee, AK80-64 KV80 hip roll and yaw, AK60-39 V3.0 KV80
    # ankles (one motor's 72 Nm: the pushrods allow more). Speed limit, armature and friction: leg_motors.py
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["Hip_F_.*", "Hip_A_.*", "Hip_R_.*", "Knee_.*"],
            effort_limit_sim={"Hip_F_.*": 222.0, "Hip_A_.*": 120.0, "Hip_R_.*": 120.0, "Knee_.*": 222.0},
            velocity_limit_sim=_per_joint(SPEED, *_LEGS),
            stiffness={"Hip_F_.*": 200.0, "Hip_A_.*": 150.0, "Hip_R_.*": 150.0, "Knee_.*": 200.0},
            damping=5.0,
            armature=_per_joint(ARMATURE, *_LEGS),
            friction=_per_joint(FRICTION, *_LEGS),
            dynamic_friction=_per_joint(FRICTION, *_LEGS),
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=["Ankle_P_.*", "Ankle_R_.*"],
            effort_limit_sim=72.0,
            velocity_limit_sim=_per_joint(SPEED, *_FEET),
            stiffness=40.0,
            damping=2.0,
            armature=_per_joint(ARMATURE, *_FEET),
            friction=_per_joint(FRICTION, *_FEET),
            dynamic_friction=_per_joint(FRICTION, *_FEET),
        ),
    },
)
