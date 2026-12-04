"""Isaac Lab config of the Pioneer leg-only humanoid (assets/pioneer_leg_only_humanoid), for learning to walk.

The URDF's root frame sits at the soles with -Y forward. Isaac Lab's velocity tasks expect the root at the pelvis with
+X forward, so the URDF is loaded through a copy with a ``base`` root at hip height, turned 90 degrees about Z.
"""
import os
import re

import isaaclab.sim as sim_utils
from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim.spawners.from_files import spawn_from_urdf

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
    # effort and velocity limits are the motors' (URDF): AKH70-48 hip pitch and knee, AK80-64 KV80 hip roll and yaw,
    # AK60-39 V3.0 KV80 ankles
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=["Hip_F_.*", "Hip_A_.*", "Hip_R_.*", "Knee_.*"],
            effort_limit_sim={"Hip_F_.*": 222.0, "Hip_A_.*": 120.0, "Hip_R_.*": 120.0, "Knee_.*": 222.0},
            velocity_limit_sim={"Hip_F_.*": 3.6652, "Hip_A_.*": 7.854, "Hip_R_.*": 7.854, "Knee_.*": 3.6652},
            stiffness={"Hip_F_.*": 200.0, "Hip_A_.*": 150.0, "Hip_R_.*": 150.0, "Knee_.*": 200.0},
            damping=5.0,
            armature=0.01,
        ),
        "feet": ImplicitActuatorCfg(
            joint_names_expr=["Ankle_P_.*", "Ankle_R_.*"],
            effort_limit_sim=72.0,
            velocity_limit_sim=10.262,
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)


# Models of the real actuators, for the "Motors" tasks (opt-in: LEG_ONLY_HUMANOID_CFG above is unchanged).
# Explicit DC-motor actuators: the torque available falls with speed, the rotors' inertia through the gearbox is there
# (armature), and so is the gearbox's friction. The PD gains are LEG_ONLY_HUMANOID_CFG's (Kd 5 is the drivers' MIT-mode
# maximum), so only the motor model differs. Values: CubeMars datasheets; the AKH70-48's friction measured on the bench
# (docs/sysid/akh70-48_bench.md). Isaac Sim 5: friction and dynamic_friction are torques (N.m), viscous_friction N.m.s/rad.
ANKLE_RATIO = 1.5  # ankle linkage, motor angle per joint angle. Placeholder until the linkage design is final
LEG_MOTORS = {
    # AKH70-48: 222 N.m peak, 35 RPM no-load (3.67 rad/s), 48:1, rotor 1170 g.cm^2 -> 0.270 kg.m^2 at the joint
    "hip_pitch_knee": DCMotorCfg(
        joint_names_expr=["Hip_F_.*", "Knee_.*"],
        stiffness=200.0,
        damping=5.0,
        armature=0.270,
        friction=2.2,  # bench: 1.8-2.5 N.m (stall and constant-speed tests)
        dynamic_friction=2.2,
        viscous_friction=1.0,  # bench: 0.9-1.2 N.m.s/rad
        saturation_effort=222.0,
        effort_limit=222.0,
        velocity_limit=3.67,
    ),
    # AK80-64 at 48 V, hip roll and hip yaw: 120 N.m peak, 75 RPM no-load (7.85 rad/s), 64:1, rotor 564.5 g.cm^2 -> 0.231 kg.m^2
    "hip_roll_yaw": DCMotorCfg(
        joint_names_expr=["Hip_A_.*", "Hip_R_.*"],
        stiffness=150.0,
        damping=5.0,
        armature=0.231,
        friction=2.0,  # estimate, not measured yet
        dynamic_friction=2.0,
        saturation_effort=120.0,
        effort_limit=120.0,
        velocity_limit=7.85,
    ),
    # AK60-39 V3 through the ankle linkage: 72 N.m peak, 98 RPM no-load (10.3 rad/s), 39:1, rotor 305 g.cm^2 (0.0464 kg.m^2
    # through the gearbox). Reflected to the joint at ANKLE_RATIO: torque x r, speed / r, inertia x r^2
    "ankles": DCMotorCfg(
        joint_names_expr=["Ankle_P_.*", "Ankle_R_.*"],
        stiffness=40.0,
        damping=2.0,
        armature=0.0464 * ANKLE_RATIO**2,
        friction=1.4 * ANKLE_RATIO,  # estimate, not measured yet
        dynamic_friction=1.4 * ANKLE_RATIO,
        saturation_effort=72.0 * ANKLE_RATIO,
        effort_limit=72.0 * ANKLE_RATIO,
        velocity_limit=10.3 / ANKLE_RATIO,
    ),
}
LEG_ONLY_HUMANOID_MOTORS_CFG = LEG_ONLY_HUMANOID_CFG.replace(actuators=LEG_MOTORS)
