"""Isaac Lab configs of the Pioneer whole-body humanoid (assets/pioneer_whole_body_humanoid), for learning to walk."""
import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .leg_only import _OUT_DIR, LEG_ONLY_HUMANOID_CFG, _isaac_urdf
from .urdf_utils import FIST

# Leg links and joints as named in the whole-body URDF (the upper body merges into the root when ``legs_only``).
WHOLE_BODY_FOOT_BODIES = ["l_foot", "r_foot"]
WHOLE_BODY_CALF_BODIES = ["l_shank_foot", "r_shank_foot"]
WHOLE_BODY_LEG_JOINTS = [
    "Hip_F_.*",
    "Hip_A_.*",
    "Hip_R_.*",
    "Knee_.*",
    "Ankle_P_.*",
    "Ankle_R_.*",
]
WHOLE_BODY_ANKLE_JOINTS = ["Ankle_P_.*", "Ankle_R_.*"]

# The motor model the whole-body policies were trained with. Not yet the measured one the leg-only robot has (leg_motors.py):
# switch to LEG_ONLY_HUMANOID_CFG.actuators when they are retrained.
_LEG_ACTUATORS = {
    "legs": LEG_ONLY_HUMANOID_CFG.actuators["legs"].replace(
        velocity_limit_sim={"Hip_F_.*": 3.6652, "Hip_A_.*": 7.854, "Hip_R_.*": 7.854, "Knee_.*": 3.6652},
        armature=0.01, friction=None, dynamic_friction=None,
    ),
    "feet": LEG_ONLY_HUMANOID_CFG.actuators["feet"].replace(
        velocity_limit_sim=10.262, armature=0.01, friction=None, dynamic_friction=None,
    ),
}

# The whole-body humanoid (arms and hands, 44.7 kg) walking on the same 12 leg joints, everything above the hips held rigid.
WHOLE_BODY_WALKER_CFG = LEG_ONLY_HUMANOID_CFG.replace(
    spawn=LEG_ONLY_HUMANOID_CFG.spawn.replace(
        asset_path=_isaac_urdf("pioneer_whole_body_humanoid", "pioneer_whole_body_humanoid.urdf", legs_only=True),
        usd_dir=os.path.join(_OUT_DIR, "..", "pioneer_whole_body_humanoid", "usd"),
    ),
    actuators=_LEG_ACTUATORS,
)

# The same with shoulder pitch and elbows free, for a scripted arm swing (humanoid_rl_tasks ... config/pioneer/arm_swing.py).
#
# Arm pose: the URDF's zero pose is arms at the sides; a negative shoulder/elbow angle swings the arm
# forward. Keep the arm default at 0.0 so a zero action means "arms down".
ARM_SWING_JOINTS = ("l_shoulder_pitch", "r_shoulder_pitch", "l_elbow", "r_elbow")
_ARM_SWING_INIT = WHOLE_BODY_WALKER_CFG.init_state
WHOLE_BODY_ARM_SWING_CFG = WHOLE_BODY_WALKER_CFG.replace(
    spawn=WHOLE_BODY_WALKER_CFG.spawn.replace(
        asset_path=_isaac_urdf("pioneer_whole_body_humanoid", "pioneer_whole_body_humanoid.urdf", legs_only=True, keep=ARM_SWING_JOINTS,
                               name="pioneer_whole_body_humanoid_arm_swing", pose=FIST),
        usd_dir=os.path.join(_OUT_DIR, "..", "pioneer_whole_body_humanoid", "usd_arm_swing"),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=_ARM_SWING_INIT.pos,
        joint_pos={**_ARM_SWING_INIT.joint_pos, **dict.fromkeys(ARM_SWING_JOINTS, 0.0)},
        joint_vel=dict(_ARM_SWING_INIT.joint_vel),
    ),
    actuators={
        **WHOLE_BODY_WALKER_CFG.actuators,
        "arms": ImplicitActuatorCfg(
            joint_names_expr=list(ARM_SWING_JOINTS),
            effort_limit_sim={".*_shoulder_pitch": 53.0, ".*_elbow": 22.0},
            # PD gains (40 / 2, as in the MuJoCo sim2sim check) strong enough to track a swing against gravity
            stiffness=40.0,
            damping=2.0,
            armature=0.01,
        ),
    },
)

# The gripper model with 25 free joints, for whole-body tasks: 12 leg, waist yaw and 6 per arm. Neck and jaws are fixed.
WAIST_JOINT = "waist_yaw"
RIGHT_ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
LEFT_ARM_JOINTS = ("joint1L",) + tuple(f"joint{i}l" for i in range(2, 7))
LEFT_RIGHT_HAND_BODIES = ["l_arm_link6", "r_arm_link6"]  # the wrists, with the fixed jaws merged in

# Mirrored arms take opposite signs on every joint. Right: joint1 < 0 swings the arm forward, joint2 < 0 out to the side,
# joint4 > 0 bends the forearm forward.
_READY_ARM = {1: -0.3, 2: -0.15, 3: 0.0, 4: 1.0, 5: 0.0, 6: 0.0}


def _arms(values: dict[int, float]) -> dict[str, float]:
    """Per-joint values that do not depend on the side (gains, limits), for both arms."""
    return {names[i - 1]: v for names in (RIGHT_ARM_JOINTS, LEFT_ARM_JOINTS) for i, v in values.items()}


WHOLE_BODY_GRIPPER_CFG = LEG_ONLY_HUMANOID_CFG.replace(
    spawn=LEG_ONLY_HUMANOID_CFG.spawn.replace(
        asset_path=_isaac_urdf("pioneer_whole_body_humanoid", "pioneer_whole_body_humanoid_gripper.urdf", legs_only=True,
                               keep=(WAIST_JOINT, *RIGHT_ARM_JOINTS, *LEFT_ARM_JOINTS), name="pioneer_whole_body_humanoid_gripper"),
        usd_dir=os.path.join(_OUT_DIR, "..", "pioneer_whole_body_humanoid", "usd_gripper"),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=LEG_ONLY_HUMANOID_CFG.init_state.pos,
        joint_pos={
            **LEG_ONLY_HUMANOID_CFG.init_state.joint_pos,
            WAIST_JOINT: 0.0,
            **{RIGHT_ARM_JOINTS[i - 1]: v for i, v in _READY_ARM.items()},
            **{LEFT_ARM_JOINTS[i - 1]: -v for i, v in _READY_ARM.items()},
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        **LEG_ONLY_HUMANOID_CFG.actuators,  # the measured leg motors (leg_motors.py)
        # Effort and speed limits are the URDF's. Gains are chosen for training, soft enough to push back on the balance:
        # an outstretched arm needs about 9 Nm at the shoulder, the gripper 0.4 Nm at the wrist (motor limit 0.73).
        "waist": ImplicitActuatorCfg(
            joint_names_expr=[WAIST_JOINT], effort_limit_sim=60.0, velocity_limit_sim=6.0, stiffness=150.0, damping=10.0, armature=0.01,
        ),
        "arms": ImplicitActuatorCfg(
            joint_names_expr=[*RIGHT_ARM_JOINTS, *LEFT_ARM_JOINTS],
            effort_limit_sim=_arms({1: 53.0, 2: 53.0, 3: 22.0, 4: 22.0, 5: 22.0, 6: 0.73}),
            velocity_limit_sim=6.0,
            stiffness=_arms({1: 150.0, 2: 150.0, 3: 60.0, 4: 60.0, 5: 40.0, 6: 10.0}),
            damping=_arms({1: 8.0, 2: 8.0, 3: 3.0, 4: 3.0, 5: 2.0, 6: 0.4}),
            armature=0.01,
        ),
    },
)
