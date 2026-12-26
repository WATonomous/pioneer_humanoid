"""Whole-body reaching: the gripper humanoid stands in place, both hands go to random points, the legs keep the balance."""
import isaaclab.sim as sim_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as vel_mdp
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from pioneer_humanoid.whole_body import (
    LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, WAIST_JOINT, WHOLE_BODY_FOOT_BODIES, WHOLE_BODY_GRIPPER_CFG, WHOLE_BODY_LEG_JOINTS,
)

from ..locomotion import mdp as loco_mdp
from ..locomotion.config.pioneer import gait  # importing it also zeroes the NaN rewards of a rare PhysX glitch
from . import mdp
from .hand_targets import HandTargetsCfg

ARMS = [*LEFT_ARM_JOINTS, *RIGHT_ARM_JOINTS]
FEET_CONTACT = SceneEntityCfg("contact_forces", body_names=WHOLE_BODY_FOOT_BODIES, preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=WHOLE_BODY_FOOT_BODIES, preserve_order=True)


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply", restitution_combine_mode="multiply", static_friction=1.0, dynamic_friction=1.0
        ),
    )
    robot: ArticulationCfg = WHOLE_BODY_GRIPPER_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=1000.0))


@configclass
class CommandsCfg:
    hands = HandTargetsCfg()


@configclass
class ActionsCfg:
    joint_pos = vel_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale={"Hip_.*": 0.25, "Knee_.*": 0.25, "Ankle_.*": 0.25, WAIST_JOINT: 0.25, **dict.fromkeys(ARMS, 0.5)},
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=vel_mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=vel_mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=vel_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        hand_targets = ObsTerm(func=vel_mdp.generated_commands, params={"command_name": "hands"}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_pos = ObsTerm(func=vel_mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=vel_mdp.joint_vel_rel, noise=Unoise(n_min=-0.3, n_max=0.3))
        actions = ObsTerm(func=vel_mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            for term in (self.base_lin_vel, self.base_ang_vel, self.projected_gravity, self.hand_targets, self.joint_pos, self.joint_vel):
                term.clip = (-100.0, 100.0)

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    friction = EventTerm(
        func=vel_mdp.randomize_rigid_body_material,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.6, 1.2), "dynamic_friction_range": (0.5, 1.0),
                "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True},
    )
    torso_mass = EventTerm(
        func=vel_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso"), "mass_distribution_params": (-1.0, 3.0), "operation": "add"},
    )
    reset_base = EventTerm(
        func=vel_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"yaw": (-3.14, 3.14)}, "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)}},
    )
    reset_joints = EventTerm(
        func=vel_mdp.reset_joints_by_offset, mode="reset", params={"position_range": (-0.05, 0.05), "velocity_range": (-0.1, 0.1)}
    )
    # a 300-iteration policy trained without these reached about as well, but 0.5 m/s shoves toppled half the robots
    push = EventTerm(
        func=vel_mdp.push_by_setting_velocity, mode="interval", interval_range_s=(4.0, 6.0), params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}}
    )


@configclass
class RewardsCfg:
    # the task: at most 2.5 per second
    hands_coarse = RewTerm(func=mdp.hand_error_tanh, weight=1.0, params={"command_name": "hands", "scale": 0.25})
    hands_fine = RewTerm(func=mdp.hand_error_exp, weight=1.5, params={"command_name": "hands", "std": 0.05})
    # stay up, on both feet, where it started
    fall = RewTerm(func=vel_mdp.is_terminated, weight=-200.0)
    feet_in_air = RewTerm(func=mdp.feet_in_air, weight=-0.5, params={"sensor_cfg": FEET_CONTACT})
    feet_slide = RewTerm(func=loco_mdp.feet_slide, weight=-0.5, params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET})
    feet_flat = RewTerm(func=gait.stance_foot_tilt, weight=-1.0, params={"sensor_cfg": FEET_CONTACT, "asset_cfg": FEET})
    upright = RewTerm(func=vel_mdp.flat_orientation_l2, weight=-1.0)
    # natural and smooth
    hip_deviation = RewTerm(
        func=vel_mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Hip_A_.*", "Hip_R_.*"])}
    )
    waist_deviation = RewTerm(func=vel_mdp.joint_deviation_l1, weight=-0.1, params={"asset_cfg": SceneEntityCfg("robot", joint_names=[WAIST_JOINT])})
    joint_limits = RewTerm(func=vel_mdp.joint_pos_limits, weight=-5.0)
    base_lin_vel_z = RewTerm(func=vel_mdp.lin_vel_z_l2, weight=-0.2)
    base_ang_vel_xy = RewTerm(func=vel_mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=vel_mdp.joint_vel_l2, weight=-1.0e-3)
    joint_acc = RewTerm(func=vel_mdp.joint_acc_l2, weight=-1.0e-7)
    leg_torque = RewTerm(func=vel_mdp.joint_torques_l2, weight=-2.0e-6, params={"asset_cfg": SceneEntityCfg("robot", joint_names=WHOLE_BODY_LEG_JOINTS)})
    action_rate = RewTerm(func=vel_mdp.action_rate_l2, weight=-0.01)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=vel_mdp.time_out, time_out=True)
    low_base = DoneTerm(func=vel_mdp.root_height_below_minimum, params={"minimum_height": 0.5})
    tilt = DoneTerm(func=loco_mdp.base_tilt_over_limit, params={"limit": 0.7})  # sin of the tilt: about 45 degrees
    physics_blowup = DoneTerm(func=gait.physics_blowup)


@configclass
class PioneerReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class PioneerReachEnvCfg_PLAY(PioneerReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push = None  # eval_policy.py --push shoves on its own schedule
