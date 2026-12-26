"""Box vault env: flat ground, the whole-body Pioneer with its real motor limits, and a box in front of it.

Box height: set per env by the curriculum (mdp/curriculum.py); BOX_HEIGHT_RANGE only applies without it.
Rewards: mdp/rewards.py. Noise: sensor noise on the observations, randomized friction, mass, gains and armature.
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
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

from pioneer_humanoid.getup import getup_cfg

from ..locomotion.config.pioneer import gait
from ..locomotion.config.pioneer.flat_env_cfg import LEG_ORDER
from . import mdp
from .self_collision import with_self_collision

# Training is staged, one difficulty at a time:
#   1. get over very low boxes, starting from the walking policy
#   2. raise the box (STAGE_MAX_HEIGHT)
#   3. tidy the arms (ARM_PENALTIES)
#   4. sensor noise (SENSOR_NOISE) and randomized physics (RANDOMIZE_PHYSICS)
STAGE_MIN_HEIGHT, STAGE_WARMUP_HEIGHT, STAGE_MAX_HEIGHT = 0.05, 0.2, 0.2
ARM_PENALTIES = False
ARM_LIMIT = 0.52      # rad (30 degrees)
SENSOR_NOISE = True
RANDOMIZE_PHYSICS = False

# mid-waist: the base (hip) stands at about 0.84 m
BOX_HEIGHT_RANGE = (0.8, 0.8)

# every actuated joint that is not a leg joint (the walking policy drives only LEG_ORDER)
UPPER_JOINTS = ["waist_yaw", "neck_.*", ".*_shoulder_.*", ".*_upper_arm_yaw", ".*_elbow", ".*_forearm_roll", ".*_wrist_.*"]
ARM_JOINTS = UPPER_JOINTS[2:]      # without the waist and neck
# what counts as "calm" (mdp.calm_progress): torso spin, base lean, arm joint speeds, change in commands
CALM_SCALES = [8.0, 0.09, 320.0, 90.0]


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                                                        friction_combine_mode="multiply", restitution_combine_mode="multiply"))
    # getup_cfg: every joint but the fingers, the motors' torque-speed lines, 0-20 ms actuation delay
    robot: ArticulationCfg = with_self_collision(getup_cfg(delay_steps=(0, 4))).replace(prim_path="{ENV_REGEX_NS}/Robot")
    box: RigidObjectCfg = mdp.box_cfg()
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))


def _joints(names, keep_order=False):
    return {"asset_cfg": SceneEntityCfg("robot", joint_names=names, preserve_order=keep_order)}


@configclass
class ActionsCfg:
    # legs first and in the walking policy's order
    legs = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_ORDER, preserve_order=True, scale=0.25,
                                      use_default_offset=True)
    # the arms can't be commanded more than ARM_LIMIT from rest, so they can't swing
    upper = mdp.LimitedJointPositionActionCfg(asset_name="robot", joint_names=UPPER_JOINTS, scale=0.25, use_default_offset=True,
                                              limit=ARM_LIMIT, limit_joints=ARM_JOINTS)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        # The first 50 numbers are the walking policy's inputs, in its order: tools/box_vault/warm_start.py relies on it
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))     # sim only: the real robot can't measure this
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=mdp.walk_command)
        leg_pos = ObsTerm(func=mdp.joint_pos_rel, params=_joints(LEG_ORDER, True), noise=Unoise(n_min=-0.01, n_max=0.01))
        leg_vel = ObsTerm(func=mdp.joint_vel_rel, params=_joints(LEG_ORDER, True), noise=Unoise(n_min=-1.5, n_max=1.5))
        leg_actions = ObsTerm(func=mdp.last_action, params={"action_name": "legs"})
        gait_clock = ObsTerm(func=gait.gait_clock)
        # new for the vault
        base_height = ObsTerm(func=mdp.base_pos_z, noise=Unoise(n_min=-0.02, n_max=0.02))        # sim only, like base_lin_vel
        box = ObsTerm(func=mdp.box_state, noise=Unoise(n_min=-0.03, n_max=0.03))
        upper_pos = ObsTerm(func=mdp.joint_pos_rel, params=_joints(UPPER_JOINTS), noise=Unoise(n_min=-0.01, n_max=0.01))
        upper_vel = ObsTerm(func=mdp.joint_vel_rel, params=_joints(UPPER_JOINTS), noise=Unoise(n_min=-1.5, n_max=1.5))
        upper_actions = ObsTerm(func=mdp.last_action, params={"action_name": "upper"})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


_FEET = ["l_foot", "r_foot"]
_HEAD = {"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["head", "neck_link"]),
         "asset_cfg": SceneEntityCfg("robot", body_names=["head"])}


@configclass
class RewardsCfg:
    # task (Isaac Lab multiplies each weight by the 0.02 s step)
    # progress towards the goal, worth up to about 3x more crossed calmly than flailing
    goal_progress = RewTerm(func=mdp.calm_progress, weight=15.0, params={
        "scales": CALM_SCALES, "max_speed": 0.4, "torso_cfg": SceneEntityCfg("robot", body_names=["torso"]),
        "arm_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS)})
    climb_height = RewTerm(func=mdp.ClimbHeight, weight=5.0)      # at most 5 per episode in total
    # these two pay for at most 2 s per episode: crossing sooner earns nothing extra
    recover_past_box = RewTerm(func=mdp.RecoverPastBox, weight=6.0)
    stand_past_box = RewTerm(func=mdp.StandPastBox, weight=40.0)
    termination = RewTerm(func=mdp.is_terminated, weight=-500.0)    # more than the penalties left in an episode
    # landing or leaning on the trunk (head and neck end the episode: TerminationsCfg)
    trunk_contact = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base", "torso"]), "threshold": 1.0})
    # waist, neck and arms back to rest, mostly once over; and no jerky joint motion
    upper_posture = RewTerm(func=mdp.upper_posture, weight=-0.3 if ARM_PENALTIES else -0.05,
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=UPPER_JOINTS)})
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    head_touch = RewTerm(func=mdp.head_touch, weight=-1.0, params=_HEAD)
    # feet: flat on whatever they stand on, not sliding, and put down gently
    feet_flat = RewTerm(func=gait.stance_foot_tilt, weight=-10.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET, preserve_order=True),
        "asset_cfg": SceneEntityCfg("robot", body_names=_FEET, preserve_order=True)})
    feet_slip = RewTerm(func=gait.stance_foot_velocity, weight=-2.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET, preserve_order=True),
        "asset_cfg": SceneEntityCfg("robot", body_names=_FEET, preserve_order=True)})
    hard_landing = RewTerm(func=mdp.hard_landing, weight=-3.0, params={
        "sensor_cfg": SceneEntityCfg("contact_forces", body_names=_FEET, preserve_order=True)})
    # regularization
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02 if ARM_PENALTIES else -0.01)
    joint_torque = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    torque_limits = RewTerm(func=mdp.applied_torque_limits, weight=-1.0e-3)
    joint_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-5.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    head_hit = DoneTerm(func=mdp.head_hit, params=_HEAD)      # on the floor or the box, not its own arm
    low_limbs = DoneTerm(func=mdp.low_limbs, params={
        "asset_cfg": SceneEntityCfg("robot", body_names=[".*_shank_foot", ".*_hand_H"])})
    # loose: a vault tilts the body a lot
    fallen_over = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 2.0})
    base_too_low = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.4})
    off_course = DoneTerm(func=mdp.off_course)


@configclass
class EventsCfg:
    # each env draws its own robot and ground once, at the start
    friction = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.6, 1.2),
                "dynamic_friction_range": (0.5, 1.0), "restitution_range": (0.0, 0.0), "num_buckets": 64,
                "make_consistent": True})
    mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "mass_distribution_params": (0.9, 1.1),
                "operation": "scale"})
    gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stiffness_distribution_params": (0.85, 1.15),
                "damping_distribution_params": (0.85, 1.15), "operation": "scale"})
    armature = EventTerm(
        func=mdp.randomize_joint_parameters, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "armature_distribution_params": (0.9, 1.1),
                "operation": "scale"})
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={"pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)}, "velocity_range": {}})
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_offset, mode="reset",
        params={"position_range": (-0.05, 0.05), "velocity_range": (0.0, 0.0)})
    box_height = EventTerm(func=mdp.set_box_height, mode="reset", params={"height_range": BOX_HEIGHT_RANGE})


@configclass
class CurriculumCfg:
    box_height = CurrTerm(func=mdp.box_height_levels, params={
        "min_height": STAGE_MIN_HEIGHT, "warmup_max_height": STAGE_WARMUP_HEIGHT, "max_height": STAGE_MAX_HEIGHT,
        "step": 0.025,
        "warmup_steps": 1000 * 24})      # 1000 iterations of num_steps_per_env


@configclass
class BoxVaultEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=4.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.observations.policy.enable_corruption = SENSOR_NOISE
        if not RANDOMIZE_PHYSICS:
            self.events.friction = self.events.mass = self.events.gains = self.events.armature = None
        self.decimation = 4
        self.sim.dt = 0.005
        self.episode_length_s = 8.0
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 20 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.robot.init_state.pos = (0.0, 0.0, 0.85)     # standing, not getup_cfg's drop height


@configclass
class BoxVaultEnvCfg_PLAY(BoxVaultEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.curriculum = None      # a fixed height for videos
        self.observations.policy.enable_corruption = False
        # play.py takes no config overrides, so the box height comes from the environment
        height = float(os.environ.get("BOX_HEIGHT", "0.2"))
        self.events.box_height.params["height_range"] = (height, height)
        # camera: from the side of one env, robot and box both in frame
        self.viewer.origin_type = "env"
        self.viewer.env_index = 0
        self.viewer.eye = (1.0, -3.5, 1.6)
        self.viewer.lookat = (1.0, 0.0, 0.7)
        self.viewer.resolution = (1280, 720)
