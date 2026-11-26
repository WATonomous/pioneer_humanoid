"""Get-up tracking, ACP stage 1 (He et al. 2026, "Humanoid Mobility via Attention-based Contacts"): the whole-body
Pioneer tracks retargeted LAFAN1 get-up clips, conditioned on contacts (not reference joints).

Actor: 5-step proprioceptive history (base angular velocity, projected gravity, joint positions and velocities, last
action), the contact targets of the 10 contact groups (relative to the base, yaw frame; zero when none) with their flags,
and the goal (the reference root 1 s ahead). Critic (asymmetric): the clean state plus the reference (joints, root
velocity and pose, group points, contact flags). Rewards: the paper's Table 3, stage 1. Flat ground, no height scan yet.
"""
import os

import isaaclab.sim as sim_utils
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

from pioneer_humanoid.getup import getup_cfg
from pioneer_humanoid.getup_urdf import CONTACT_GROUPS

from . import mdp

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
MOTION_DIR = os.environ.get("GETUP_MOTION_DIR",
                            os.path.join(_REPO, "outputs", "fall_recovery", "motions", "lafan1_getup_ref"))


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0,
                                                        friction_combine_mode="multiply", restitution_combine_mode="multiply"))
    robot: ArticulationCfg = getup_cfg(effort_scale=2.0, unlock_hip=True, gains="train").replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=False)
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2500.0))


@configclass
class CommandsCfg:
    motion = mdp.MotionCommandCfg(motion_dir=MOTION_DIR, contact_groups=CONTACT_GROUPS)


@configclass
class ActionsCfg:
    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05), history_length=5)
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.0125, n_max=0.0125), history_length=5)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), history_length=5)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5), history_length=5)
        actions = ObsTerm(func=mdp.last_action, history_length=5)
        contact_targets = ObsTerm(func=mdp.contact_targets, noise=Unoise(n_min=-0.1, n_max=0.1))
        contact_flags = ObsTerm(func=mdp.contact_target_flags)
        goal = ObsTerm(func=mdp.goal, noise=Unoise(n_min=-0.2, n_max=0.2))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel)
        actions = ObsTerm(func=mdp.last_action)
        contact_targets = ObsTerm(func=mdp.contact_targets)
        contact_flags = ObsTerm(func=mdp.contact_target_flags)
        goal = ObsTerm(func=mdp.goal)
        ref_dof_pos = ObsTerm(func=mdp.ref_dof_pos)
        ref_dof_vel = ObsTerm(func=mdp.ref_dof_vel)
        ref_root_vel = ObsTerm(func=mdp.ref_root_vel_b)
        ref_root_pose = ObsTerm(func=mdp.ref_root_pose_error)
        ref_body_pos = ObsTerm(func=mdp.ref_body_pos)
        ref_contact = ObsTerm(func=mdp.ref_contact)
        phase = ObsTerm(func=mdp.phase)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    # task (Table 3, stage 1)
    track_base_pos = RewTerm(func=mdp.track_base_pos, weight=3.0)
    track_base_vel = RewTerm(func=mdp.track_base_vel, weight=1.0)
    track_joint_pos = RewTerm(func=mdp.track_joint_pos, weight=2.5)
    track_joint_vel = RewTerm(func=mdp.track_joint_vel, weight=0.5)
    track_contact_label = RewTerm(func=mdp.track_contact_label, weight=5.0)
    track_contact_pos_base = RewTerm(func=mdp.track_contact_pos_base, weight=2.0)
    track_contact_pos_global = RewTerm(func=mdp.track_contact_pos_global, weight=1.0)
    # regularization
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    action_rate_2nd = RewTerm(func=mdp.action_rate_2nd, weight=-0.05)
    joint_torque = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)
    torque_limits = RewTerm(func=mdp.applied_torque_limits, weight=-1.0e-3)
    dof_pos_limits = RewTerm(func=mdp.dof_pos_limits_capped, weight=-10.0)


@configclass
class TerminationsCfg:
    segment_end = DoneTerm(func=mdp.segment_end, time_out=True)
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tracking_lost = DoneTerm(func=mdp.tracking_lost)


@configclass
class EventsCfg:
    friction = EventTerm(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=".*"), "static_friction_range": (0.3, 1.2),
                "dynamic_friction_range": (0.3, 1.2), "restitution_range": (0.0, 0.5), "num_buckets": 64})


@configclass
class GetupTrackEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(num_envs=2048, env_spacing=3.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = 4
        self.sim.dt = 0.005
        self.episode_length_s = 10.5                # a segment (10 s) and a little
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class GetupTrackEnvCfg_PLAY(GetupTrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class GetupDegradeEnvCfg(GetupTrackEnvCfg):
    """Stage 1, then the information curriculum (MotionCommandCfg.levels): the contact-target horizon and the goal
    shrink, then current contacts drop out, until the policy tracks from proprioception alone. Same observation layout
    as GetupTrackEnvCfg, so it resumes from a stage-1 checkpoint."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.degrade = True


FALL_POOL = os.environ.get("GETUP_FALL_POOL", os.path.join(_REPO, "outputs", "fall_recovery", "fall_pool.npz"))


@configclass
class RecoverRewardsCfg(RewardsCfg):
    """Stage-1 tracking terms (masked to the tracking episodes) + the get-up task (fall episodes): the paper's
    goal-reaching terms (Table 3, stage 3) with the goal "stand where you are", and a head-protection term."""
    move2goal = RewTerm(func=mdp.move2goal, weight=40.0)
    standatgoal = RewTerm(func=mdp.standatgoal, weight=20.0)
    upright_flat = RewTerm(func=mdp.upright_flat, weight=-10.0)
    upright_ang_vel_xy = RewTerm(func=mdp.upright_ang_vel_xy, weight=-0.1)
    feet_slip = RewTerm(func=mdp.feet_slip, weight=-10.0)
    head_contact = RewTerm(func=mdp.head_contact, weight=-5.0)


@configclass
class RecoverEventsCfg(EventsCfg):
    """The paper's Table S2 dynamics randomization (the parts Isaac Lab has as events) and pushes."""
    torso_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso"), "mass_distribution_params": (-2.0, 4.0),
                "operation": "add"})
    leg_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names=["[lr]_thigh", "[lr]_shank_foot", "[lr]_foot"]),
                "mass_distribution_params": (0.85, 1.15), "operation": "scale"})
    torso_com = EventTerm(
        func=mdp.randomize_rigid_body_com, mode="startup",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso"),
                "com_range": {"x": (-0.025, 0.025), "y": (-0.05, 0.05), "z": (-0.05, 0.05)}})
    gains = EventTerm(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"), "stiffness_distribution_params": (0.9, 1.1),
                "damping_distribution_params": (0.9, 1.1), "operation": "scale"})
    push = EventTerm(
        func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}})


@configclass
class GetupRecoverEnvCfg(GetupTrackEnvCfg):
    """Stage 3: get up from arbitrary falls (mdp.RecoverCommand): 75% fall episodes (the fall pool and low reference
    frames, easy -> hard classes, the get-up task reward, zero targets and goal: what the robot gets after a real fall),
    25% reference tracking at the last information level (proprioception only). Resumes from a stage-2 checkpoint."""
    rewards: RecoverRewardsCfg = RecoverRewardsCfg()
    events: RecoverEventsCfg = RecoverEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        last = mdp.MotionCommandCfg().levels[-1]
        self.commands.motion = mdp.RecoverCommandCfg(motion_dir=MOTION_DIR, contact_groups=CONTACT_GROUPS,
                                                     fall_pool=FALL_POOL, levels=(last,), degrade=False)
