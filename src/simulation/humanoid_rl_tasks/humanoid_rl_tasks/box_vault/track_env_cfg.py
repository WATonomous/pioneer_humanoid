"""Box climbing by tracking a retargeted human climb (tools/box_vault/prep_clip.py), on the get-up tracker.

The get-up tracking task (humanoid_rl_tasks.getup: rewards, noise, motor torque-speed limits, randomisation) with a
box in the scene. There is one reference clip per box height; each episode picks one and the box takes its height. The
clips' coordinates are the env's; episodes start anywhere along the clip. Actor and critic see the box (the actor's
view noisy, as from perception), and the actor gets the clip phase.
"""
import json
import os

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from humanoid_rl_tasks.getup import mdp
from humanoid_rl_tasks.getup.getup_env_cfg import CommandsCfg, GetupTrackEnvCfg, ObservationsCfg, SceneCfg
from pioneer_humanoid.getup_urdf import CONTACT_GROUPS

from . import track_mdp

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
MOTION_DIR = os.environ.get("BOX_MOTION_DIR", os.path.join(_REPO, "outputs", "box_vault", "motions", "ref_D_heights"))
with open(os.path.join(MOTION_DIR, "box.json")) as f:
    BOX = json.load(f)
BLOCK = 1.2            # the box's real size in z: the part below the floor doesn't matter


@configclass
class TrackSceneCfg(SceneCfg):
    box = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(*BOX["size"], BLOCK), collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.55, 0.2))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*BOX["center"], BOX["heights"][0] - BLOCK / 2)))


@configclass
class TrackCommandsCfg(CommandsCfg):
    motion = track_mdp.BoxMotionCommandCfg(
        heights=BOX["heights"], center=tuple(BOX["center"]), size=tuple(BOX["size"]), block_height=BLOCK,
        motion_dir=MOTION_DIR, contact_groups=CONTACT_GROUPS, segment_s=1000.0, initial_phase=0.9, max_initial_phase=0.9,
        phase_step=0.0, random_start=True, fixed_anchor=True, reset_joint_noise=0.05, reset_height_noise=0.02)


@configclass
class TrackObservationsCfg(ObservationsCfg):
    def __post_init__(self):
        self.policy.phase = ObsTerm(func=mdp.phase)
        self.policy.box = ObsTerm(func=track_mdp.box_observation, noise=Unoise(n_min=-0.02, n_max=0.02))
        self.critic.box = ObsTerm(func=track_mdp.box_observation, params={"noisy": False})


@configclass
class BoxTrackEnvCfg(GetupTrackEnvCfg):
    scene: TrackSceneCfg = TrackSceneCfg(num_envs=4096, env_spacing=8.0)
    commands: TrackCommandsCfg = TrackCommandsCfg()
    observations: TrackObservationsCfg = TrackObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0
        self.terminations.tracking_lost.params = {"max_pos": 0.75, "max_rot": 1.2}
        # the motors' real peak torque and no-load speed; no safety margin and no pushes until it can climb at all
        self.events.motors.params["torque_margin"] = 1.0
        self.events.motors.params["speed_margin"] = 1.0
        self.events.push = None


@configclass
class BoxTrackEnvCfg_PLAY(BoxTrackEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False
        self.commands.motion.initial_phase = 0.0
        self.commands.motion.random_start = False
        # one box height for the video: BOX_PLAY_CLIP picks it (0 = lowest, -1 = highest)
        clip = int(os.environ.get("BOX_PLAY_CLIP", "-1")) % len(BOX["heights"])
        self.commands.motion.play_clip = clip
        self.viewer.origin_type = "env"
        self.viewer.eye = (2.0, -4.0, 1.8)
        self.viewer.lookat = (2.5, 0.4, 0.8)
