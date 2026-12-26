"""Box climbing from random start positions onto boxes of varying front-to-back depth (warm-started from the loosened
climb in free_env_cfg).

Same observations and actions, so that checkpoint loads as is. The box's near face stays put and its far face moves.
The reference clips were made for a 1.25 m deep box; the depths stay in the range where their footholds on top still
rest on the box and their landing is still clear of it.
"""
import os

import isaaclab.sim as sim_utils
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from .free_env_cfg import BoxFreeEnvCfg, BoxFreeEnvCfg_PLAY, FreeRewardsCfg
from .track_env_cfg import BLOCK, BOX

DEPTHS = [0.75, 0.9, 1.05, 1.25, 1.4]
TRACKING_SCALE = 1.0            # back to full: at a quarter, moving earned less than its own penalties on a hard
                                # start, and the policy stood still until the reference left it
START_X, START_Y, START_YAW = (-0.5, 0.4), (-0.35, 0.35), (-0.35, 0.35)


def _boxes(cfg, depths):
    """one spawned box per depth, dealt out over the envs in turn"""
    base = cfg.scene.box.spawn
    cfg.scene.box.spawn = sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=[base.replace(size=(d, BOX["size"][1], BLOCK)) for d in depths], random_choice=False)
    cfg.scene.replicate_physics = False      # the envs are no longer copies of each other
    cfg.commands.motion.depths = list(depths)


@configclass
class RandomRewardsCfg(FreeRewardsCfg):
    # losing the reference must cost something, or stopping early can be the cheaper choice (-4 per failure: the
    # weight is per second, the term fires for one 0.02 s step)
    failed = RewTerm(func=base_mdp.is_terminated, weight=-200.0)


@configclass
class BoxRandomEnvCfg(BoxFreeEnvCfg):
    rewards: RandomRewardsCfg = RandomRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        _boxes(self, DEPTHS)
        m = self.commands.motion
        m.start_x, m.start_y, m.start_yaw = START_X, START_Y, START_YAW
        m.start_fraction = 0.5      # the offsets only act on whole runs, so more of those
        self.curriculum.loosen.params["stages"] = [(0, TRACKING_SCALE)]


@configclass
class BoxRandomEnvCfg_PLAY(BoxFreeEnvCfg_PLAY):
    """BOX_PLAY_DEPTH (m) picks the depth; BOX_PLAY_START "dx,dy,yaw" the start offset (default: a random one)"""

    def __post_init__(self):
        super().__post_init__()
        _boxes(self, [float(os.environ.get("BOX_PLAY_DEPTH") or BOX["size"][0])])
        m = self.commands.motion
        start = os.environ.get("BOX_PLAY_START")
        if start:
            m.start_x, m.start_y, m.start_yaw = ((float(v), float(v)) for v in start.split(","))
        else:
            m.start_x, m.start_y, m.start_yaw = START_X, START_Y, START_YAW
