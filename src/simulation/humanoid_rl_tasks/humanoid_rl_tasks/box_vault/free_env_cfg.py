"""Box climbing, loosened from the human reference (warm-started from the tracker in track_env_cfg).

Same observations and actions, so a tracking checkpoint loads as is. The tracking rewards are turned down in stages; a
goal reward (standing past the box) and penalties for touching with anything but hands, feet and knees, and for hard
hits, take over. Nothing rewards speed: the clip still sets the clock.
"""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.getup_env_cfg import RewardsCfg
from pioneer_humanoid.getup_urdf import CONTACT_GROUPS

from . import free_mdp
from .track_env_cfg import BoxTrackEnvCfg, BoxTrackEnvCfg_PLAY

STEPS = 24          # env steps per PPO iteration (the runner's num_steps_per_env)
STAGES = [(0, 1.0), (500 * STEPS, 0.7), (1500 * STEPS, 0.45), (2500 * STEPS, 0.25)]
ALLOWED = ("foot", "knee", "hand")
BAD = [links for name, links in CONTACT_GROUPS.items() if not name.endswith(ALLOWED)]
TOUCHING = [links for name, links in CONTACT_GROUPS.items() if name.endswith(ALLOWED)]


@configclass
class FreeRewardsCfg(RewardsCfg):
    standing_past_box = RewTerm(func=free_mdp.standing_past_box, weight=10.0)
    bad_contact = RewTerm(func=free_mdp.bad_contact, weight=-2.0, params={"links": BAD})
    hard_contact = RewTerm(func=free_mdp.hard_contact, weight=-2.0, params={"links": TOUCHING})

    def __post_init__(self):
        self.action_rate.weight = -0.2          # calmer: twice the tracker's
        self.action_rate_2nd.weight = -0.1


@configclass
class FreeCurriculumCfg:
    loosen = CurrTerm(func=free_mdp.loosen, params={"stages": STAGES})


def _loosen_terminations(cfg):
    cfg.terminations.tracking_lost.params = {"max_pos": 1.0, "max_rot": 1.6}


@configclass
class BoxFreeEnvCfg(BoxTrackEnvCfg):
    rewards: FreeRewardsCfg = FreeRewardsCfg()
    curriculum: FreeCurriculumCfg = FreeCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        _loosen_terminations(self)


@configclass
class BoxFreeEnvCfg_PLAY(BoxTrackEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _loosen_terminations(self)
