"""Distilling the box climb into a policy that needs no motion clip while it runs.

The teacher is the policy from random_env_cfg, which sees the clip's contact targets, goal and phase. The student sees
only what a robot could: its own balance and joints, its last actions and the box, over a longer history. It acts in the
env and learns to output the teacher's actions. The clip still resets and ends the episodes, in training only.
"""
import copy

from isaaclab.utils import configclass

from .random_env_cfg import BoxRandomEnvCfg, BoxRandomEnvCfg_PLAY

HISTORY = 20                                                    # policy steps (0.4 s)
FROM_CLIP = ("contact_targets", "contact_flags", "goal", "phase")


def _split_observations(cfg):
    """``teacher``: what the teacher was trained on, without step noise. ``policy``: the student's."""
    teacher = copy.deepcopy(cfg.observations.policy)
    teacher.enable_corruption = False
    cfg.observations.teacher = teacher
    _student_observations(cfg)


def _student_observations(cfg):
    """only what a robot could know, over a longer history"""
    for name in FROM_CLIP:
        setattr(cfg.observations.policy, name, None)
    cfg.observations.policy.history_length = HISTORY           # every term, the box too: it shows how the base moves


@configclass
class BoxStudentEnvCfg(BoxRandomEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _split_observations(self)


@configclass
class BoxStudentEnvCfg_PLAY(BoxRandomEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _split_observations(self)
