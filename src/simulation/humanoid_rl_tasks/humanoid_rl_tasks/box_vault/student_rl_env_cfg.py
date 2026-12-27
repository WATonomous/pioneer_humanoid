"""PPO on the distilled box climb (student_env_cfg), to get over in conditions the copying did not prepare it for.

The actor sees what the student sees, so its weights load as is (tools/box_vault/student_to_ppo.py). The clip still
rewards the critic's and the actor's learning, but counts for less: getting over the box counts for more, an attempt is
cut off only when it is far off the clip, the box is seen with a larger error, and the robot is pushed.
"""
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.getup_env_cfg import EventsCfg

from .random_env_cfg import BoxRandomEnvCfg, BoxRandomEnvCfg_PLAY
from .student_env_cfg import _student_observations

TRACKING_SCALE = 0.5
PAST_BOX_WEIGHT = 30.0
LOST = {"max_pos": 1.5, "max_rot": 2.2}     # not removed: standing still must still end in a failure
BOX_ERROR = (0.08, 0.08, 0.05)              # per-episode perception error (m), x y z


@configclass
class BoxStudentRLEnvCfg(BoxRandomEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _student_observations(self)
        self.curriculum.loosen.params["stages"] = [(0, TRACKING_SCALE)]
        self.rewards.standing_past_box.weight = PAST_BOX_WEIGHT
        self.terminations.tracking_lost.params = dict(LOST)
        self.commands.motion.bias = BOX_ERROR
        self.events.push = EventsCfg().push


@configclass
class BoxStudentRLEnvCfg_PLAY(BoxRandomEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _student_observations(self)
        self.terminations.tracking_lost.params = dict(LOST)
