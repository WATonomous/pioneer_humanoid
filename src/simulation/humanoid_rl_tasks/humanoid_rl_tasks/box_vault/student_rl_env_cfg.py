"""PPO on the distilled box climb (student_env_cfg), to get over in conditions the copying did not prepare it for.

The actor sees what the student sees, so its weights load as is (tools/box_vault/student_to_ppo.py). The clip still
rewards the critic's and the actor's learning, but counts for less: getting over the box counts for more, an attempt is
cut off only when it is far off the clip, the box is seen with a larger error, and the robot is pushed.
"""
import os

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.getup_env_cfg import EventsCfg

from . import track_mdp
from .random_env_cfg import BoxRandomEnvCfg, BoxRandomEnvCfg_PLAY
from .student_env_cfg import _student_observations
from .track_env_cfg import MOTION_DIR

TRACKING_SCALE = 0.5
PAST_BOX_WEIGHT = 30.0
ARMS_AT_REST_WEIGHT = 20.0
TORQUE_MARGIN = 0.8                         # share of the motors' peak torque, as the get-up policy gets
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


@configclass
class BoxStudentStandEnvCfg(BoxStudentRLEnvCfg):
    """The climb started from standing, as the demo's walking policy hands the robot over. The clips start mid-step, so
    the start moves from their pose to standing a little at a time."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.standing_start = 1.0
        self.commands.motion.stand_level = 0.0
        self.curriculum.stand = CurrTerm(func=track_mdp.stand_level)


@configclass
class BoxStudentRestEnvCfg(BoxStudentStandEnvCfg):
    """The climb from standing, taught to let its arms down once over the box. Continues a BoxStudentStand run, with
    the clips of tools/box_vault/rest_arms.py (ref_D_rest beside the usual ones)."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.stand_level = 1.0
        self.commands.motion.motion_dir = os.path.join(os.path.dirname(MOTION_DIR), "ref_D_rest")
        self.rewards.arms_at_rest = RewTerm(func=track_mdp.arms_at_rest, weight=ARMS_AT_REST_WEIGHT)


@configclass
class BoxStudentSafeEnvCfg(BoxStudentRestEnvCfg):
    """BoxStudentRest with the motors held below their peak torque. Continues a BoxStudentRest run."""

    def __post_init__(self):
        super().__post_init__()
        self.events.motors.params["torque_margin"] = TORQUE_MARGIN


@configclass
class BoxStudentStandEnvCfg_PLAY(BoxStudentRLEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.standing_start = 1.0
