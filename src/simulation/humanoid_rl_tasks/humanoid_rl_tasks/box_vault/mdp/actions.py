"""Joint position targets with a hard limit on how far some joints can be commanded from their resting pose."""
from __future__ import annotations

import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.string import resolve_matching_names

__all__ = ["LimitedJointPositionAction", "LimitedJointPositionActionCfg"]


class LimitedJointPositionAction(JointPositionAction):
    """The targets of ``cfg.limit_joints`` stay within ``cfg.limit`` rad of the default position."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        ids, _ = resolve_matching_names(cfg.limit_joints, self._joint_names)
        self.limit = torch.full((self.action_dim,), float("inf"), device=self.device)
        self.limit[ids] = cfg.limit

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        rest = self._asset.data.default_joint_pos[:, self._joint_ids]
        self._processed_actions = rest + (self._processed_actions - rest).clamp(-self.limit, self.limit)


@configclass
class LimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = LimitedJointPositionAction
    limit: float = 0.5              # rad
    limit_joints: list[str] = []
