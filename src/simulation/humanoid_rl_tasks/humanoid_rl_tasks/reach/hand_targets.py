"""Two hand targets that stay put in the world: sampled in front of where the robot stood at the start of the episode, so
leaning or stepping does not carry them along. Everything is ordered [left, right]."""
from __future__ import annotations

import torch
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat

from pioneer_humanoid.whole_body import LEFT_RIGHT_HAND_BODIES


class HandTargets(CommandTerm):
    cfg: HandTargetsCfg

    def __init__(self, cfg: HandTargetsCfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.hand_ids, _ = self.robot.find_bodies(LEFT_RIGHT_HAND_BODIES, preserve_order=True)
        self._grasp = torch.tensor(cfg.grasp_point, device=self.device).expand(self.num_envs, 2, 3)
        self._low, self._high = torch.tensor([cfg.x, cfg.y, cfg.z], device=self.device).T
        self.stance_pos = torch.zeros(self.num_envs, 3, device=self.device)  # on the ground, under the base at reset
        self.stance_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self.stance_quat[:, 0] = 1.0
        self.target_w = torch.zeros(self.num_envs, 2, 3, device=self.device)
        for name in ("error_left", "error_right", "reached"):
            self.metrics[name] = torch.zeros(self.num_envs, device=self.device)

    @property
    def hand_pos_w(self) -> torch.Tensor:
        """(N, 2, 3) the points between the jaws."""
        data = self.robot.data
        return data.body_link_pos_w[:, self.hand_ids] + quat_apply(data.body_link_quat_w[:, self.hand_ids], self._grasp)

    @property
    def error(self) -> torch.Tensor:
        """(N, 2) distance of each hand from its target."""
        return (self.target_w - self.hand_pos_w).norm(dim=-1)

    def _to_base(self, vec_w: torch.Tensor) -> torch.Tensor:
        quat = self.robot.data.root_link_quat_w.unsqueeze(1).expand(-1, 2, -1)
        return quat_apply_inverse(quat, vec_w)

    @property
    def command(self) -> torch.Tensor:
        """(N, 12) in the base frame: where the targets are, then how far each hand still has to go."""
        target_b = self._to_base(self.target_w - self.robot.data.root_link_pos_w.unsqueeze(1))
        return torch.cat([target_b, self._to_base(self.target_w - self.hand_pos_w)], dim=1).flatten(1)

    def reset(self, env_ids=None):
        # the reset events have already placed the robot
        ids = slice(None) if env_ids is None else env_ids
        self.stance_pos[ids, :2] = self.robot.data.root_link_pos_w[ids, :2]
        self.stance_pos[ids, 2] = self._env.scene.env_origins[ids, 2]
        self.stance_quat[ids] = yaw_quat(self.robot.data.root_link_quat_w[ids])
        return super().reset(env_ids)

    def _resample_command(self, env_ids):
        n = len(env_ids)
        local = self._low + torch.rand(n, 2, 3, device=self.device) * (self._high - self._low)
        local[:, 1, 1] *= -1.0  # y is the distance out to the hand's own side
        quat = self.stance_quat[env_ids].unsqueeze(1).expand(-1, 2, -1)
        self.target_w[env_ids] = self.stance_pos[env_ids].unsqueeze(1) + quat_apply(quat, local)

    def _update_metrics(self):
        error = self.error  # averaged over the episode by reset(), so these include the travel to each new target
        steps = self.cfg.episode_steps
        self.metrics["error_left"] += error[:, 0] / steps
        self.metrics["error_right"] += error[:, 1] / steps
        self.metrics["reached"] += (error < self.cfg.reached).all(dim=1).float() / steps

    def _update_command(self):
        pass


@configclass
class HandTargetsCfg(CommandTermCfg):
    class_type: type = HandTargets
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (4.0, 4.0)
    episode_steps: int = 1000
    grasp_point: tuple[float, float, float] = (0.0, 0.007, -0.21)  # between the jaws, in the wrist frame
    # the box, metres from the stance point: forward, out to the hand's side, above the ground
    x: tuple[float, float] = (0.20, 0.55)
    y: tuple[float, float] = (0.10, 0.50)
    z: tuple[float, float] = (0.65, 1.45)
    reached: float = 0.05
