"""Box vault terminations that Isaac Lab does not have. Success does not end the episode: standing on the far side
keeps paying until the time-out."""
from __future__ import annotations

import torch

__all__ = ["off_course", "head_contact", "head_hit", "low_limbs"]


def off_course(env, lateral_limit: float = 0.6, backward_limit: float = -1.0, asset_name: str = "robot") -> torch.Tensor:
    """Too far to the side (going around the box) or backwards."""
    pos = env.scene[asset_name].data.root_pos_w - env.scene.env_origins
    return (pos[:, 1].abs() > lateral_limit) | (pos[:, 0] < backward_limit)


def head_contact(env, sensor_cfg) -> torch.Tensor:
    """The head or neck is touching something (anything, the robot's own arms included)."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    return forces.norm(dim=-1).amax(dim=(1, 2)) > 1.0


def head_hit(env, sensor_cfg, asset_cfg, max_height: float = 1.05) -> torch.Tensor:
    """The head touches something while low: the floor or the box. Higher up it can only be the robot's own arm, which
    costs reward (rewards.head_touch) without ending the episode. Standing, the head is well above ``max_height``."""
    head_z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2].amin(dim=1) - env.scene.env_origins[:, 2]
    return head_contact(env, sensor_cfg) & (head_z < max_height)


def low_limbs(env, asset_cfg, min_height: float = 0.15) -> torch.Tensor:
    """A knee or a hand is down at floor level: kneeling or propped on the hands, not getting over."""
    z = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2] - env.scene.env_origins[:, 2:3]
    return (z < min_height).any(dim=1)
