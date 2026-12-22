"""Observations the walking policy expects, so the box vault can be warm-started from it."""
from __future__ import annotations

import torch

from isaaclab.utils.math import euler_xyz_from_quat, wrap_to_pi

from .rewards import GOAL_X, base_position

__all__ = ["walk_command"]


def walk_command(env, speed: float = 0.5, asset_name: str = "robot") -> torch.Tensor:
    """(N, 3): the walking policy's velocity command (vx, vy, yaw rate). Forward, easing to a stop at the goal, and
    turning back to face +x as the walking task's heading command does."""
    _, _, yaw = euler_xyz_from_quat(env.scene[asset_name].data.root_quat_w)
    command = torch.zeros(env.num_envs, 3, device=env.device)
    command[:, 0] = speed * ((GOAL_X - base_position(env, asset_name)[:, 0]) / 0.3).clamp(0.0, 1.0)
    command[:, 2] = (-0.5 * wrap_to_pi(yaw)).clamp(-1.0, 1.0)
    return command
