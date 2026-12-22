"""Box vault terminations that Isaac Lab does not have. Success does not end the episode: standing on the far side
keeps paying until the time-out."""
from __future__ import annotations

import torch

__all__ = ["off_course"]


def off_course(env, lateral_limit: float = 0.6, backward_limit: float = -1.0, asset_name: str = "robot") -> torch.Tensor:
    """Too far to the side (going around the box) or backwards."""
    pos = env.scene[asset_name].data.root_pos_w - env.scene.env_origins
    return (pos[:, 1].abs() > lateral_limit) | (pos[:, 0] < backward_limit)
