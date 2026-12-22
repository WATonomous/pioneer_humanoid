"""Box height curriculum: each env's box gets taller when its robot makes it over, lower when it does not."""
from __future__ import annotations

import torch

from .rewards import passed_box

__all__ = ["box_height_levels"]


def box_height_levels(env, env_ids, min_height: float = 0.2, max_height: float = 0.8, step: float = 0.025):
    """Runs on the envs being reset, before they move: standing past the box at the end of the attempt raises that
    env's box by ``step``, anything else lowers it. ``env.box_heights`` is what set_box_height then applies.
    Returns the mean height, which the training log shows as Curriculum/box_height."""
    if not hasattr(env, "box_heights"):
        env.box_heights = torch.full((env.num_envs,), min_height, device=env.device)
    change = torch.where(passed_box(env)[env_ids], step, -step)
    env.box_heights[env_ids] = (env.box_heights[env_ids] + change).clamp(min_height, max_height)
    return env.box_heights.mean()
