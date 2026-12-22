"""Box height curriculum: random low boxes first, then each env's box gets taller when its robot makes it over and lower
when it does not."""
from __future__ import annotations

import torch

from .rewards import passed_box

__all__ = ["box_height_levels"]


def box_height_levels(env, env_ids, min_height: float = 0.2, warmup_max_height: float = 0.3, max_height: float = 0.8,
                      step: float = 0.025, warmup_steps: int = 24_000):
    """Runs on the envs being reset, before they move. For the first ``warmup_steps`` env steps (1000 PPO iterations of
    24) each gets a random height in [min_height, warmup_max_height]; after that, standing past the box at the end of the
    attempt raises that env's box by ``step`` and anything else lowers it. ``env.box_heights`` is what set_box_height
    then applies. The step count restarts with every run. Returns the mean height (log: Curriculum/box_height)."""
    if not hasattr(env, "box_heights"):
        env.box_heights = torch.full((env.num_envs,), min_height, device=env.device)
    if env.common_step_counter < warmup_steps:
        heights = torch.rand_like(env.box_heights[env_ids]) * (warmup_max_height - min_height) + min_height
    else:
        change = torch.where(passed_box(env)[env_ids], step, -step)
        heights = (env.box_heights[env_ids] + change).clamp(min_height, max_height)
    env.box_heights[env_ids] = heights
    return env.box_heights.mean()
