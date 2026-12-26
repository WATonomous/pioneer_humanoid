"""Smoke test of the reach task: the hand points, that targets stay put, the reward of a perfect reach, 300 finite steps.

    isaaclab.sh -p check_env.py
"""
from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import gymnasium as gym
import humanoid_rl_tasks  # noqa: F401
import torch
from isaaclab.utils.math import quat_apply_inverse
from isaaclab_tasks.utils import parse_env_cfg

TASK = "Isaac-Reach-PioneerWholeBody-v0"
env = gym.make(TASK, cfg=parse_env_cfg(TASK, device="cuda:0", num_envs=64))
env.reset(seed=0)
u = env.unwrapped
cmd, robot = u.command_manager.get_term("hands"), u.scene["robot"]
print("obs", u.observation_manager.group_obs_dim, "actions", u.action_manager.total_action_dim)
print("hands from base, L/R:", quat_apply_inverse(robot.data.root_quat_w[:1].expand(2, -1), cmd.hand_pos_w[0] - robot.data.root_pos_w[0]).cpu().numpy().round(3).tolist())


def stance_frame():
    return quat_apply_inverse(cmd.stance_quat.unsqueeze(1).expand(-1, 2, -1), cmd.target_w - cmd.stance_pos.unsqueeze(1))


def in_box():
    t = stance_frame() * torch.tensor([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]], device=u.device)
    return ((t >= cmd._low - 1e-4) & (t <= cmd._high + 1e-4)).all().item()


assert in_box(), "targets outside the box"
# reward terms with the targets moved onto the hands
saved = cmd.target_w.clone()
cmd.target_w[:] = cmd.hand_pos_w
rew = {n: u.reward_manager.get_term_cfg(n) for n in ("hands_coarse", "hands_fine")}
vals = {n: c.func(u, **c.params).min().item() for n, c in rew.items()}
print("reward at the target (want 1):", vals)
assert min(vals.values()) > 0.999
cmd.target_w[:] = saved

moved = resampled = falls = 0
seen = [cmd.target_w - u.scene.env_origins.unsqueeze(1)]
for i in range(300):
    before, stance, age = cmd.target_w.clone(), cmd.stance_pos.clone(), cmd.time_left.clone()
    act = (0.0 if i < 100 else 0.5) * torch.randn(env.action_space.shape, device=u.device)
    obs, r, term, trunc, _ = env.step(act)
    checks = dict(obs=obs["policy"], rew=r, q=robot.data.joint_pos, qd=robot.data.joint_vel, root=robot.data.root_state_w)
    bad = [k for k, v in checks.items() if not torch.isfinite(v).all()]
    assert not bad, f"non-finite {bad} at step {i}"
    fresh = cmd.time_left > age  # resampled (or reset) this step
    moved += ((cmd.target_w - before).abs().amax((1, 2)) > 0)[~fresh].sum().item()
    resampled += (fresh & ~(term | trunc)).sum().item()
    falls += term.sum().item()
    seen.append((cmd.target_w - u.scene.env_origins.unsqueeze(1))[fresh])
    assert in_box(), f"targets left the box at step {i}"
print(f"targets that moved without a resample: {moved} (want 0); resampled mid-episode: {resampled}; falls: {falls}")
assert moved == 0
seen = torch.cat(seen).flatten(1).round(decimals=4)
print(f"distinct target pairs: {len(torch.unique(seen, dim=0))} of {len(seen)} drawn")
assert len(torch.unique(seen, dim=0)) == len(seen), "targets repeat"
print("PASS", flush=True)
env.close()
app.close()
