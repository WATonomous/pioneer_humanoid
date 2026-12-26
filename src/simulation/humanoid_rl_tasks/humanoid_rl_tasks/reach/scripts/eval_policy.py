"""Score a reach policy over one 20 s episode per robot (5 target pairs), noise-free, and record a few for a video.

    isaaclab.sh -p eval_policy.py model.pt [rollout.npz] [--push 0.5]

"settled" is the last second of each 4 s target. Robots that fell are left out of the hand errors and counted as failures.
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("rollout", nargs="?")
p.add_argument("--num_envs", type=int, default=512)
p.add_argument("--push", type=float, default=0.0, help="m/s sideways shove, random direction, every 5 s")
p.add_argument("--seed", type=int, default=101, help="not the training seed (42)")
a = p.parse_args()
app = AppLauncher(headless=True).app

import gymnasium as gym
import humanoid_rl_tasks  # noqa: F401
import numpy as np
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from rsl_rl.runners import OnPolicyRunner

TASK, RECORD = "Isaac-Reach-PioneerWholeBody-Play-v0", 32
env_cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=a.num_envs)
env_cfg.seed = a.seed
agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent.clip_actions)
runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0")
runner.load(a.checkpoint)
policy = runner.get_inference_policy(device="cuda:0")
u = env.unwrapped
u.episode_length_buf[:] = 0
robot, cmd, contact = u.scene["robot"], u.command_manager.get_term("hands"), u.scene.sensors["contact_forces"]
feet, _ = robot.find_bodies(["l_foot", "r_foot"], preserve_order=True)
cfeet, _ = contact.find_bodies(["l_foot", "r_foot"], preserve_order=True)

n, dev = a.num_envs, u.device
alive = torch.ones(n, dtype=torch.bool, device=dev)
start = robot.data.body_pos_w[:, feet, :2].clone()
total = torch.zeros(n, 2, device=dev)
settled, airborne, torque, speed, drift = [], [], [], [], torch.zeros(n, device=dev)
log = {"root": [], "q": [], "targets": []}
obs = env.get_observations()
for k in range(995):  # stop just before the time-out resets everyone
    if a.push and k and k % 250 == 0:
        angle = 2 * np.pi * torch.rand(n, device=dev)
        vel = robot.data.root_vel_w.clone()
        vel[:, 0] += a.push * angle.cos()
        vel[:, 1] += a.push * angle.sin()
        robot.write_root_velocity_to_sim(vel)
    if a.rollout:
        log["root"].append(torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], 1)[:RECORD].cpu().numpy())
        log["q"].append(robot.data.joint_pos[:RECORD].cpu().numpy())
        log["targets"].append(cmd.target_w[:RECORD].cpu().numpy())
    with torch.inference_mode():
        obs, _, done, _ = env.step(policy(obs))
    alive &= ~done.bool()
    e = cmd.error
    window = (cmd.time_left <= 1.0) & (cmd.time_left > 0.0)
    settled.append(torch.where((window & alive).unsqueeze(1), e, torch.nan))
    airborne.append((contact.data.net_forces_w[:, cfeet].norm(dim=-1) < 1.0).any(1)[alive].float().mean())
    torque.append((robot.data.applied_torque.abs() / robot.data.joint_effort_limits)[alive].amax(1).mean())
    speed.append(robot.data.joint_vel[alive].abs().mean())
    drift = torch.where(alive, (robot.data.body_pos_w[:, feet, :2] - start).norm(dim=-1).amax(1), drift)
s = torch.stack(settled)  # (T, N, 2)
ok = s[~s.isnan().any(-1)]
q = lambda x, f: 100 * torch.quantile(x[torch.randperm(len(x), device=dev)[:1_000_000]], f).item()
print(f"RESULT {a.checkpoint} push={a.push}")
print(f"  survived 20 s: {100 * alive.float().mean():.1f}%")
if len(ok):
    print(f"  settled hand error cm: left median {q(ok[:, 0], .5):.1f}, right median {q(ok[:, 1], .5):.1f}, 95th pct {q(ok.flatten(), .95):.1f}")
    print(f"  both hands within 5 cm: {100 * (ok < .05).all(1).float().mean():.1f}%, within 3 cm: {100 * (ok < .03).all(1).float().mean():.1f}%")
print(f"  a foot off the ground: {100 * torch.stack(airborne).nanmean():.1f}% of the time; foot moved from its start: "
      f"median {100 * drift[alive].median():.1f} cm, max {100 * (drift[alive].max() if alive.any() else torch.tensor(torch.nan)):.1f} cm")
print(f"  hardest motor {100 * torch.stack(torque).nanmean():.0f}% of its limit, mean joint speed {torch.stack(speed).nanmean():.2f} rad/s", flush=True)
if a.rollout:
    np.savez(a.rollout, **{k: np.stack(v) for k, v in log.items()}, joint_names=robot.joint_names, dt=u.step_dt)
env.close()
app.close()
