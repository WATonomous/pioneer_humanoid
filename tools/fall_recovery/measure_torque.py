"""How much torque does the get-up policy actually use? Runs a stage-3 checkpoint on fall episodes (all classes, the training
randomisation, no observation noise, deterministic actions) and prints, per motor group, the applied torque's percentiles
and peak next to the group's current cap, and how often the cap is hit.

    isaaclab.sh -p tools/fall_recovery/measure_torque.py --checkpoint <model.pt> --headless [--num_envs 512 --seconds 30]
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=512)
parser.add_argument("--seconds", type=float, default=30.0)
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import re  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg  # noqa: E402
from pioneer_humanoid.getup_urdf import SIM_MOTOR_GROUPS  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.motion.track_prob = 0.0
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    uenv.command_manager.get_term("motion").class_max = 2
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupRecoverPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    robot = uenv.scene["robot"]
    names = robot.joint_names
    cap = robot.data.joint_effort_limits[0].clone()
    steps = int(args.seconds / uenv.step_dt)
    samples = []
    with torch.inference_mode():
        obs = env.get_observations()
        for _ in range(steps):
            obs, _, _, _ = env.step(policy(obs))
            samples.append(robot.data.applied_torque.abs().half())
    tau = torch.stack(samples).float().reshape(-1, len(names))           # (steps x envs, joints)
    print(f"\n[torque] {args.checkpoint}\n[torque] {args.num_envs} envs x {args.seconds:g} s of fall episodes "
          f"({tau.shape[0]} samples per joint)")
    print(f"[torque] {'group':10s} {'cap':>6s} {'p50':>6s} {'p99':>6s} {'p99.9':>6s} {'max':>6s} {'at cap':>7s}  worst joint")
    for g, (exprs, *_) in SIM_MOTOR_GROUPS.items():
        idx = [i for i, n in enumerate(names) if any(re.fullmatch(e, n) for e in exprs)]
        t = tau[:, idx]
        c = cap[idx].max().item()
        q = torch.quantile(t.flatten()[torch.randperm(t.numel(), device=t.device)[:2_000_000]],
                           torch.tensor([0.5, 0.99, 0.999], device=t.device)).tolist()
        sat = (t >= 0.99 * cap[idx]).float().mean().item()
        worst = names[idx[int(t.max(0).values.argmax())]]
        print(f"[torque] {g:10s} {c:6.1f} {q[0]:6.1f} {q[1]:6.1f} {q[2]:6.1f} {t.max().item():6.1f} {sat:7.2%}  {worst}")
    print("[torque] done", flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)          # Isaac's app.close() can hang for minutes holding the GPU; the results are already printed
