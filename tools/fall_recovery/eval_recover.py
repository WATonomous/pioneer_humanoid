"""How often does a stage-3 checkpoint get up? One fall episode per env (all classes, deterministic actions, no observation
noise); prints the share that stood for 1 s at some point and the share still standing at the end, and how much of each
motor's peak torque and no-load speed it used. With the training's domain randomization and pushes, or without (--nominal);
either way on the motors' full limits times --torque_scale / --speed_scale (not the training's safety margin).

    isaaclab.sh -p tools/fall_recovery/eval_recover.py --checkpoint <model.pt> --headless [--num_envs 2048 --nominal]
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--nominal", action="store_true", help="no domain randomization or pushes (actuation delay stays)")
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
parser.add_argument("--torque_scale", type=float, default=1.0, help="share of each motor's peak torque available")
parser.add_argument("--speed_scale", type=float, default=1.0, help="share of each motor's no-load speed available")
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
from humanoid_rl_tasks.getup.mdp.terms import arm_pose_error, foot_gap  # noqa: E402
from pioneer_humanoid.getup_urdf import MOTORS, SIM_MOTOR_GROUPS  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.motion.track_prob = 0.0
    env_cfg.seed = 0
    if args.nominal:
        for name in list(vars(env_cfg.events)):
            setattr(env_cfg.events, name, None)
    else:
        env_cfg.events.motors.params.update(torque_margin=1.0, speed_margin=1.0)
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    cmd.class_max = 2
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupRecoverPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)

    n, dev = args.num_envs, uenv.device
    robot = uenv.scene["robot"]
    arm_dev = torch.zeros(1, 14, device=dev)
    gap = torch.zeros(1, device=dev)
    for a in robot.actuators.values():
        a.effort_limit *= args.torque_scale
        a.stall *= args.torque_scale
        a.velocity_limit *= args.speed_scale
    torque, speed = [], []
    with torch.inference_mode():
        env.reset()
        obs = env.get_observations()
        cls = cmd.fall_class.clone()
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        ok, end = torch.zeros_like(alive), torch.zeros_like(alive)
        t_ok = torch.full((n,), float("nan"), device=dev)
        for k in range(int(env_cfg.episode_length_s / uenv.step_dt) + 2):
            obs, _, done, _ = env.step(policy(obs))
            alive &= ~done.bool()
            torque.append(robot.data.applied_torque[alive][::4].abs().half())
            speed.append(robot.data.joint_vel[alive][::4].abs().half())
            new = alive & cmd.succeeded & ~ok
            t_ok[new] = (k + 1) * uenv.step_dt
            ok |= new
            end = torch.where(alive, cmd.standing(), end)
            if k == int(11.0 / uenv.step_dt):
                arm_dev = torch.rad2deg(arm_pose_error(robot))[alive & cmd.standing()]
                gap = foot_gap(robot)[alive & cmd.standing()]
            if not alive.any():
                break
    per = "  ".join(f"{c} {ok[cls == i].float().mean():6.1%}" for i, c in enumerate(("easy", "medium", "hard")))
    print(f"\n[eval] {args.checkpoint}\n[eval] {'nominal' if args.nominal else 'randomized + pushes'}, {n} falls: "
          f"got up {ok.float().mean():6.1%} ({per}), standing at end {end.float().mean():6.1%}, "
          f"median time {t_ok[ok].median().item() if ok.any() else float('nan'):.1f} s  "
          f"[torque x{args.torque_scale:g}, speed x{args.speed_scale:g}]", flush=True)

    # arm pose at 11 s, among the robots standing: the arms should hang at the sides
    print(f"[arm] {len(arm_dev)} standing at 11 s: mean joint error {arm_dev.mean():.1f} deg, worst joint of a robot: "
          f"median {arm_dev.amax(1).median():.1f} p90 {arm_dev.amax(1).quantile(0.9):.1f} deg, "
          f"{(arm_dev.amax(1) < 20).float().mean():.0%} with every arm joint within 20 deg of neutral", flush=True)

    print(f"[stance] foot gap standing at 11 s: mean {gap.mean():.2f} m, p10 {gap.quantile(0.1):.2f}, p90 {gap.quantile(0.9):.2f} "
          f"(hips 0.17 m apart); "
          f"{((gap > 0.15) & (gap < 0.31)).float().mean():.0%} within 0.15-0.31 m, {(gap < 0.12).float().mean():.1%} under 0.12 m, "
          f"{(gap < 0).float().mean():.1%} crossed", flush=True)

    # usage, as a share of the motor's full peak torque / no-load speed
    torque, speed = torch.cat(torque).float(), torch.cat(speed).float()
    print(f"[use] {'group':10s} {'torque p99':>10s} {'p99.9':>6s} {'>80%':>6s} {'speed p99':>10s} {'p99.9':>6s} {'>80%':>6s}")
    for g, (exprs, motor, *_) in SIM_MOTOR_GROUPS.items():
        idx = [i for i, x in enumerate(robot.joint_names) if any(re.fullmatch(e, x) for e in exprs)]
        row = f"[use] {g:10s}"
        for data, limit in ((torque, MOTORS[motor].peak), (speed, MOTORS[motor].no_load)):
            r = data[:, idx].flatten() / limit
            q = torch.quantile(r[torch.randperm(r.numel(), device=r.device)[:2_000_000]], torch.tensor([0.99, 0.999], device=r.device))
            row += f" {q[0]:10.0%} {q[1]:6.0%} {(r > 0.8).float().mean():6.2%}"
        print(row, flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)          # Isaac's app.close() can hang for minutes holding the GPU; the results are already printed
