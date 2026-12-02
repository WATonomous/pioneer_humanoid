"""How often does a stage-3 checkpoint get up? One fall episode per env (all classes, deterministic actions, no observation
noise); prints the share that stood for 1 s at some point and the share still standing at the end, with the training's
domain randomization and pushes, and without them (--nominal).

    isaaclab.sh -p tools/fall_recovery/eval_recover.py --checkpoint <model.pt> --headless [--num_envs 2048 --nominal]
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=2048)
parser.add_argument("--nominal", action="store_true", help="no domain randomization or pushes (actuation delay stays)")
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.motion.track_prob = 0.0
    env_cfg.seed = 0
    if args.nominal:
        for name in list(vars(env_cfg.events)):
            setattr(env_cfg.events, name, None)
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
            new = alive & cmd.succeeded & ~ok
            t_ok[new] = (k + 1) * uenv.step_dt
            ok |= new
            end = torch.where(alive, cmd.standing(), end)
            if not alive.any():
                break
    per = "  ".join(f"{c} {ok[cls == i].float().mean():6.1%}" for i, c in enumerate(("easy", "medium", "hard")))
    print(f"\n[eval] {args.checkpoint}\n[eval] {'nominal' if args.nominal else 'randomized + pushes'}, {n} falls: "
          f"got up {ok.float().mean():6.1%} ({per}), standing at end {end.float().mean():6.1%}, "
          f"median time {t_ok[ok].median().item() if ok.any() else float('nan'):.1f} s", flush=True)


if __name__ == "__main__":
    main()
    import os
    os._exit(0)          # Isaac's app.close() can hang for minutes holding the GPU; the results are already printed
