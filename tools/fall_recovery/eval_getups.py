"""Which get-ups can a stage-1 tracker do? Runs it on every get-up from its first frame, one env each, --episodes times, no
observation noise; prints per get-up the success rate and the mean phase where it lost tracking, and writes a json.

    isaaclab.sh -p tools/fall_recovery/eval_getups.py --checkpoint <model.pt> --headless [--episodes 5]
"""
import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--episodes", type=int, default=5, help="episodes per get-up")
parser.add_argument("--out", default="", help="json (default: eval_getups.json next to the checkpoint)")
parser.add_argument("--task", default="Isaac-Getup-Track-PioneerHumanoid-Play-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupTrackPPORunnerCfg  # noqa: E402


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, use_fabric=True)
    m = env_cfg.commands.motion
    m.segment_per_env, m.initial_phase, m.phase_step = True, 0.0, 0.0      # env i: get-up i, from its first frame
    n = len([f for f in os.listdir(m.motion_dir) if f.endswith(".npz")])
    env_cfg.scene.num_envs = n
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    lib = cmd.lib
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupTrackPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    seg = cmd.segment.clone()

    obs = env.get_observations()
    episodes = torch.zeros(n, dtype=torch.long, device=uenv.device)
    successes = torch.zeros(n, device=uenv.device)
    lost_phase = [[] for _ in range(n)]
    last_phase = cmd.phase.clone()
    while app.is_running() and not bool((episodes >= args.episodes).all()):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
        lost = uenv.reset_terminated            # tracking lost (segment end and time-out are time-outs)
        for i in torch.where(dones.bool())[0].tolist():
            if episodes[i] < args.episodes:
                if lost[i]:
                    lost_phase[i].append(float(last_phase[i]))
                else:
                    successes[i] += 1
                episodes[i] += 1
        last_phase = torch.where(dones.bool(), last_phase, cmd.phase)

    rows = [dict(segment=int(s), name=lib.clip_names[int(s)],
                 length_s=float((lib.seg_end[s] - lib.seg_start[s]) / lib.fps),
                 success=float(successes[i]) / args.episodes,
                 mean_lost_phase=float(np.mean(lost_phase[i])) if lost_phase[i] else None) for i, s in enumerate(seg.tolist())]
    rows.sort(key=lambda r: r["success"])
    print(f"\n[eval] {args.checkpoint}: success per get-up ({args.episodes} episodes each, from the first frame)")
    for r in rows:
        lp = f"{r['mean_lost_phase']:.2f}" if r["mean_lost_phase"] is not None else "  - "
        print(f"  {r['name']:28s} {r['length_s']:5.1f}s  success {r['success']:4.0%}  lost at phase {lp}")
    print(f"[eval] mean success {np.mean([r['success'] for r in rows]):.1%}; {sum(r['success'] == 1 for r in rows)} always "
          f"succeed, {sum(r['success'] == 0 for r in rows)} never, of {len(rows)}", flush=True)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "eval_getups.json")
    json.dump(rows, open(out, "w"), indent=1)
    print(f"[eval] -> {out}", flush=True)
    os._exit(0)                  # app.close() can hang for minutes holding the GPU; the results are written


if __name__ == "__main__":
    main()
