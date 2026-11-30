"""Run a get-up tracker checkpoint on every get-up from its first frame, to see which ones it fails; optionally watch it.

  eval (headless):  every get-up in its own env (84), --episodes rounds each, no observation noise; prints a per-get-up table
                    (success rate, mean phase reached when it lost tracking) and writes <out>.json
  view (GUI):       GETUP_PLAY_SEGMENTS="3,17,40" ... --view: those get-ups, one env each, with the reference drawn as dots:
                    blue = the reference's contact-group points, green = contact now, red = next contact onset, status ball
                    above each robot (yellow = tracking, red = lost: it then restarts from the first frame)

    GETUP_PLAY_SEGMENTS=all GETUP_PLAY_PHASE=0 isaaclab.sh -p tools/fall_recovery/eval_getups.py --checkpoint <model.pt> \
        --num_envs 84 --episodes 5 --headless
    GETUP_PLAY_SEGMENTS=3,17 GETUP_PLAY_PHASE=0 isaaclab.sh -p tools/fall_recovery/eval_getups.py --checkpoint <model.pt> \
        --num_envs 2 --view
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=84)
parser.add_argument("--episodes", type=int, default=5, help="eval: episodes per get-up")
parser.add_argument("--view", action="store_true", help="GUI: keep playing and draw the reference")
parser.add_argument("--out", default="")
parser.add_argument("--task", default="Isaac-Getup-Track-PioneerHumanoid-Play-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg, GetupTrackPPORunnerCfg  # noqa: E402

HIDDEN = (0.0, 0.0, -50.0)


def sphere(r, color):
    return sim_utils.SphereCfg(radius=r, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.episode_length_s = 13.0
    env = gym.make(args.task, cfg=env_cfg)
    cmd = env.unwrapped.command_manager.get_term("motion")
    lib = cmd.lib
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupRecoverPPORunnerCfg() if "Recover" in args.task else GetupTrackPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    uenv = env.unwrapped
    n = args.num_envs
    seg = cmd.segment.clone()
    names = lib.clip_names
    print(f"[eval] {args.checkpoint}: {n} envs, get-ups {seg.tolist()[:12]}{'...' if n > 12 else ''}", flush=True)

    if args.view:
        contacts = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/contacts", markers={
            "now": sphere(0.05, (0.1, 0.9, 0.2)), "next": sphere(0.04, (0.95, 0.15, 0.1)), "ref": sphere(0.05, (0.2, 0.45, 1.0))}))
        status = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/status", markers={
            "ok": sphere(0.12, (0.95, 0.8, 0.1)), "lost": sphere(0.12, (0.95, 0.1, 0.1))}))
        o = uenv.scene.env_origins.cpu().numpy()
        c = o.mean(0)
        uenv.sim.set_camera_view(eye=(c[0] - 6.0, c[1] - 6.0, 5.0), target=(c[0], c[1], 0.5))

    obs = env.get_observations()
    ep_count = torch.zeros(n, dtype=torch.long, device=uenv.device)
    succ = torch.zeros(n, device=uenv.device)
    lost_phase = [[] for _ in range(n)]
    last_phase = cmd.phase.clone()
    lost_flag = torch.zeros(n, dtype=torch.bool, device=uenv.device)
    step = 0
    while app.is_running():
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)
        step += 1
        term = uenv.reset_terminated.clone()           # tracking lost (segment end / time-out are time-outs)
        done = dones.bool()
        if done.any():
            for i in torch.where(done)[0].tolist():
                if ep_count[i] < args.episodes:
                    if term[i]:
                        lost_phase[i].append(float(last_phase[i]))
                    else:
                        succ[i] += 1
                    ep_count[i] += 1
            lost_flag[:] = term & done
        last_phase = torch.where(done, last_phase, cmd.phase)
        if args.view:
            g = len(lib.group_names)
            tgt, ok = cmd.ref_target
            now = lib.contact[cmd.frame]
            ref = cmd.ref_body_pos
            pts, kinds = [], []
            for b in range(g):
                pts += [ref[:, b], torch.where(now[:, b:b + 1], tgt[:, b], torch.tensor(HIDDEN, device=uenv.device)),
                        torch.where((~now[:, b:b + 1]) & ok[:, b:b + 1], tgt[:, b], torch.tensor(HIDDEN, device=uenv.device))]
                kinds += [2, 0, 1]
            P = torch.stack(pts, 1).reshape(-1, 3)
            P = torch.where(P[:, 2:3] > -1, P + torch.tensor([0, 0, 0.02], device=uenv.device), P)
            K = torch.tensor(kinds, device=uenv.device).repeat(n)
            contacts.visualize(translations=P, marker_indices=K)
            sp = uenv.scene.env_origins + torch.tensor([0, 0, 1.8], device=uenv.device)
            status.visualize(translations=sp, marker_indices=(term & done).long())
            if step % 100 == 0:
                print("[view] " + "  ".join(f"{names[int(seg[i])].replace('fallAndGetUp', 'fG')}:ph{float(cmd.phase[i]):.2f}"
                                            for i in range(min(n, 12))), flush=True)
        elif bool((ep_count >= args.episodes).all()):
            break

    if not args.view:
        rows = []
        for i in range(n):
            k = int(ep_count[i])
            rows.append(dict(segment=int(seg[i]), name=names[int(seg[i])], length_s=float((lib.seg_end[seg[i]] - lib.seg_start[seg[i]]) / lib.fps),
                             episodes=k, success=float(succ[i]) / max(k, 1),
                             mean_lost_phase=float(np.mean(lost_phase[i])) if lost_phase[i] else None))
        rows.sort(key=lambda r: r["success"])
        print(f"\n[eval] success per get-up ({args.episodes} episodes each, from the first frame):")
        for r in rows:
            lp = f"{r['mean_lost_phase']:.2f}" if r["mean_lost_phase"] is not None else "  - "
            print(f"  seg {r['segment']:3d} {r['name']:28s} {r['length_s']:5.1f}s  success {r['success']:4.0%}  lost at phase {lp}")
        tot = np.mean([r["success"] for r in rows])
        full = sum(r["success"] == 1 for r in rows)
        zero = sum(r["success"] == 0 for r in rows)
        print(f"\n[eval] mean success {tot:.1%}; {full} get-ups always succeed, {zero} never do, of {len(rows)}", flush=True)
        out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.checkpoint)), "eval_getups.json")
        json.dump(rows, open(out, "w"), indent=1)
        print(f"[eval] -> {out}", flush=True)


if __name__ == "__main__":
    main()
    app.close()
