"""Run a box climbing policy, without action noise, once per env from the clip's start, and count who gets over.

    $ISAACLAB -p tools/box_vault/evaluate.py --task Isaac-BoxStudent-PioneerHumanoid-v0 --checkpoint <model.pt> \\
        --condition clean --headless

Env i climbs height i % 7 on depth i % (number of depths), so every pair is covered evenly. "Over" is the training
log's measure: the clip ran out with the robot past the box, upright and at standing height. Writes one JSON line.
"""
import argparse
import json

from isaaclab.app import AppLauncher

# start offsets (x, y, yaw) as training draws them, and half as far again
CUTOFFS = {"strict": {"max_pos": 1.0, "max_rot": 1.6}, "loose": {"max_pos": 1.5, "max_rot": 2.2}}
BIAS = (0.03, 0.03, 0.02)                                               # box perception error (m)
TRAINED = ((-0.5, 0.4), (-0.35, 0.35), (-0.35, 0.35))
WIDER = ((-0.75, 0.6), (-0.52, 0.52), (-0.52, 0.52))
CONDITIONS = {
    "clean": {},
    "sensor_noise": {"noise": True},
    "noise_pushes": {"noise": True, "push": True},
    "box_error": {"noise": True, "bias": (0.08, 0.08, 0.05)},          # training: (0.03, 0.03, 0.02) m
    "wider_start": {"noise": True, "start": WIDER},
    "new_depths": {"noise": True, "depths": [0.6, 0.7, 1.55, 1.7]},    # training: 0.75 to 1.4 m
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--condition", required=True, choices=list(CONDITIONS))
parser.add_argument("--num_envs", type=int, default=3500)
# how far off the clip ends an attempt, the same for every policy whatever it trained with
parser.add_argument("--cutoff", default="strict", choices=["strict", "loose"])
parser.add_argument("--stand", action="store_true", help="every attempt starts from standing (BoxStudentStand)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import DistillationRunner, OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import humanoid_rl_tasks  # noqa: E402, F401
from humanoid_rl_tasks.box_vault import free_mdp, random_env_cfg  # noqa: E402
from humanoid_rl_tasks.getup.getup_env_cfg import EventsCfg  # noqa: E402


def main():
    cond = CONDITIONS[args.condition]
    depths = cond.get("depths", random_env_cfg.DEPTHS)
    random_env_cfg.DEPTHS = depths                     # read by the env config when it is built
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = 123
    cfg.curriculum.loosen = None
    cfg.observations.policy.enable_corruption = cond.get("noise", False)
    cfg.events.push = EventsCfg().push if cond.get("push") else None
    cfg.terminations.tracking_lost.params = dict(CUTOFFS[args.cutoff])
    m = cfg.commands.motion
    m.random_start, m.initial_phase, m.segment_per_env = False, 0.0, True
    m.start_x, m.start_y, m.start_yaw = cond.get("start", TRAINED)
    m.bias = cond.get("bias", BIAS)
    if args.stand:
        m.standing_start, m.stand_level, m.stand_frontier = 1.0, 1.0, 1.0
        cfg.curriculum.stand = None

    agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=cfg), clip_actions=agent.clip_actions)
    u = env.unwrapped
    runner_class = DistillationRunner if agent.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_class(env, agent.to_dict(), log_dir=None, device=agent.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=u.device)

    n = u.num_envs
    done = torch.zeros(n, dtype=torch.bool, device=u.device)
    over, lost = done.clone(), done.clone()
    phase = torch.zeros(n, device=u.device)
    height, depth = phase.clone(), phase.clone()
    reset_idx = u._reset_idx

    def record(env_ids):
        """each env's first episode, read just before it is reset"""
        ids = torch.arange(n, device=u.device)[env_ids]
        ids = ids[(u.episode_length_buf[ids] > 0) & ~done[ids]]
        if len(ids):
            c = u.command_manager.get_term("motion")
            over[ids] = (c.at_end & free_mdp._over_box(u, "motion", "contact_forces"))[ids]
            lost[ids] = u.termination_manager.get_term("tracking_lost")[ids]
            phase[ids], height[ids], depth[ids] = c.phase[ids], c.heights[c.segment[ids]], c.box_depth[ids]
            done[ids] = True
        reset_idx(env_ids)

    with torch.inference_mode():
        u.reset()
        u._reset_idx = record
        obs = env.get_observations()
        for _ in range(int(u.max_episode_length) + 5):
            obs, _, _, _ = env.step(policy(obs))
            if done.all():
                break

    def rate(mask):
        return round(100.0 * over[mask].float().mean().item(), 1)

    failed = done & ~over
    result = {
        "task": args.task.split("-")[1], "condition": args.condition, "cutoff": args.cutoff, "episodes": int(done.sum()),
        "over": rate(done),
        "by_height": {f"{h:.2f}": rate(done & ((height - h).abs() < 0.005)) for h in sorted(set(height[done].tolist()))},
        "by_depth": {f"{d:.2f}": rate(done & ((depth - d).abs() < 0.005)) for d in depths},
        # of the failures: how many ended for leaving the clip's path, and how far into the clip
        "failed": int(failed.sum()), "failed_lost": int((failed & lost).sum()),
        "failed_phase_quartiles": [round(v, 2) for v in torch.quantile(
            phase[failed], torch.tensor([0.25, 0.5, 0.75], device=u.device)).tolist()] if failed.any() else [],
    }
    print("RESULT " + json.dumps(result), flush=True)
    env.close()


if __name__ == "__main__":
    main()
    app.close()
