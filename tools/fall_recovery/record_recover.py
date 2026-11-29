"""Record the stage-3 get-up policy: one robot, several takes (fall types), each filmed from several cameras at the same time
and written as one 2x2 mp4 (front, side, back, high), with the fall type, time and base height as text.

  isaaclab.sh -p tools/fall_recovery/record_recover.py --checkpoint <model.pt> --out <dir> --headless --enable_cameras \
        [--takes face_up,face_down,side,easy --per_take 2 --seconds 9]

The policy runs deterministically (the actor's mean), observation noise off, no reference: what it does after a real fall.
Fall types: easy / medium / hard (the training classes), or a fall-pool label (face_up, face_down, side, low_upright, other).
"""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--takes", default="face_up,face_down,side,easy,medium")
parser.add_argument("--per_take", type=int, default=2)
parser.add_argument("--seconds", type=float, default=9.0)
parser.add_argument("--width", type=int, default=640)
parser.add_argument("--height", type=int, default=480)
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupTrackPPORunnerCfg  # noqa: E402

# camera eyes relative to where the robot falls (the env origin), looking at the point (0, 0, 0.5)
VIEWS = {"front": (2.6, 0.0, 1.0), "side": (0.0, -2.8, 1.0), "back": (-2.4, 1.6, 1.2), "high": (1.6, 1.6, 3.0)}
NAMES = list(VIEWS)


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, use_fabric=True)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.motion.track_prob = 0.0
    env_cfg.commands.motion.force_label = args.takes.split(",")[0]
    env_cfg.episode_length_s = args.seconds + 5.0
    for k in NAMES:
        setattr(env_cfg.scene, f"cam_{k}", CameraCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Cam_{k}", update_period=0.0, height=args.height, width=args.width, data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.1, 40.0)),
            offset=CameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.0), rot=(1.0, 0.0, 0.0, 0.0), convention="world")))
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    cmd.class_max = 2
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupTrackPPORunnerCfg()
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    os.makedirs(args.out, exist_ok=True)
    cams = {k: uenv.scene[f"cam_{k}"] for k in NAMES}
    org = uenv.scene.env_origins[0]
    for k, c in cams.items():
        eye = org + torch.tensor(VIEWS[k], device=uenv.device)
        c.set_world_poses_from_view(eye[None], (org + torch.tensor([0.0, 0.0, 0.5], device=uenv.device))[None])
    steps = int(args.seconds / uenv.step_dt)
    summary = []
    for take in args.takes.split(","):
        for rep in range(args.per_take):
            cmd.cfg.force_label = take
            with torch.inference_mode():       # (the buffers were made in inference mode)
                env.reset()
                obs = env.get_observations()
            frames, up_t, h = [], None, []
            for t in range(steps):
                with torch.inference_mode():
                    obs, _, dones, _ = env.step(policy(obs))
                if bool(dones[0]):
                    break
                z = float(uenv.scene["robot"].data.root_pos_w[0, 2])
                h.append(z)
                if t % 2 == 0:                       # 25 fps
                    tiles = []
                    for k in NAMES:
                        img = cams[k].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy()
                        cv2.putText(img, k, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        tiles.append(img)
                    grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
                    cv2.putText(grid, f"{take}  take {rep + 1}   t={t * uenv.step_dt:4.1f}s   base height {z:.2f} m", (10, grid.shape[0] - 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    frames.append(grid)
            up = next((i for i, z in enumerate(h) if z > 0.74), None)
            stayed = up is not None and all(z > 0.7 for z in h[up:])
            path = os.path.join(args.out, f"getup_{take}_{rep + 1}.mp4")
            imageio.mimsave(path, frames, fps=25, codec="libx264", quality=8)
            msg = (f"{take} #{rep + 1}: " + (f"stood (base > 0.74 m) at {up * uenv.step_dt:.1f} s, stayed up: {stayed}" if up is not None else "never stood")
                   + f"; min height {min(h):.2f}, final {h[-1]:.2f} -> {path}")
            summary.append(msg)
            print("[record] " + msg, flush=True)
    print("[record] done", flush=True)


if __name__ == "__main__":
    main()
    app.close()
