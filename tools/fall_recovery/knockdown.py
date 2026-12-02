"""The get-up policy against a ball. The robot starts fallen; once it has stood for --stand_s, a large bouncy ball (a rigid
body, restitution 0.9) is thrown at its chest from a random direction, it goes over and gets up again. A throw that doesn't
knock it down is followed by a 25% faster one. With --balls N, N balls come at once from about the same direction. The policy runs on (no resets), deterministic, observation noise off,
contact targets from the retrieval planner.

  window:  isaaclab.sh -p tools/fall_recovery/knockdown.py --checkpoint <model.pt> --device cpu
  video:   isaaclab.sh -p tools/fall_recovery/knockdown.py --checkpoint <model.pt> --record out.mp4 --seconds 60 --headless
           [--single_view] [--height 1080]

The video is a 2x2 grid of cameras following the robot (front, side, back, high), or with --single_view one larger
three-quarter view. In the window: status ball above the
robot (red = down, yellow = standing, blue = ball incoming), contact dots (green = retrieved contact now, red = next).
A window runs below real time (~0.4x on a shared desktop); the video plays at real time.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--record", default="", help="write an mp4 here instead of showing a window")
parser.add_argument("--seconds", type=float, default=60.0, help="--record: length")
parser.add_argument("--single_view", action="store_true", help="--record: one camera instead of the 2x2 grid")
parser.add_argument("--height", type=int, default=720, help="--record --single_view: video height (16:9)")
parser.add_argument("--stand_s", type=float, default=2.0, help="standing this long -> throw")
parser.add_argument("--balls", type=int, default=1, help="balls thrown at once, each from its own direction")
parser.add_argument("--spread", type=float, default=40.0, help="deg: the balls' directions around the throw's")
parser.add_argument("--ball_radius", type=float, default=0.4)
parser.add_argument("--ball_mass", type=float, default=10.0)
parser.add_argument("--ball_speed", type=float, default=9.0, help="m/s")
parser.add_argument("--throw_from", type=float, default=4.0, help="m")
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.record:
    args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402
import os  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg  # noqa: E402
from pioneer_humanoid.getup import getup_cfg  # noqa: E402

HIDDEN = (0.0, 0.0, -50.0)
VIEWS = {"front": (2.6, 0.0, 1.0), "side": (0.0, -2.8, 1.0), "back": (-2.4, 1.6, 1.2), "high": (1.6, 1.6, 3.0)}
SINGLE_VIEW = {"view": (3.2, -3.2, 1.6)}


def sphere(r, color):
    return sim_utils.SphereCfg(radius=r, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))


def views():
    return SINGLE_VIEW if args.single_view else VIEWS


def ball_cfg(b):
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Ball_{b}",
        spawn=sim_utils.SphereCfg(
            radius=args.ball_radius,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=args.ball_mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # "max" wins over the ground's "multiply", so it bounces off the floor too
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5, restitution=0.9,
                                                            restitution_combine_mode="max"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.55))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0 + 2.5 * args.ball_radius * b, 3.0, args.ball_radius)))


def make_env():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1, use_fabric=True)
    cfg.observations.policy.enable_corruption = False
    cfg.commands.motion.track_prob = 0.0
    cfg.episode_length_s = 1.0e6
    # nominal motors with the training's safety margin, no actuation delay, no random pushes: the balls are the pushes
    cfg.scene.robot = getup_cfg(delay_steps=(0, 0)).replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.events.push = None
    cfg.events.motors.params.update(strength_range=(1.0, 1.0), bus_voltage_range=(41.0, 41.0), friction=None)
    for b in range(args.balls):
        setattr(cfg.scene, f"ball_{b}", ball_cfg(b))

    if args.record:
        h, w = (args.height, args.height * 16 // 9) if args.single_view else (480, 640)
        for k in views():
            setattr(cfg.scene, f"cam_{k}", CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Cam_{k}", update_period=0.0, height=h, width=w, data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.1, 40.0)),
                offset=CameraCfg.OffsetCfg(convention="world")))
    return gym.make(args.task, cfg=cfg)


def throw(robot, balls, misses):
    """the balls onto the robot's chest, on arcs, from one random direction (each within +-spread/2); returns the speed"""
    dev = robot.device
    speed = args.ball_speed * 1.25 ** misses
    rp = robot.data.root_pos_w[:1]
    heading = torch.rand(1, device=dev) * 2 * math.pi
    for i, ball in enumerate(balls):
        ang = heading + math.radians(args.spread) * (torch.rand(1, device=dev) - 0.5)
        start = rp + args.throw_from * torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        start[:, 2] = 1.4 + (0.15 * i) % 0.9           # spread the launch heights
        target = rp + torch.tensor([0.0, 0.0, 0.25], device=dev)    # above the centre of mass, so it tips over
        T = (target - start)[:, :2].norm(dim=-1) / speed
        v = (target - start) / T[:, None]
        v[:, 2] += 0.5 * 9.81 * T
        spin = torch.cross(v, torch.tensor([[0.0, 0.0, 1.0]], device=dev), dim=-1) * 0.5
        ball.write_root_pose_to_sim(torch.cat([start, torch.tensor([[1.0, 0, 0, 0]], device=dev)], -1))
        ball.write_root_velocity_to_sim(torch.cat([v, spin], -1))
    return speed


def main():
    env = make_env()
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    cmd.class_max = 2
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupRecoverPPORunnerCfg()
    agent_cfg.device = uenv.device
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    robot, dev, dt = uenv.scene["robot"], uenv.device, uenv.step_dt
    balls = [uenv.scene[f"ball_{b}"] for b in range(args.balls)]

    if args.record:
        import cv2
        import imageio
        cams = {k: uenv.scene[f"cam_{k}"] for k in views()}
        writer = imageio.get_writer(args.record, fps=25, codec="libx264", quality=8)
    else:
        dots = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/contacts", markers={
            "now": sphere(0.05, (0.1, 0.9, 0.2)), "next": sphere(0.04, (0.95, 0.15, 0.1))}))
        status = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/status", markers={
            "down": sphere(0.12, (0.95, 0.1, 0.1)), "standing": sphere(0.12, (0.95, 0.8, 0.1)),
            "incoming": sphere(0.12, (0.2, 0.45, 1.0))}))

    stand_t, since_throw, throws, misses = 0.0, 1e9, 0, 0
    was_down, landed_at, rises = True, None, []
    cam = None
    steps = int(args.seconds / dt) if args.record else None
    with torch.inference_mode():
        obs = env.get_observations()
        step = 0
        while app.is_running() and (steps is None or step < steps):
            t0 = time.time()
            obs, _, _, _ = env.step(policy(obs))
            step += 1
            t = step * dt
            z = float(robot.data.root_pos_w[0, 2])
            standing = z > 0.74 and float(-robot.data.projected_gravity_b[0, 2]) > 0.9
            down = z < 0.45
            since_throw += dt
            if down and not was_down:
                # landed after a hit: the goal becomes where it fell, the contact retrieval starts afresh
                cmd.origin_xy[0] = robot.data.root_pos_w[0, :2]
                cmd._retrieve(torch.tensor([0], device=dev),
                              cmd._features(robot.data.joint_pos[:1], robot.data.root_quat_w[:1], robot.data.root_pos_w[:1, 2]),
                              fresh=True)
                landed_at, misses = t, 0
            was_down = down
            if standing and stand_t == 0 and landed_at is not None:
                rises.append(t - landed_at)
                landed_at = None
                print(f"[knock] up again {rises[-1]:.1f} s after landing (knock-down {len(rises)}, mean "
                      f"{sum(rises) / len(rises):.1f} s)", flush=True)
            stand_t = stand_t + dt if standing else 0.0
            if stand_t >= args.stand_s and since_throw > 1.5:
                speed = throw(robot, balls, misses)
                stand_t, since_throw = 0.0, 0.0
                throws, misses = throws + 1, misses + 1
                print(f"[knock] throw {throws}: {args.balls} ball(s) at {speed:.1f} m/s", flush=True)

            p = robot.data.root_pos_w[0]
            cam = p.clone() if cam is None else cam + 0.08 * (p - cam)     # smoothed, so a hit doesn't whip the view
            look = cam * torch.tensor([1.0, 1.0, 0.0], device=dev) + torch.tensor([0.0, 0.0, 0.5], device=dev)
            if args.record:
                for k, c in cams.items():
                    c.set_world_poses_from_view((look + torch.tensor(views()[k], device=dev))[None], look[None])
                if step % 2 == 0:                                            # 25 fps
                    tiles = []
                    for k, c in cams.items():
                        img = c.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy()
                        if not args.single_view:
                            cv2.putText(img, k, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        tiles.append(img)
                    grid = tiles[0] if args.single_view else np.concatenate(
                        [np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
                    cv2.putText(grid, f"t={t:5.1f}s  base height {z:.2f} m  throws {throws}  get-ups {len(rises)}",
                                (10, grid.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                    writer.append_data(grid)
                continue
            tgt, ok = cmd.ref_target
            now = cmd.lib.contact[cmd.ret_frame]
            hid = torch.tensor(HIDDEN, device=dev)
            P = torch.cat([torch.where((ok & now)[..., None], tgt, hid), torch.where((ok & ~now)[..., None], tgt, hid)], 1)
            K = torch.cat([torch.zeros_like(ok, dtype=torch.long), torch.ones_like(ok, dtype=torch.long)], 1)
            P = torch.where(P[..., 2:3] > -1, P + torch.tensor([0, 0, 0.02], device=dev), P)
            dots.visualize(translations=P.reshape(-1, 3), marker_indices=K.reshape(-1))
            kind = 2 if since_throw < 0.6 else (1 if standing else 0)
            above = p.clone()
            above[2] = 1.8
            status.visualize(translations=above[None], marker_indices=torch.tensor([kind], device=dev))
            uenv.sim.set_camera_view(eye=tuple((look + torch.tensor([-3.0, -3.0, 1.5], device=dev)).tolist()),
                                     target=tuple(look.tolist()))
            lag = dt - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
    if args.record:
        writer.close()
        print(f"[knock] {args.seconds:g} s, {throws} throws, {len(rises)} get-ups -> {args.record}", flush=True)
        os._exit(0)                  # app.close() can hang for minutes holding the GPU; the video is written


if __name__ == "__main__":
    main()
    app.close()
