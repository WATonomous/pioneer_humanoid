"""Knock-down loop for the stage-3 get-up policy (GUI). The robot starts fallen; whenever it has stood for --stand_s, a
comically large bouncy ball (a real rigid body: --ball_radius, --ball_mass, restitution 0.9) is thrown at its chest from a
random direction; it goes over and has to get up again. A throw that doesn't knock it down is followed by a faster one.
No episode resets: the policy runs on, deterministic, observation noise off, contact targets from the retrieval planner.

Status ball above each robot: red = down / getting up, yellow = standing (counting --stand_s), blue = ball incoming.
Contact dots: green = retrieved contact now, red = retrieved next contact (what the policy is given).

    isaaclab.sh -p tools/fall_recovery/knockdown_viewer.py --checkpoint <model.pt> --device cpu [--num_envs 1] [--ball_speed 9]

One robot runs faster on the CPU than through the GPU pipeline; it still runs below real time (~0.4x on the shared
desktop with the GUI: the per-step cost is the Isaac Lab managers and the viewport, not the policy). Logs the actual speed.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--stand_s", type=float, default=2.0, help="standing this long -> throw")
parser.add_argument("--ball_radius", type=float, default=0.4)
parser.add_argument("--ball_mass", type=float, default=10.0)
parser.add_argument("--ball_speed", type=float, default=9.0, help="throw speed (m/s); +25%% after each throw it shrugs off")
parser.add_argument("--throw_from", type=float, default=4.0, help="throw distance (m)")
parser.add_argument("--render_every", type=int, default=1, help="draw a frame every this many policy steps (50 Hz)")
parser.add_argument("--task", default="Isaac-Getup-Recover-PioneerHumanoid-v0")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import math  # noqa: E402
import time  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg  # noqa: E402

HIDDEN = (0.0, 0.0, -50.0)


def sphere(r, color):
    return sim_utils.SphereCfg(radius=r, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))


def main():
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.commands.motion.track_prob = 0.0
    env_cfg.episode_length_s = 1.0e6                 # never time out: the knock-downs are the episodes
    env_cfg.scene.env_spacing = 4.0
    # plain (implicit) PD motors, same gains and limits: the delayed-actuator model is half the per-step cost and only there
    # for training's 0-20 ms delay randomisation (zero delay is within what the policy was trained on)
    from pioneer_humanoid.getup import getup_cfg
    env_cfg.scene.robot = getup_cfg(effort_scale=2.0, unlock_hip=True, gains="train", soft_limit_factor=0.9,
                                    delay_steps=None, stand_default=True).replace(prim_path="{ENV_REGEX_NS}/Robot")
    env_cfg.sim.render_interval = env_cfg.decimation * args.render_every   # rendering is most of a step's cost
    from isaaclab.assets import RigidObjectCfg
    env_cfg.scene.ball = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=args.ball_radius,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=args.ball_mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # "max" wins over the ground's "multiply", so it bounces off the floor too
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5, restitution=0.9,
                                                            restitution_combine_mode="max"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.55))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(3.0, 3.0, args.ball_radius)))
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    cmd = uenv.command_manager.get_term("motion")
    cmd.class_max = 2
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent_cfg = GetupRecoverPPORunnerCfg()
    agent_cfg.device = uenv.device                    # (one robot: --device cpu can beat the GPU pipeline)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=uenv.device)
    robot = uenv.scene["robot"]
    ball = uenv.scene["ball"]
    dev, n = uenv.device, args.num_envs
    dt = uenv.step_dt

    dots = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/contacts", markers={
        "now": sphere(0.05, (0.1, 0.9, 0.2)), "next": sphere(0.04, (0.95, 0.15, 0.1))}))
    status = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/status", markers={
        "down": sphere(0.12, (0.95, 0.1, 0.1)), "standing": sphere(0.12, (0.95, 0.8, 0.1)), "incoming": sphere(0.12, (0.2, 0.45, 1.0))}))
    o = uenv.scene.env_origins
    c = o.mean(0).cpu().numpy()
    uenv.sim.set_camera_view(eye=(c[0] - 3.5, c[1] - 3.5, 2.2), target=(c[0], c[1], 0.4))

    stand_t = torch.zeros(n, device=dev)
    since_throw = torch.full((n,), 1e9, device=dev)
    pushes = torch.zeros(n, dtype=torch.long, device=dev)
    misses = torch.zeros(n, device=dev)            # throws in a row it shrugged off
    down_since = torch.zeros(n, device=dev)
    was_down = torch.ones(n, dtype=torch.bool, device=dev)
    counted = torch.ones(n, dtype=torch.bool, device=dev)     # this knock-down's get-up already logged
    log = []
    with torch.inference_mode():
        obs = env.get_observations()
        step = 0
        wall = time.time()
        while app.is_running():
            t0 = time.time()
            obs, _, _, _ = env.step(policy(obs))
            step += 1
            z = robot.data.root_pos_w[:, 2]
            upright = -robot.data.projected_gravity_b[:, 2] > 0.9
            standing = (z > 0.74) & upright
            down = z < 0.45
            since_throw += dt
            # landed after a hit: the goal becomes where it fell (as at the start of a fall episode), fresh contact retrieval
            landed = down & ~was_down
            if landed.any():
                ids = torch.nonzero(landed).squeeze(-1)
                cmd.origin_xy[ids] = robot.data.root_pos_w[ids, :2]
                if getattr(cmd.cfg, "retrieve_contacts", False):
                    cmd._retrieve(ids, cmd._features(robot.data.joint_pos[ids], robot.data.root_quat_w[ids], z[ids]), fresh=True)
                down_since[ids] = step * dt
                counted[ids] = False
                misses[ids] = 0.0
            was_down = down
            newly_up = standing & (stand_t == 0)
            for i in torch.nonzero(newly_up & (pushes > 0) & ~counted).squeeze(-1).tolist():
                counted[i] = True
                r = step * dt - float(down_since[i])
                log.append(r)
                print(f"[knock] robot {i}: up again {r:.1f} s after landing (knock-down #{int(pushes[i])}); "
                      f"mean so far {sum(log) / len(log):.1f} s over {len(log)}", flush=True)
            stand_t = torch.where(standing, stand_t + dt, torch.zeros_like(stand_t))
            # throw: stood long enough (after a throw it shrugged off, it has to stand --stand_s again, and the next is faster)
            throw = (stand_t >= args.stand_s) & (since_throw > 1.5)
            if throw.any():
                ids = torch.nonzero(throw).squeeze(-1)
                k = len(ids)
                ang = torch.rand(k, device=dev) * 2 * math.pi
                d = torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)     # from the robot to the thrower
                rp = robot.data.root_pos_w[ids]
                start = rp + args.throw_from * d
                start[:, 2] = 1.4
                target = rp.clone()
                target[:, 2] += 0.25                       # the chest: above the centre of mass, so it tips over
                sp = args.ball_speed * (1.25 ** misses[ids])
                T = (target - start)[:, :2].norm(dim=-1) / sp
                v = (target - start) / T[:, None]
                v[:, 2] += 0.5 * 9.81 * T                  # an arc: gravity brings it down onto the chest
                pose = torch.cat([start, torch.tensor([1.0, 0, 0, 0], device=dev).expand(k, 4)], -1)
                spin = torch.cross(v, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(k, 3), dim=-1) * 0.5  # for show
                ball.write_root_pose_to_sim(pose, env_ids=ids)
                ball.write_root_velocity_to_sim(torch.cat([v, spin], -1), env_ids=ids)
                since_throw[ids] = 0.0
                stand_t[ids] = 0.0
                pushes[ids] += 1
                misses[ids] += 1.0                         # cleared when it lands
                for i, s_ in zip(ids.tolist(), sp.tolist()):
                    print(f"[knock] robot {i}: ball #{int(pushes[i])} thrown at {s_:.1f} m/s", flush=True)
            # markers
            tgt, ok = cmd.ref_target
            now = cmd.lib.contact[cmd.ret_frame] if hasattr(cmd, "ret_frame") else torch.zeros_like(ok)
            hid = torch.tensor(HIDDEN, device=dev)
            P = torch.cat([torch.where((ok & now)[..., None], tgt, hid), torch.where((ok & ~now)[..., None], tgt, hid)], 1)
            K = torch.cat([torch.zeros_like(ok, dtype=torch.long), torch.ones_like(ok, dtype=torch.long)], 1)
            P = torch.where(P[..., 2:3] > -1, P + torch.tensor([0, 0, 0.02], device=dev), P)
            dots.visualize(translations=P.reshape(-1, 3), marker_indices=K.reshape(-1))
            kind = torch.where(since_throw < 0.6, 2, torch.where(standing, 1, 0))
            sp_pos = robot.data.root_pos_w.clone()
            sp_pos[:, 2] = 1.8
            status.visualize(translations=sp_pos, marker_indices=kind)
            # camera follows robot 0 (smoothed, so a hit doesn't whip the view)
            p = robot.data.root_pos_w[0].cpu()
            cam = p if step == 1 else cam + 0.08 * (p - cam)
            uenv.sim.set_camera_view(eye=(float(cam[0]) - 3.0, float(cam[1]) - 3.0, 2.0),
                                     target=(float(cam[0]), float(cam[1]), 0.45))
            lag = dt - (time.time() - t0)
            if lag > 0:
                time.sleep(lag)
            if step % 250 == 0:                     # how close to real time (1.0 = real time)
                now_w = time.time()
                if step > 250:
                    print(f"[knock] speed {250 * dt / (now_w - wall):.2f}x real time", flush=True)
                wall = now_w


if __name__ == "__main__":
    main()
    app.close()
