"""Make a pool of fallen states for stage 3 (getting up from arbitrary falls): knock the standing robot over in
simulation, let it come to rest, keep where it ended up.

Each env starts standing (a slight crouch) at a random heading, then, per env at random:
  push    a 2-4 m/s horizontal shove (and a spin) while the motors weakly hold the standing pose
  limp    motors off: it collapses
  random  random joint targets, re-drawn every 0.2-0.5 s, with random gains: it flails over
for FALL_S, then settles with weak motors (random relaxed targets) for SETTLE_S. Kept: envs at rest (slow) and down
(base below KEEP_BELOW m). Labelled from gravity in the base frame (+x chest, +z up the spine):
  face_down (chest to the floor), face_up, side, low_upright (sitting / kneeling / crouched), other.

    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/make_fall_pool.py --headless --device cpu --num_envs 256 --rounds 20
Out: outputs/fall_recovery/fall_pool.npz: root_pos (N,3) (xy zeroed), root_quat_wxyz (N,4), joint_pos (N,J),
joint_names, label (N,) str, scenario (N,) str, base_z (N,).
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--rounds", type=int, default=20)
parser.add_argument("--out", default=os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "fall_pool.npz"))
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup import getup_cfg  # noqa: E402

DT, FALL_S, SETTLE_S = 0.005, 3.0, 1.5
KEEP_BELOW, REST_SPEED = 0.6, 0.15
STAND = {"Hip_F": 0.25, "Knee": -0.5, "Ankle_P": -0.25}
SCENARIOS = ("push", "limp", "random")


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane",
                                 physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8))
    robot: ArticulationCfg = getup_cfg(effort_scale=2.0, unlock_hip=True, gains="train").replace(prim_path="{ENV_REGEX_NS}/Robot")


def label(g_b, z):
    """gravity in the base frame -> pose class (vectorised)"""
    out = np.full(len(z), "other", dtype=object)
    out[g_b[:, 0] > 0.7] = "face_down"
    out[g_b[:, 0] < -0.7] = "face_up"
    out[np.abs(g_b[:, 1]) > 0.7] = "side"
    out[(g_b[:, 2] < -0.7) & (z < KEEP_BELOW)] = "low_upright"
    return out


def main():
    torch.manual_seed(args.seed)
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    scene = InteractiveScene(SceneCfg(num_envs=args.num_envs, env_spacing=3.0))
    sim.reset()
    robot = scene["robot"]
    n, dev = args.num_envs, sim.device
    jn = robot.joint_names
    J = len(jn)
    stand = torch.zeros(J, device=dev)
    for i, name in enumerate(jn):
        for k, v in STAND.items():
            if name.startswith(k + "_"):
                stand[i] = v
    lim = robot.data.soft_joint_pos_limits[0]
    kp0, kd0 = robot.data.joint_stiffness.clone(), robot.data.joint_damping.clone()
    keep = {k: [] for k in ("root_pos", "root_quat_wxyz", "joint_pos", "label", "scenario", "base_z")}
    for r in range(args.rounds):
        # standing, random heading
        root = robot.data.default_root_state.clone()
        root[:, :3] = scene.env_origins + torch.tensor([0.0, 0.0, 0.86], device=dev)
        yaw = torch.rand(n, device=dev) * 2 * np.pi
        root[:, 3:7] = math_utils.quat_from_euler_xyz(torch.zeros(n, device=dev), torch.zeros(n, device=dev), yaw)
        root[:, 7:] = 0.0
        scen = torch.randint(0, len(SCENARIOS), (n,), device=dev)
        push = scen == 0
        speed = 2.0 + 2.0 * torch.rand(n, device=dev)
        ang = torch.rand(n, device=dev) * 2 * np.pi
        root[push, 7] = (speed * torch.cos(ang))[push]
        root[push, 8] = (speed * torch.sin(ang))[push]
        root[push, 10:13] = (torch.rand(int(push.sum()), 3, device=dev) - 0.5) * 4.0
        robot.write_root_state_to_sim(root)
        robot.write_joint_state_to_sim(stand.expand(n, J).clone(), torch.zeros(n, J, device=dev))
        # motor strength per scenario: pushed = weak hold, limp = almost off, random = anything in between
        gscale = torch.where(push, 0.3, torch.where(scen == 1, 0.02, 0.2 + 0.8 * torch.rand(n, device=dev)))
        robot.write_joint_stiffness_to_sim(kp0 * gscale[:, None])
        robot.write_joint_damping_to_sim(kd0 * gscale[:, None].clamp(min=0.2))
        target = stand.expand(n, J).clone()
        next_draw = torch.zeros(n, device=dev)
        fall_steps, total_steps = int(FALL_S / DT), int((FALL_S + SETTLE_S) / DT)
        for step in range(total_steps):
            t = step * DT
            if step < fall_steps:
                draw = (scen == 2) & (t >= next_draw)
                if draw.any():
                    u = torch.rand(int(draw.sum()), J, device=dev)
                    target[draw] = lim[:, 0] + u * (lim[:, 1] - lim[:, 0])
                    next_draw[draw] = t + 0.2 + 0.3 * torch.rand(int(draw.sum()), device=dev)
            elif step == fall_steps:
                # settle: weak motors toward a random relaxed pose near where each robot is
                target = robot.data.joint_pos + 0.3 * (torch.rand(n, J, device=dev) - 0.5)
                robot.write_joint_stiffness_to_sim(kp0 * 0.1)
                robot.write_joint_damping_to_sim(kd0 * 0.5)
            robot.set_joint_position_target(torch.minimum(torch.maximum(target, lim[:, 0]), lim[:, 1]))
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(DT)
        z = robot.data.root_pos_w[:, 2]
        rest = (robot.data.root_lin_vel_w.norm(dim=-1) < REST_SPEED) & (robot.data.joint_vel.abs().amax(-1) < 1.0)
        ok = (rest & (z < KEEP_BELOW)).cpu().numpy()
        g_b = robot.data.projected_gravity_b.cpu().numpy()
        pos = (robot.data.root_pos_w - scene.env_origins).cpu().numpy()
        pos[:, :2] = 0.0
        lab = label(g_b, z.cpu().numpy())
        keep["root_pos"].append(pos[ok])
        keep["root_quat_wxyz"].append(robot.data.root_quat_w.cpu().numpy()[ok])
        keep["joint_pos"].append(robot.data.joint_pos.cpu().numpy()[ok])
        keep["label"].append(lab[ok])
        keep["scenario"].append(np.array(SCENARIOS, dtype=object)[scen.cpu().numpy()][ok])
        keep["base_z"].append(z.cpu().numpy()[ok])
        tot = sum(len(x) for x in keep["label"])
        labs, cnt = np.unique(np.concatenate(keep["label"]), return_counts=True)
        print(f"[fall_pool] round {r + 1}/{args.rounds}: kept {ok.sum()}/{n} (total {tot}) "
              + ", ".join(f"{a} {b}" for a, b in zip(labs, cnt)), flush=True)
        if not app.is_running():
            break
    out = {k: np.concatenate(v) for k, v in keep.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, joint_names=np.array(jn), **{k: (v.astype(str) if v.dtype == object else v) for k, v in out.items()})
    print(f"[fall_pool] wrote {len(out['label'])} states -> {os.path.abspath(args.out)}", flush=True)


if __name__ == "__main__":
    main()
    app.close()
