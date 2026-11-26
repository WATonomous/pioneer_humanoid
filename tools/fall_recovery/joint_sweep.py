"""Hang the fall-recovery humanoid (pioneer_humanoid.getup) from a fixed base and sweep every free joint through its range, one
left/right pair at a time: 0 -> lower -> upper -> 0. Watch it in the viewer; at the end it prints, per joint, the limits
PhysX actually has and the range the joint actually reached (the check that the URDF edits made it through import).

    # inside the Isaac container, from the repo (worktree) root
    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/joint_sweep.py [--effort_scale 2] [--urdf_hip] [--loops 1]
    add --headless to only get the table
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--effort_scale", type=float, default=2.0)
parser.add_argument("--urdf_hip", action="store_true", help="keep the URDF's hip ranges (default: unlocked)")
parser.add_argument("--speed", type=float, default=1.0, help="sweep speed, rad/s (capped by each joint's velocity limit)")
parser.add_argument("--loops", type=int, default=1, help="sweeps before printing the table; 0 = loop until closed")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup import getup_cfg  # noqa: E402

DT = 0.005


def main():
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    sim.set_camera_view(eye=(2.4, 1.8, 1.6), target=(0.0, 0.0, 0.85))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
    cfg = getup_cfg(effort_scale=args.effort_scale, unlock_hip=not args.urdf_hip, fix_base=True)
    robot = Articulation(cfg.replace(prim_path="/World/Robot"))
    sim.reset()
    sim.set_camera_view(eye=(2.4, 1.8, 1.6), target=(0.0, 0.0, 0.85))   # (again: the viewport exists only now)

    names = robot.joint_names
    lim = robot.data.joint_pos_limits[0].clone()          # (J, 2), as imported
    vmax = robot.data.joint_vel_limits[0].clone()
    # pair each l_/_L joint with its r_/_R twin; unpaired joints (waist, neck) alone
    def twin(n):
        if n.startswith("l_"):
            return "r_" + n[2:]
        if n.endswith("_L"):
            return n[:-2] + "_R"
        return None
    groups, seen = [], set()
    order = sorted(range(len(names)), key=lambda i: (0 if names[i].startswith(("Hip", "Knee", "Ankle")) else 1, i))
    for i in order:
        if names[i] in seen:
            continue
        t = twin(names[i])
        g = [i] + ([names.index(t)] if t in names else [])
        groups.append(g)
        seen.update(names[j] for j in g)
    reached = torch.stack([torch.full((len(names),), math.inf), torch.full((len(names),), -math.inf)], 1)
    print(f"[sweep] {len(names)} free joints, {len(groups)} groups, effort x{args.effort_scale}, "
          f"hip {'URDF' if args.urdf_hip else 'unlocked'}", flush=True)

    loop = 0
    while app.is_running() and (args.loops == 0 or loop < args.loops):
        for g in groups:
            label = " + ".join(names[j] for j in g)
            lo, hi = lim[g[0], 0].item(), lim[g[0], 1].item()
            print(f"[sweep] {label:34s} {math.degrees(lo):7.1f} .. {math.degrees(hi):6.1f} deg", flush=True)
            speed = min(args.speed, vmax[g[0]].item() * 0.8)
            for a, b in ((0.0, lo), (lo, hi), (hi, 0.0)):
                steps = max(int(abs(b - a) / speed / DT), 20)
                for k in range(steps + 1):
                    s = 0.5 - 0.5 * math.cos(math.pi * k / steps)
                    tgt = torch.zeros(1, len(names), device=sim.device)
                    for j in g:
                        tgt[0, j] = a + (b - a) * s
                    robot.set_joint_position_target(tgt)
                    robot.write_data_to_sim()
                    sim.step()
                    robot.update(DT)
                    q = robot.data.joint_pos[0].cpu()
                    reached[:, 0] = torch.minimum(reached[:, 0], q)
                    reached[:, 1] = torch.maximum(reached[:, 1], q)
                    if not app.is_running():
                        return names, lim, reached
                for _ in range(int(0.3 / DT)):              # dwell at each end
                    sim.step()
                    robot.update(DT)
        loop += 1
    return names, lim, reached


if __name__ == "__main__":
    names, lim, reached = main()
    print("\n[sweep] joint                limits (deg)          reached (deg)        ok", flush=True)
    for i, n in enumerate(names):
        lo, hi = (math.degrees(v) for v in lim[i].tolist())
        rlo, rhi = (math.degrees(v) for v in reached[i].tolist())
        ok = abs(rlo - lo) < 3 and abs(rhi - hi) < 3
        print(f"[sweep] {n:20s} {lo:7.1f} .. {hi:6.1f}     {rlo:7.1f} .. {rhi:6.1f}     {'ok' if ok else 'SHORT'}", flush=True)
    app.close()
