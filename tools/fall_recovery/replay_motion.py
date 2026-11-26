"""Play retargeted get-up references (tools/retarget/postprocess.py output) on the fall-recovery humanoid in Isaac Sim,
kinematically (root and joints written every frame, no physics acting), with contact markers:
  green  contacts active now (each contact group's lowest point on the floor)
  red    each group's next contact onset within the 1.5 s horizon (what the tracker gets as its contact targets)

--physics adds a second robot under real physics: gravity, floor contacts, its motors (stiff PD, effort_scale x the URDF
torque) chasing the reference joint angles each step, nothing driving its root: no policy. The baseline a tracking
policy has to beat. It is put back on the reference every --reset_every s; the reference puppet stands 1.5 m to its
side and the markers stay where the reference touches (where the physics robot should).

    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/replay_motion.py [--clip fallAndGetUp1_subject1] [--speed 1]
           [--start 0] [--physics] [--device cpu]     (all clips in --dir in turn, looping, until the window is closed)
"""
import argparse
import glob
import math
import os
import sys
import time

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--dir", default=os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "motions", "lafan1_getup_ref"))
parser.add_argument("--clip", default="", help="substring of the clip name(s) to play")
parser.add_argument("--speed", type=float, default=1.0)
parser.add_argument("--start", type=float, default=0.0, help="start time in the first clip (s)")
parser.add_argument("--horizon", type=float, default=1.5, help="next-contact lookahead (s)")
parser.add_argument("--physics", action="store_true", help="also a physics robot, PD motors chasing the reference (no policy)")
parser.add_argument("--reset_every", type=float, default=4.0, help="--physics: put the physics robot back on the reference (s)")
parser.add_argument("--effort_scale", type=float, default=2.0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402

sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup import getup_cfg  # noqa: E402

HIDDEN = (0.0, 0.0, -50.0)
PHYSICS_SUBSTEPS = 4      # --physics: 200 Hz physics under the 50 Hz reference
REF_OFFSET_Y = 1.5        # --physics: the reference puppet stands this far to the side (m)


def next_contacts(contact, pos, horizon_steps):
    """per step and group: the position of the next contact onset within the horizon (NaN if none)"""
    T, B = contact.shape
    out = np.full((T, B, 3), np.nan)
    for b in range(B):
        onsets = np.where(contact[1:, b] & ~contact[:-1, b])[0] + 1
        j = 0
        for t in range(T):
            while j < len(onsets) and onsets[j] <= t:
                j += 1
            if j < len(onsets) and onsets[j] - t <= horizon_steps:
                out[t, b] = pos[onsets[j], b]
    return out


def main():
    clips = sorted(f for f in glob.glob(os.path.join(args.dir, "*.npz")) if args.clip in os.path.basename(f))
    if not clips:
        raise SystemExit(f"no clips matching '{args.clip}' in {args.dir}")
    sub = PHYSICS_SUBSTEPS if args.physics else 1
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.02 / sub, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
    cfg = getup_cfg(effort_scale=args.effort_scale)
    # the reference puppet: no gravity and no collisions (a ghost: written every step anyway, and in --physics the
    # physics robot drifts and would otherwise bump into it); beside the physics robot in --physics
    ref = Articulation(cfg.replace(prim_path="/World/Reference", spawn=cfg.spawn.replace(
        rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True),
        collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))))
    phys = Articulation(cfg.replace(prim_path="/World/Physics")) if args.physics else None
    markers = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/contacts", markers={
        "now": sim_utils.SphereCfg(radius=0.045, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.2))),
        "next": sim_utils.SphereCfg(radius=0.035, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.15, 0.1))),
    }))
    sim.reset()
    dev = sim.device
    offset = torch.tensor([0.0, REF_OFFSET_Y if args.physics else 0.0, 0.0], device=dev)
    print(f"[replay] {len(clips)} clips; green = contact now, red = next contact within {args.horizon} s"
          + (f"; PHYSICS: left robot = PD motors chasing the reference (x{args.effort_scale:g} torque, no policy), "
             f"right = the reference, reset onto it every {args.reset_every:g} s" if args.physics else ""), flush=True)
    first = True
    while app.is_running():
        for path in clips:
            z = np.load(path)
            names = list(z["joint_names"])
            idx = [names.index(n) for n in ref.joint_names]             # reference columns in Isaac joint order
            fps = float(z["fps"])
            T, B = z["contact"].shape
            nxt = next_contacts(z["contact"], z["contact_pos_w"], int(args.horizon * fps))
            q = torch.tensor(z["dof_pos"][:, idx], dtype=torch.float, device=dev)
            dq = torch.tensor(z["dof_vel"][:, idx], dtype=torch.float, device=dev)
            root = torch.tensor(np.concatenate([z["root_pos"], z["root_quat_wxyz"], z["root_lin_vel_w"], z["root_ang_vel_w"]], 1),
                                dtype=torch.float, device=dev)
            groups = list(z["contact_bodies"])
            clip = os.path.splitext(os.path.basename(path))[0]
            print(f"[replay] {clip}: {T / fps:.0f} s, contact groups {groups}", flush=True)
            t0 = int(args.start * fps) if first else 0
            first = False
            wall = time.time()
            last_reset = None
            for t in range(t0, T):
                if not app.is_running():
                    return
                ref_root = root[t:t + 1].clone()
                ref_root[:, :3] += offset
                if phys is not None and (last_reset is None or (t - last_reset) / fps >= args.reset_every):
                    phys.write_root_state_to_sim(root[t:t + 1])
                    phys.write_joint_state_to_sim(q[t:t + 1], dq[t:t + 1])
                    phys.reset()
                    last_reset = t
                for k in range(sub):
                    ref.write_root_state_to_sim(ref_root)
                    ref.write_joint_state_to_sim(q[t:t + 1], dq[t:t + 1])
                    if phys is None:
                        sim.forward()
                        sim.render()
                    else:
                        phys.set_joint_position_target(q[t:t + 1])
                        phys.set_joint_velocity_target(dq[t:t + 1])
                        phys.write_data_to_sim()
                        sim.step(render=k == sub - 1)
                        phys.update(sim.get_physics_dt())
                    ref.update(0.02 / sub)
                pts, kinds = [], []
                for b in range(B):
                    on = bool(z["contact"][t, b])
                    pts.append(z["contact_pos_w"][t, b] if on else HIDDEN)
                    kinds.append(0)
                    pts.append(nxt[t, b] if not on and not np.isnan(nxt[t, b, 0]) else HIDDEN)
                    kinds.append(1)
                pts = np.array(pts)
                pts[:, 2] = np.where(pts[:, 2] > -1, pts[:, 2] + 0.02, pts[:, 2])   # just above the floor
                markers.visualize(translations=torch.tensor(pts, dtype=torch.float, device=dev),
                                  marker_indices=torch.tensor(kinds, device=dev))
                if t % 10 == 0:
                    p = z["root_pos"][t] + offset.cpu().numpy() / 2
                    sim.set_camera_view(eye=(p[0] + 3.2, p[1] - 3.2, 2.0), target=(p[0], p[1], 0.45))
                if t % 50 == 0:
                    now = [g for g, c in zip(groups, z["contact"][t]) if c]
                    line = f"[replay] {clip} t={t / fps:6.1f}s  ref base z {z['root_pos'][t, 2]:.2f}"
                    if phys is not None:
                        pz = phys.data.root_pos_w[0].cpu().numpy()
                        err = np.linalg.norm(pz - z["root_pos"][t])
                        jerr = (phys.data.joint_pos[0] - q[t]).abs().mean().item()
                        line += (f"  physics base z {pz[2]:.2f}  root error {err:.2f} m  mean joint error "
                                 f"{math.degrees(jerr):4.1f} deg  ({(t - last_reset) / fps:.1f} s since reset)")
                    print(line + f"  contacts {now}", flush=True)
                lag = (t - t0 + 1) / (fps * args.speed) - (time.time() - wall)
                if lag > 0:
                    time.sleep(lag)


if __name__ == "__main__":
    main()
    app.close()
