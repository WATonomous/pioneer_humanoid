"""Play the cut get-ups (tools/retarget/cut_getups.py output) in Isaac Sim: 10 robots at once on a grid, each replaying a
different get-up (kinematically, root and joints written every frame), then moving on to the next get-up in the list.
Every robot holds the first frame and the last frame for --hold s so start and end are obvious, and carries
  a status ball above its head: RED = start (held lying), YELLOW = moving, GREEN = end (standing, held);
  a progress bar beside it (12 dots, filling up);
  contact dots: green = contact active now (each contact group's lowest point), red = next contact onset within 1.5 s
  (what the tracker gets as its contact targets).

    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/replay_getups.py [--n 10] [--speed 0.6] [--hold 1.5] [--device cpu]
"""
import argparse
import glob
import os
import sys
import time

from isaaclab.app import AppLauncher

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--dir", default=os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "motions", "lafan1_getups"))
parser.add_argument("--n", type=int, default=10, help="robots (a grid, 5 per row)")
parser.add_argument("--speed", type=float, default=1.0, help="playback speed (1 = real time, by the wall clock)")
parser.add_argument("--hold", type=float, default=1.5, help="seconds held on the first and the last frame")
parser.add_argument("--horizon", type=float, default=1.5)
parser.add_argument("--seed", type=int, default=0)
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
BAR_DOTS = 12
SPACING_X, SPACING_Y = 3.0, 2.4     # grid cell (m)
PER_ROW = 5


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


def sphere(r, color):
    return sim_utils.SphereCfg(radius=r, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))


def main():
    files = sorted(glob.glob(os.path.join(args.dir, "*.npz")))
    if not files:
        raise SystemExit(f"no get-ups in {args.dir}: run tools/retarget/cut_getups.py")
    order = list(np.random.RandomState(args.seed).permutation(len(files)))
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.02, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
    cfg = getup_cfg(effort_scale=2.0)
    ghost = cfg.spawn.replace(rigid_props=cfg.spawn.rigid_props.replace(disable_gravity=True),
                              collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    robots = [Articulation(cfg.replace(prim_path=f"/World/Robot{i}", spawn=ghost)) for i in range(args.n)]
    contacts = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/contacts", markers={
        "now": sphere(0.045, (0.1, 0.9, 0.2)), "next": sphere(0.035, (0.95, 0.15, 0.1))}))
    status = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/status", markers={
        "start": sphere(0.13, (0.95, 0.1, 0.1)), "moving": sphere(0.13, (0.95, 0.8, 0.1)), "end": sphere(0.13, (0.1, 0.9, 0.2))}))
    bar = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/bar", markers={
        "off": sphere(0.03, (0.35, 0.35, 0.35)), "on": sphere(0.045, (0.2, 0.6, 1.0))}))
    sim.reset()
    dev = sim.device
    lanes = np.array([[(i // PER_ROW) * SPACING_X, (i % PER_ROW - (PER_ROW - 1) / 2) * SPACING_Y, 0.0] for i in range(args.n)])
    joint_idx = None
    state = [None] * args.n                     # per robot: dict(clip tensors, frame counter)
    nxt_clip = [0]

    def load(i):
        nonlocal joint_idx
        path = files[order[nxt_clip[0] % len(order)]]
        nxt_clip[0] += 1
        z = np.load(path)
        names = list(z["joint_names"])
        idx = [names.index(n) for n in robots[i].joint_names]
        fps = float(z["fps"])
        shift = lanes[i] - np.array([z["root_pos"][0, 0], z["root_pos"][0, 1], 0.0])
        root_pos = z["root_pos"] + shift
        T = len(root_pos)
        return dict(
            name=os.path.splitext(os.path.basename(path))[0], T=T, fps=fps, shift=shift, step=0.0, z=z,
            root=torch.tensor(np.concatenate([root_pos, z["root_quat_wxyz"], z["root_lin_vel_w"], z["root_ang_vel_w"]], 1),
                              dtype=torch.float, device=dev),
            q=torch.tensor(z["dof_pos"][:, idx], dtype=torch.float, device=dev),
            dq=torch.tensor(z["dof_vel"][:, idx], dtype=torch.float, device=dev),
            nxt=next_contacts(z["contact"], z["contact_pos_w"], int(args.horizon * fps)))

    for i in range(args.n):
        state[i] = load(i)
    print(f"[getups] {len(files)} get-ups, {args.n} robots, hold {args.hold:g} s at the start and end, speed {args.speed:g}x (wall clock).\n"
          f"[getups] status ball: red = start, yellow = moving, green = end; blue bar = progress; green dots = contact "
          f"now, red dots = next contact", flush=True)
    sim.set_camera_view(eye=(-5.5, 0.0, 4.2), target=(SPACING_X / 2 * ((args.n - 1) // PER_ROW), 0.0, 0.5))
    hold_s = args.hold
    tick = 0
    last = time.time()
    while app.is_running():
        now = time.time()
        dt = min(now - last, 0.1) * args.speed     # clip seconds: by the wall clock, whatever the render rate
        last = now
        c_pts, c_kind, s_pts, s_kind, b_pts, b_kind = [], [], [], [], [], []
        for i, r in enumerate(robots):
            st = state[i]
            fps, T = st["fps"], st["T"]
            clip_s = T / fps
            st["step"] += dt                         # clip-time seconds elapsed (hold included)
            t_el = st["step"]
            if t_el >= clip_s + 2 * hold_s:
                state[i] = st = load(i)
                fps, T = st["fps"], st["T"]
                clip_s = T / fps
                t_el = st["step"] = 0.0
            if t_el < hold_s:
                f, phase_kind = 0, "start"
            elif t_el < hold_s + clip_s:
                f, phase_kind = min(int((t_el - hold_s) * fps), T - 1), "moving"
            else:
                f, phase_kind = T - 1, "end"
            r.write_root_state_to_sim(st["root"][f:f + 1])
            r.write_joint_state_to_sim(st["q"][f:f + 1], st["dq"][f:f + 1])
            z = st["z"]
            B = z["contact"].shape[1]
            for b in range(B):
                on = bool(z["contact"][f, b])
                c_pts.append(z["contact_pos_w"][f, b] + st["shift"] if on else HIDDEN)
                c_kind.append(0)
                c_pts.append(st["nxt"][f, b] + st["shift"] if not on and not np.isnan(st["nxt"][f, b, 0]) else HIDDEN)
                c_kind.append(1)
            head = st["root"][f, :3].cpu().numpy()
            s_pts.append([lanes[i, 0], lanes[i, 1], 1.7])
            s_kind.append({"start": 0, "moving": 1, "end": 2}[phase_kind])
            frac = (f + 1) / T if phase_kind != "start" else 0.0
            for k in range(BAR_DOTS):
                b_pts.append([lanes[i, 0] + 0.9, lanes[i, 1] - 0.55 + k * 0.1, 0.05])
                b_kind.append(1 if (k + 1) / BAR_DOTS <= frac + 1e-6 else 0)
        for r in robots:
            r.update(0.02)
        c_pts = np.array(c_pts)
        c_pts[:, 2] = np.where(c_pts[:, 2] > -1, c_pts[:, 2] + 0.02, c_pts[:, 2])
        contacts.visualize(translations=torch.tensor(c_pts, dtype=torch.float, device=dev), marker_indices=torch.tensor(c_kind, device=dev))
        status.visualize(translations=torch.tensor(np.array(s_pts), dtype=torch.float, device=dev), marker_indices=torch.tensor(s_kind, device=dev))
        bar.visualize(translations=torch.tensor(np.array(b_pts), dtype=torch.float, device=dev), marker_indices=torch.tensor(b_kind, device=dev))
        sim.forward()
        sim.render()
        tick += 1
        if tick % 250 == 0:
            print("[getups] " + "  ".join(f"{s['name'].replace('fallAndGetUp', 'fG')}:{min(s['step'], 99):.0f}s" for s in state), flush=True)


if __name__ == "__main__":
    main()
    app.close()
