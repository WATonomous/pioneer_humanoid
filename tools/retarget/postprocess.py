"""Turn retargeted clips (gmr_pioneer.py) into tracking references: on the floor, at 50 Hz, with velocities and contacts.

  1. ground: each frame lifted (or lowered) so the lowest collision-box corner sits on the floor (z = 0). Retargeting
     knows nothing of the robot's thickness: lying frames sank up to ~70 cm. (A get-up always has something on the
     floor; the brief airborne moments of a fall get pinned to it, which is fine for a reference.)
  2. resampled 30 -> 50 Hz (the policy rate): positions linear, root orientation slerp.
  3. velocities: root linear (world) and angular (world), joints, by central differences.
  4. contacts, per ACP body: a body is "on the floor" when its lowest box corner is within ON_FLOOR of the floor and its
     origin moves slower than STILL; segments shorter than MIN_STEPS are dropped (the paper: 10 steps), gaps shorter than
     MIN_STEPS are filled. The contact point is that body's lowest corner, projected to z = 0.

    ~/Projects/gmr/env/bin/python tools/retarget/postprocess.py IN_DIR OUT_DIR
Out per clip (.npz): fps=50, joint_names (J), root_pos (T,3), root_quat_wxyz (T,4), root_lin_vel_w, root_ang_vel_w (T,3),
dof_pos, dof_vel (T,J), contact_bodies (B: the CONTACT_GROUPS names), contact (T,B) bool, contact_pos_w (T,B,3),
body_pos_w (T,B,3): the mean of each group's link origins.
"""
import argparse
import glob
import os

import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup_urdf import CONTACT_GROUPS  # noqa: E402

MODEL = os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "retarget", "pioneer_gmr.xml")
FPS = 50.0
CONTACT_BODIES = list(CONTACT_GROUPS)
ON_FLOOR, STILL, MIN_STEPS = 0.02, 0.5, 10
CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


def body_lowest(m, d, boxes_of):
    """per body: (lowest corner (3,), all boxes considered)"""
    out = {}
    for b, geoms in boxes_of.items():
        best = None
        for g in geoms:
            p = d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            i = np.argmin(p[:, 2])
            if best is None or p[i, 2] < best[2]:
                best = p[i]
        out[b] = best
    return out


def clean_segments(on, n):
    """fill gaps shorter than n, then drop runs shorter than n (along axis 0, per column)"""
    on = on.copy()
    for val, fill in ((False, True), (True, False)):
        for b in range(on.shape[1]):
            col = on[:, b]
            t = 0
            while t < len(col):
                if col[t] == val:
                    s = t
                    while t < len(col) and col[t] == val:
                        t += 1
                    inner = s > 0 and t < len(col)                 # gaps only when bounded on both sides
                    if t - s < n and (val or inner):
                        col[s:t] = fill
                else:
                    t += 1
    return on


def process(path, m, d, out_dir):
    z = np.load(path)
    names = list(z["joint_names"])
    T0 = len(z["dof_pos"])
    boxes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    all_boxes = {"_all": boxes}
    root_pos = z["root_pos"].copy()
    # 1. ground
    for t in range(T0):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[t], z["root_quat_wxyz"][t], z["dof_pos"][t]
        mujoco.mj_kinematics(m, d)
        root_pos[t, 2] -= body_lowest(m, d, all_boxes)["_all"][2]
    # 2. resample
    t0 = np.arange(T0) / float(z["fps"])
    t1 = np.arange(0.0, t0[-1], 1.0 / FPS)
    rot = Slerp(t0, R.from_quat(z["root_quat_wxyz"], scalar_first=True))(t1)
    rp = np.stack([np.interp(t1, t0, root_pos[:, k]) for k in range(3)], 1)
    q = np.stack([np.interp(t1, t0, z["dof_pos"][:, k]) for k in range(len(names))], 1)
    T = len(t1)
    # 3. velocities
    lin = np.gradient(rp, 1.0 / FPS, axis=0)
    dq = np.gradient(q, 1.0 / FPS, axis=0)
    rv = (rot[2:] * rot[:-2].inv()).as_rotvec() * FPS / 2.0     # world-frame angular velocity, central
    ang = np.concatenate([rv[:1], rv, rv[-1:]])
    # 4. contacts
    boxes_of = {c: [g for g in boxes if m.body(m.geom_bodyid[g]).name in links] for c, links in CONTACT_GROUPS.items()}
    link_ids = {c: [m.body(n).id for n in links] for c, links in CONTACT_GROUPS.items()}
    low = np.zeros((T, len(CONTACT_BODIES), 3))
    org = np.zeros((T, len(CONTACT_BODIES), 3))
    quat = rot.as_quat(scalar_first=True)
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = rp[t], quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        lw = body_lowest(m, d, boxes_of)
        for i, b in enumerate(CONTACT_BODIES):
            low[t, i] = lw[b]
            org[t, i] = d.xpos[link_ids[b]].mean(0)               # the group's reference point (for its speed)
    speed = np.linalg.norm(np.gradient(org, 1.0 / FPS, axis=0), axis=-1)
    on = clean_segments((low[..., 2] < ON_FLOOR) & (speed < STILL), MIN_STEPS)
    cpos = low.copy()
    cpos[..., 2] = 0.0
    clip = os.path.splitext(os.path.basename(path))[0]
    np.savez_compressed(os.path.join(out_dir, f"{clip}.npz"), fps=FPS, joint_names=np.array(names), root_pos=rp,
                        root_quat_wxyz=quat, root_lin_vel_w=lin, root_ang_vel_w=ang, dof_pos=q, dof_vel=dq,
                        contact_bodies=np.array(CONTACT_BODIES), contact=on, contact_pos_w=cpos, body_pos_w=org,
                        source=str(z["source"]))
    frac = on.mean(0)
    print(f"{clip:24s} {T} steps ({T / FPS:.0f} s)  base z {rp[:, 2].min():.2f}..{rp[:, 2].max():.2f}  "
          f"|dq| p99 {np.percentile(np.abs(dq), 99):.1f} rad/s  root speed p99 {np.percentile(np.linalg.norm(lin, axis=1), 99):.2f} m/s")
    print(f"{'':24s} contact % of time: " + ", ".join(f"{b} {f * 100:.0f}" for b, f in zip(CONTACT_BODIES, frac)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(a.model)
    d = mujoco.MjData(m)
    for f in sorted(glob.glob(os.path.join(a.in_dir, "*.npz"))):
        process(f, m, d, a.out_dir)


if __name__ == "__main__":
    main()
