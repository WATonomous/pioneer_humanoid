"""Sanity numbers for retargeted clips (gmr_pioneer.py output): how long the robot lies / stands, how far its collision
boxes go into the floor (or float above it), which joints sit at their limits.

    ~/Projects/gmr/env/bin/python tools/retarget/check_motions.py outputs/fall_recovery/motions/lafan1_getup [--model X.xml]
"""
import argparse
import glob
import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "retarget", "pioneer_gmr.xml")
CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


def lowest_points(m, d, z, step=1):
    """per frame (every ``step``th): the lowest collision-box corner's height and the body it belongs to"""
    boxes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    T = len(z["dof_pos"])
    out_z, out_b = [], []
    for t in range(0, T, step):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = z["root_pos"][t], z["root_quat_wxyz"][t], z["dof_pos"][t]
        mujoco.mj_kinematics(m, d)
        best, body = np.inf, None
        for g in boxes:
            p = d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
            v = p[:, 2].min()
            if v < best:
                best, body = v, m.body(m.geom_bodyid[g]).name
        out_z.append(best)
        out_b.append(body)
    return np.array(out_z), out_b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion_dir")
    ap.add_argument("--model", default=MODEL)
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(a.model)
    d = mujoco.MjData(m)
    jn = [m.joint(j).name for j in range(1, m.njnt)]
    rng = m.jnt_range[1:]
    for f in sorted(glob.glob(os.path.join(a.motion_dir, "*.npz"))):
        z = np.load(f)
        T = len(z["dof_pos"])
        low, _ = lowest_points(m, d, z, step=3)
        bz = z["root_pos"][:, 2]
        q = z["dof_pos"]
        at = ((q <= rng[:, 0] + 1e-3) | (q >= rng[:, 1] - 1e-3)).mean(0)
        sat = sorted([(jn[i], round(at[i] * 100)) for i in range(len(jn)) if at[i] > 0.05], key=lambda x: -x[1])
        print(f"{os.path.basename(f)[:-4]:24s} {T / 30:5.1f}s  base z {bz.min():.2f}..{bz.max():.2f} "
              f"(lying <0.35: {np.mean(bz < 0.35) * 100:3.0f}%, standing >0.75: {np.mean(bz > 0.75) * 100:3.0f}%)")
        print(f"{'':24s} lowest point: median {np.median(low) * 100:5.1f} cm, min {low.min() * 100:5.1f} cm, "
              f"below -3 cm {np.mean(low < -0.03) * 100:3.0f}%, floating >5 cm {np.mean(low > 0.05) * 100:3.0f}%")
        print(f"{'':24s} at a limit >5% of frames: {sat}")


if __name__ == "__main__":
    main()
