"""Lower the arms at the end of the climb clips: retargeting leaves a shoulder stuck at its joint limits after the box,
and a policy tracking it holds that arm across its chest. From ``--start`` the arm joints ease to the default pose over
``--blend`` seconds; the hands' and elbows' positions follow. Everything before is unchanged.

    python tools/box_vault/rest_arms.py outputs/box_vault/motions/ref_D_heights outputs/box_vault/motions/ref_D_rest
"""
import argparse
import glob
import os
import shutil
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "retarget"))
from postprocess import CONTACT_GROUPS, MODEL  # noqa: E402

ARMS = ("shoulder", "upper_arm", "elbow", "forearm", "wrist")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=float, default=6.2, help="s: after the hands have left the box")
    ap.add_argument("--blend", type=float, default=0.8, help="s")
    a = ap.parse_args()
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    os.makedirs(a.out_dir, exist_ok=True)
    shutil.copy(os.path.join(a.ref_dir, "box.json"), a.out_dir)
    for path in sorted(glob.glob(os.path.join(a.ref_dir, "*.npz"))):
        z = dict(np.load(path))
        fps, names = float(z["fps"]), [str(n) for n in z["joint_names"]]
        bodies = [str(b) for b in z["contact_bodies"]]
        arms = [i for i, n in enumerate(names) if any(k in n for k in ARMS)]
        first = int(round(a.start * fps))
        T = len(z["dof_pos"])
        if not 0 < first < T:
            raise ValueError(f"{path}: --start is outside the clip")
        w = np.clip((np.arange(T) / fps - a.start) / a.blend, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)                              # no jump in speed at either end
        q = z["dof_pos"].copy()
        q[:, arms] *= (1.0 - w)[:, None]                         # the default arm pose is zero
        dq = z["dof_vel"].copy()
        dq[first - 1:, :] = np.gradient(q, 1.0 / fps, axis=0)[first - 1:, :]
        ids = [[m.body(n).id for n in CONTACT_GROUPS[b]] for b in bodies]
        moved = [i for i, b in enumerate(bodies) if "hand" in b or "elbow" in b]
        for t in range(first, T):
            d.qpos[:3], d.qpos[3:7] = z["root_pos"][t], z["root_quat_wxyz"][t]
            for name, value in zip(names, q[t]):
                d.qpos[m.joint(name).qposadr[0]] = value
            mujoco.mj_kinematics(m, d)
            for i in moved:
                z["body_pos_w"][t, i] = d.xpos[ids[i]].mean(0)
                z["contact"][t, i] = False
        z["dof_pos"], z["dof_vel"] = q, dq
        np.savez_compressed(os.path.join(a.out_dir, os.path.basename(path)), **z)
        print(f"  {os.path.basename(path)}: arms at rest from {a.start + a.blend:.1f} s of {T / fps:.1f} s")


if __name__ == "__main__":
    main()
