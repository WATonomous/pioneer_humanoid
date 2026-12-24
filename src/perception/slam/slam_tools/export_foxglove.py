# Foxglove MCAP of a bag run: camera image, VO path, keyframes and live 3D map (via prototype/viz.py),
# plus a backend trajectory (e.g. VO + loop closure) in green and the loop closures as lines between keyframes.
# Throttled so a long drive stays a downloadable size: camera every --image-every frames, map every
# --map-every keyframes. Open the .mcap in Foxglove; in the 3D panel set the display frame to "world".
# usage: PYTHONPATH=slam_core:prototype python slam_tools/export_foxglove.py <bag> <out.mcap> [--traj slam.txt]
#        [--loops loops.txt] [--rgbd --start-sec 100 --max-depth 20] [--max-frames N]
import argparse
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from slam_core.frontend.tracker import Tracker
from slam_core.io.rgbd_bag import Ros2RgbdUnalignedDataset
from slam_core.io.ros2bag import Ros2BagDataset
from viz import FoxgloveViz


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("out")
    p.add_argument("--traj", help="backend trajectory (TUM) to draw in green, aligned to the VO at its first pose")
    p.add_argument("--loops", help="loops.txt from run_offline --loops (same tracker, same keyframe ids)")
    p.add_argument("--rgbd", action="store_true", help="colour + unaligned depth bag (micro F1TENTH)")
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--max-depth", type=float, default=20.0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--image-every", type=int, default=3, help="log the camera (and update the path) every N frames")
    p.add_argument("--map-every", type=int, default=20, help="add a keyframe's depth to the 3D map every N keyframes")
    p.add_argument("--voxel", type=float, default=0.2, help="3D map voxel size (m)")
    a = p.parse_args()

    ds = (Ros2RgbdUnalignedDataset(a.bag, start_sec=a.start_sec, max_depth=a.max_depth) if a.rgbd
          else Ros2BagDataset(a.bag))
    tr = Tracker()
    viz = FoxgloveViz(server=False, mcap=a.out, cloud_every=10 ** 9, map_voxel=a.voxel)   # no per-frame cloud
    m, fg = viz.m, viz.fg

    T_traj = align = None
    if a.traj:
        tj = np.loadtxt(a.traj, comments="#")
        T_traj = np.repeat(np.eye(4)[None], len(tj), axis=0)
        T_traj[:, :3, :3] = Rot.from_quat(tj[:, 4:8]).as_matrix()
        T_traj[:, :3, 3] = tj[:, 1:4]
    loops_by_new = {}
    if a.loops:
        for row in np.loadtxt(a.loops, comments="#", ndmin=2):
            loops_by_new.setdefault(int(row[0]), []).append((int(row[0]), int(row[1])))

    vo = NS(keyframes=[], refs=[], loops=[])
    lost_since_kf = 0
    for i, f in enumerate(ds):
        if a.max_frames and i >= a.max_frames:
            break
        r = tr.process(f)
        if not r.ok:
            lost_since_kf += 1
        if r.keyframe is not None:
            kf = NS(T_odom_kf=r.T_odom_cur.copy(), tracking_gap=lost_since_kf > 0)
            vo.keyframes.append(kf)                       # list index == keyframe id, as viz.py's loop lines need
            vo.loops += loops_by_new.get(r.keyframe.id, [])
            if r.keyframe.id % a.map_every == 0:
                vo.refs.append(NS(image=f.image, depth=f.depth, kf=kf))
            lost_since_kf = 0
        if i % a.image_every:
            continue
        res = NS(pose_w=r.T_odom_cur, state="ok" if r.ok else "lost")
        fv = NS(stamp=f.stamp, image=f.image, depth=f.depth, K=getattr(f, "K", ds.K))
        vis = cv2.cvtColor(f.image, cv2.COLOR_GRAY2BGR) if f.image.ndim == 2 else f.image.copy()
        cv2.putText(vis, "TRACKING" if r.ok else "LOST", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (0, 220, 0) if r.ok else (0, 0, 255), 3)

        if T_traj is not None:                            # backend trajectory so far, green, in the odom frame
            k = np.searchsorted(tj[:, 0], f.stamp)
            if align is None and r.ok and k < len(tj) and abs(tj[k, 0] - f.stamp) < 1e-3:
                align = r.T_odom_cur @ np.linalg.inv(T_traj[k])
            if align is not None and k > 1:
                P = (align @ T_traj[:k:3])[:, :3, 3]
                line = m.LinePrimitive(type=m.LinePrimitiveLineType.LineStrip, thickness=3, scale_invariant=True,
                                       points=[m.Point3(x=float(x), y=float(y), z=float(z)) for x, y, z in P],
                                       color=m.Color(r=0.2, g=1.0, b=0.3, a=1.0))
                fg.log("/slam/trajectory", m.SceneUpdate(entities=[m.SceneEntity(
                    timestamp=m.Timestamp.from_epoch_secs(f.stamp), frame_id="odom", id="slam", lines=[line])]),
                    log_time=int(f.stamp * 1e9))
        viz.update(fv, res, vo, vis)
    viz.close()
    print(f"{len(vo.keyframes)} keyframes, {len(vo.loops)} loops -> {a.out}")


if __name__ == "__main__":
    main()
