# Foxglove MCAP of a bag run: camera image, VO path, keyframes and live 3D map (via prototype/viz.py), and the
# moment loop closure fixes the map. Until the first big loop the map is built at the raw VO poses, so it drifts.
# When the tracker reaches a loop whose two keyframes are more than --snap-gap metres apart in raw VO (the car is
# back somewhere it has been, but VO thinks it is far away), the whole map is rebuilt at the loop-closed poses from
# --traj, the corrected path appears in green, and from then on the camera and new map parts use the corrected poses.
# After the snap the raw VO path fades to thin grey, and the keyframe cubes and loop lines (drawn at raw poses) go away.
# Note: Foxglove draws its own yellow line from odom to camera. That is the transform, not a loop closure.
# Throttled so a long drive stays a downloadable size: camera every --image-every frames, map every
# --map-every keyframes. Open the .mcap in Foxglove; in the 3D panel set the display frame to "world".
# usage: PYTHONPATH=slam_core:prototype python slam_tools/export_foxglove.py <bag> <out.mcap> --traj slam.txt
#        --loops loops.txt [--rgbd --start-sec 100 --max-depth 20] [--max-frames N]
#        [--imu imu.txt --t-color-imu T.txt] [--keyframes keyframes.txt]
# This runs the tracker again, so give it the same options (gyro too) as the run_offline.py run the loops came from.
import argparse
from types import SimpleNamespace as NS

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from map import depth_to_points, transform, voxel_downsample
from slam_core.backend.imu_fusion.imu import read_imu
from slam_core.frontend.gyro import GyroPredictor
from slam_core.frontend.tracker import Tracker
from slam_core.io.rgbd_bag import Ros2RgbdUnalignedDataset
from slam_core.io.ros2bag import Ros2BagDataset
from viz import FoxgloveViz


# Publishes the trajectory as a green line in the odom frame
def log_path(m, fg, P, stamp):
    line = m.LinePrimitive(type=m.LinePrimitiveLineType.LineStrip, thickness=4, scale_invariant=True,
                           points=[m.Point3(x=float(x), y=float(y), z=float(z)) for x, y, z in P],
                           color=m.Color(r=0.2, g=1.0, b=0.3, a=1.0))
    fg.log("/slam/trajectory", m.SceneUpdate(entities=[m.SceneEntity(
        timestamp=m.Timestamp.from_epoch_secs(stamp), frame_id="odom", id="slam", lines=[line])]),
        log_time=int(stamp * 1e9))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("out")
    p.add_argument("--traj", help="loop-closed trajectory (TUM, e.g. slam_long.txt), same run and --start-sec")
    p.add_argument("--loops", help="loops.txt from run_offline --loops (same tracker, same keyframe ids)")
    p.add_argument("--snap-gap", type=float, default=10.0,
                   help="rebuild the map at the first loop whose keyframes are this far apart in raw VO (m)")
    p.add_argument("--rgbd", action="store_true", help="colour + unaligned depth bag (micro F1TENTH)")
    p.add_argument("--start-sec", type=float, default=0.0)
    p.add_argument("--max-depth", type=float, default=20.0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--image-every", type=int, default=3, help="log the camera (and update the path) every N frames")
    p.add_argument("--map-every", type=int, default=20, help="add a keyframe's depth to the 3D map every N keyframes")
    p.add_argument("--voxel", type=float, default=0.2, help="3D map voxel size (m)")
    p.add_argument("--imu", help="imu.txt: use the gyro, as in run_offline.py")
    p.add_argument("--t-color-imu", help="4x4 text file, needed by --imu")
    p.add_argument("--keyframes", help="keyframes.txt of the run: stop as soon as this run's keyframes differ from it")
    a = p.parse_args()
    if bool(a.imu) != bool(a.t_color_imu):
        p.error("--imu and --t-color-imu go together")

    ds = (Ros2RgbdUnalignedDataset(a.bag, start_sec=a.start_sec, max_depth=a.max_depth) if a.rgbd
          else Ros2BagDataset(a.bag))
    gyro = None
    if a.imu:
        stamp, rate, _ = read_imu(a.imu)
        gyro = GyroPredictor(stamp, rate, np.loadtxt(a.t_color_imu)[:3, :3])
    kf_stamps = np.loadtxt(a.keyframes, comments="#", ndmin=2)[:, 2] if a.keyframes else None
    tr = Tracker(gyro=gyro)
    viz = FoxgloveViz(server=False, mcap=a.out, cloud_every=10 ** 9, map_voxel=a.voxel)   # no per-frame cloud
    m, fg = viz.m, viz.fg

    tj = T_traj = None
    if a.traj:
        tj = np.loadtxt(a.traj, comments="#")
        T_traj = np.repeat(np.eye(4)[None], len(tj), axis=0)
        T_traj[:, :3, :3] = Rot.from_quat(tj[:, 4:8]).as_matrix()
        T_traj[:, :3, 3] = tj[:, 1:4]
    loops_by_new = {}
    if a.loops:
        for row in np.loadtxt(a.loops, comments="#", ndmin=2):
            loops_by_new.setdefault(int(row[0]), []).append((int(row[0]), int(row[1])))

    # Loop-closed pose at a stamp, in the VO odom frame (align = VO pose @ inverse(trajectory pose) at the first frame)
    def corrected(stamp):
        k = min(np.searchsorted(tj[:, 0], stamp), len(tj) - 1)
        if k > 0 and abs(tj[k - 1, 0] - stamp) < abs(tj[k, 0] - stamp):
            k -= 1
        return align @ T_traj[k], k

    vo = NS(keyframes=[], refs=[], loops=[])
    align, snapped, snap_stamp, snap_kf, republish = None, False, None, None, False
    lost_since_kf = 0
    for i, f in enumerate(ds):
        if a.max_frames and i >= a.max_frames:
            break
        r = tr.process(f)
        if not r.ok:
            lost_since_kf += 1
        K = getattr(f, "K", ds.K)
        if T_traj is not None and align is None and r.ok:
            k = np.searchsorted(tj[:, 0], f.stamp)
            if k < len(tj) and abs(tj[k, 0] - f.stamp) < 1e-3:
                align = r.T_odom_cur @ np.linalg.inv(T_traj[k])

        if r.keyframe is not None:
            n = r.keyframe.id
            if kf_stamps is not None and (n >= len(kf_stamps) or abs(kf_stamps[n] - f.stamp) > 1e-3):
                raise SystemExit(f"keyframe {n} differs from {a.keyframes}: the loops would land on the wrong keyframes. "
                                 "Use the same options and machine as that run")
            kf = NS(T_odom_kf=r.T_odom_cur.copy(), tracking_gap=lost_since_kf > 0)
            vo.keyframes.append(kf)                       # list index == keyframe id, as viz.py's loop lines need
            new_loops = loops_by_new.get(r.keyframe.id, [])
            vo.loops += new_loops
            if r.keyframe.id % a.map_every == 0:
                # After the snap, new map parts go in at the corrected pose (only the map uses ref.kf)
                T_map = corrected(f.stamp)[0] if snapped else kf.T_odom_kf
                vo.refs.append(NS(image=f.image, depth=f.depth, K=K, stamp=f.stamp, kf=NS(T_odom_kf=T_map)))
            lost_since_kf = 0

            # The snap: a loop between keyframes that raw VO puts far apart. Rebuild the map at the corrected poses
            gaps = [np.linalg.norm(vo.keyframes[n].T_odom_kf[:3, 3] - vo.keyframes[o].T_odom_kf[:3, 3])
                    for n, o in new_loops]
            if not snapped and align is not None and gaps and max(gaps) > a.snap_gap:
                snapped, snap_stamp, snap_kf = True, f.stamp, r.keyframe.id
                pts, val = [np.zeros((0, 3), np.float32)], [np.zeros(0, np.float32)]
                for ref in vo.refs:
                    ref.kf = NS(T_odom_kf=corrected(ref.stamp)[0])
                    pp, vv = depth_to_points(ref.depth, ref.image, ref.K, step=4)
                    pts.append(transform(ref.kf.T_odom_kf, pp))
                    val.append(vv)
                viz.map_pts, viz.map_val = voxel_downsample(np.concatenate(pts), np.concatenate(val), a.voxel)
                viz.path_style = (1, (0.5, 0.5, 0.5, 0.4))
                viz.show_keyframes = False
                republish = True                          # the rebuilt map goes out with this frame
                print(f"snap at keyframe {r.keyframe.id}: raw VO had the loop {max(gaps):.1f} m apart; "
                      f"map rebuilt from {len(vo.refs)} keyframes")

        if i % a.image_every and not (snapped and snap_stamp == f.stamp):
            continue
        pose = r.T_odom_cur
        state = "ok" if r.ok else "lost"
        if snapped:                                       # camera on the corrected path; raw path stops growing
            pose, k = corrected(f.stamp)
            state = "corrected"
            log_path(m, fg, (align @ T_traj[:k + 1:3])[:, :3, 3], f.stamp)
        res = NS(pose_w=pose, state=state)
        fv = NS(stamp=f.stamp, image=f.image, depth=f.depth, K=K)
        vis = cv2.cvtColor(f.image, cv2.COLOR_GRAY2BGR) if f.image.ndim == 2 else f.image.copy()
        cv2.putText(vis, "TRACKING" if r.ok else "LOST", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                    (0, 220, 0) if r.ok else (0, 0, 255), 3)
        if snapped and f.stamp - snap_stamp < 4.0:
            cv2.putText(vis, "LOOP CLOSED - MAP CORRECTED", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (0, 215, 255), 3)
        if republish:                                     # the rebuild already has vo.refs[-1], so stop viz re-adding it
            republish = False
            viz.n_kf = len(vo.refs) - 1
            viz._keyframes(m.Timestamp.from_epoch_secs(f.stamp), vo, int(f.stamp * 1e9))
            viz._publish_map(m.Timestamp.from_epoch_secs(f.stamp), int(f.stamp * 1e9))
        viz.update(fv, res, vo, vis)
    viz.close()
    snap = f"map corrected at keyframe {snap_kf}" if snapped else "no loop big enough to snap"
    print(f"{len(vo.keyframes)} keyframes, {len(vo.loops)} loops, {snap} -> {a.out}")


if __name__ == "__main__":
    main()
