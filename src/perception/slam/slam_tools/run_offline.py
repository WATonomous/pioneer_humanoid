# Run VO offiline on a TUM sequence. Write trajectory in TUM format

import argparse
import time
import numpy as np
import cv2
import os
from slam_core.backend.imu_fusion.imu import read_imu
from slam_core.frontend.gyro import GyroPredictor
from slam_core.frontend.tracker import Tracker
from slam_core.io.ros2bag import Ros2BagDataset
from slam_core.io.tum import TUMDataset
from slam_core.io.stereo_bag import Ros2StereoDataset
from slam_core.frontend.features import FeatureExtractor
from slam_core.io.rgbd_bag import Ros2RgbdUnalignedDataset
from loops_online import OnlineLoops


def mat_to_quat(R):
    # 3x3 rotation amtrix -> (qx, qy, qz, qw)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return x, y, z, w


def pose_str(T):
    # 4x4 -> "tx ty qx qy qz qw"
    t, q = T[:3, 3], mat_to_quat(T[:3, :3])
    return " ".join(f"{v:.6f}" for v in (*t, *q))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sequence", help="path to a TUM sequence or ROS 2 bag folder")
    p.add_argument("--out", default="traj_vo.txt")
    p.add_argument("--max-frames", type=int, default=0, help="0 = all")
    p.add_argument("--bag", action="store_true", help="sequence is a ROS 2 bag folder")  # 2. new flag
    p.add_argument("--kf-min-inliers", type=int, default=100, help="new keyframe when inliers drop below this")
    p.add_argument("--run-dir", help="also write keyframes.txt / kf_vo.txt / frames.txt here (backend input)")
    p.add_argument("--stereo", action="store_true", help="sequence is a ROS 2 bag of a rectified stereo pair (no depth)")
    p.add_argument("--cell", type=int, default=40, help="feature grid cell size in px (40 for 1280x720; try 20 for 640x360)")
    p.add_argument("--rgbd", action="store_true", help="ROS 2 bag with colour + unaligned depth (aligned in the loader)")
    p.add_argument("--max-depth", type=float, default=20.0, help="ignore depth beyond this (m, rgbd bags)")
    p.add_argument("--loops", action="store_true", help="loop closure; writes loops.txt to --run-dir")
    p.add_argument("--start-sec", type=float, default=0.0, help="skip this many seconds at the start (rgbd bags)")
    p.add_argument("--imu", help="imu.txt (stamp gx gy gz ax ay az): predict rotation between frames with the gyro")
    p.add_argument("--t-color-imu", help="4x4 text file from make_t_color_imu.py, needed by --imu")
    args = p.parse_args()
    if bool(args.imu) != bool(args.t_color_imu):
        p.error("--imu and --t-color-imu go together")

    if args.rgbd:
        ds = Ros2RgbdUnalignedDataset(args.sequence, start_sec=args.start_sec, max_depth=args.max_depth)
    elif args.stereo:
        ds = Ros2StereoDataset(args.sequence)
    elif args.bag:
        ds = Ros2BagDataset(args.sequence)
    else:
        ds = TUMDataset(args.sequence)
    gyro = None
    if args.imu:
        stamp, rate, _ = read_imu(args.imu)
        gyro = GyroPredictor(stamp, rate, np.loadtxt(args.t_color_imu)[:3, :3])
    tr = Tracker(extractor=FeatureExtractor(cell=args.cell), kf_min_inliers=args.kf_min_inliers, gyro=gyro)
    n = n_ok = n_kf = 0
    run = None
    if args.run_dir:
        os.makedirs(args.run_dir, exist_ok=True)
        run = {k: open(os.path.join(args.run_dir, f"{k}.txt"), "w") for k in ("keyframes", "kf_vo", "frames")}
        run["keyframes"].write("# kf_id prev_id stamp tx ty tz qx qy qz qw inliers gap sigma_rot sigma_trans  (pose = T_prev_kf)\n")
        run["frames"].write("# stamp kf_id tx ty tz qx qy qz qw  (pose = T_kf_cur)\n")
    kf_id, T_odom_kf, lost_since_kf = -1, None, 0
    if args.loops and not run:
        p.error("--loops needs --run-dir (loops.txt goes there)")
    lc = None
    t0 = time.perf_counter()
    with open(args.out, "w") as f:
        for i, frame in enumerate(ds):  # 4. iterate instead of ds[i]
            if args.max_frames and i >= args.max_frames:
                break
            n += 1
            r = tr.process(frame)
            if args.loops and lc is None:
                h, w = frame.image.shape[:2]
                lc = OnlineLoops(tr.matcher, frame.K, frame.dist, (w, h))
            if lc is not None and r.keyframe is not None:
                for L in lc.add(r.keyframe):
                    print(f"loop: keyframe {L.new_id} -> {L.old_id} ({L.n_inliers} inliers)")
            n_kf += r.keyframe is not None
            if not r.ok:
                lost_since_kf += 1

            # new keyframe -> one line in keyframes.txt / kf_vo.txt
            if run and r.keyframe is not None:
                if kf_id < 0:                                   # first keyframe: origin, loose prior
                    T_prev_kf, inl, gap, s_r, s_t = np.eye(4), 0, 0, 0.1, 0.2
                else:
                    T_prev_kf = np.linalg.inv(T_odom_kf) @ r.T_odom_cur
                    inl = r.n_inliers
                    gap = int(lost_since_kf > 0)                # edge contains coasted motion -> unreliable
                    s = np.sqrt(150 / max(inl, 1))              # prototype's scaling: fewer inliers, bigger sigma
                    s_r, s_t = 0.01 * s, 0.02 * s
                kf_id, T_odom_kf, lost_since_kf = kf_id + 1, r.T_odom_cur, 0
                if r.keyframe.id != kf_id:                      # loops.txt uses the tracker's ids
                    raise RuntimeError(f"keyframe id mismatch: tracker {r.keyframe.id}, export {kf_id}")
                run["keyframes"].write(f"{kf_id} {kf_id - 1} {frame.stamp:.6f} {pose_str(T_prev_kf)} "
                                       f"{inl} {gap} {s_r:.6f} {s_t:.6f}\n")
                run["kf_vo"].write(f"{frame.stamp:.6f} {pose_str(T_prev_kf)}\n")

            if not r.ok:
                print(f"frame {i}: lost ({r.reason})")
                continue
            n_ok += 1
            if run and kf_id >= 0:                              # every tracked frame, relative to its keyframe
                run["frames"].write(f"{frame.stamp:.6f} {kf_id} "
                                    f"{pose_str(np.linalg.inv(T_odom_kf) @ r.T_odom_cur)}\n")
            t = r.T_odom_cur[:3, 3]
            q = mat_to_quat(r.T_odom_cur[:3, :3])
            f.write(f"{frame.stamp:.6f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
    if run:
        for fh in run.values():
            fh.close()
    if lc is not None:
        with open(os.path.join(args.run_dir, "loops.txt"), "w") as fh:
            fh.write("# new_kf_id old_kf_id stamp tx ty tz qx qy qz qw inliers  (pose = T_old_new)\n")
            for L in lc.loops():
                fh.write(f"{L.new_id} {L.old_id} {L.stamp:.6f} {pose_str(L.T_old_new)} {L.n_inliers}\n")
        print(f"{len(lc.loops())} loops ({lc.n_verified} candidates verified) -> {args.run_dir}/loops.txt")
    dt = time.perf_counter() - t0
    print(f"\n{n_ok}/{n} frames tracked, {n_kf} keyframes, {n / dt:.1f} fps -> {args.out}")

    if gyro is not None:
        print(f"rotation taken from the gyro on {tr.n_gyro} frames, bias {np.round(gyro.bias, 4)} rad/s")

    # 5. loop error: how far the end pose is from the start (keyframe 0 = the odom origin)
    T_end = tr.T_odom_cur
    loop_t = np.linalg.norm(T_end[:3, 3])
    loop_r = np.degrees(np.linalg.norm(cv2.Rodrigues(T_end[:3, :3])[0]))
    print(f"loop error (start vs end): {loop_t:.3f} m, {loop_r:.2f} deg")


if __name__ == "__main__":
    main()
