"""Replay VO keyframes through the incremental GTSAM pose-graph backend."""

import argparse
from pathlib import Path

import numpy as np

from slam_core.backend import IncrementalBackend
from slam_core.backend.imu_fusion.imu import pad_imu_start, read_imu
from slam_core.backend.imu_fusion.preintegration import IMU_NOISE_SCALE, IMU_TIME_OFFSET, ImuNoise
from slam_core.loop_closure import LoopUpdate
from slam_core.types.pose import to_tum

from load_vo_data import load_vo_keyframes, load_vo_loops


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("keyframes", type=Path)
    parser.add_argument("kf_vo", type=Path)
    parser.add_argument("--loops", type=Path)
    parser.add_argument("--imu", type=Path, help="imu.txt; adds IMU factors and gravity leveling")
    parser.add_argument(
        "--t-cam-imu", type=Path,
        help="4x4 pose of the IMU in the camera frame the keyframes are in (text file, row-major, # comments allowed); "
             "needs --imu. Default: the left IR camera calibration. Use the matching matrix if the VO ran on another camera.",
    )
    parser.add_argument("--imu-noise", type=Path,
                        help="the IMU's noise terms as measured (Allan values), one line: gyro_noise accel_noise "
                             "gyro_random_walk accel_random_walk (# comments allowed); needs --imu. Default: our D455's "
                             "Kalibr values.")
    parser.add_argument("--imu-noise-scale", type=float, default=IMU_NOISE_SCALE,
                        help=f"inflate all four noise terms by this (default {IMU_NOISE_SCALE}, chosen on EuRoC)")
    parser.add_argument("--imu-time-offset", type=float, default=IMU_TIME_OFFSET,
                        help="seconds added to every IMU stamp (a reading stamped s happened at camera time s + this; "
                             f"Kalibr's timeshift with the sign flipped). Default {IMU_TIME_OFFSET}")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if (args.t_cam_imu or args.imu_noise or args.imu_time_offset != IMU_TIME_OFFSET) and not args.imu:
        parser.error("--t-cam-imu, --imu-noise and --imu-time-offset need --imu")
    imu = read_imu(args.imu) if args.imu else None   # (stamp, gyro, accel), the whole recording

    keyframes = load_vo_keyframes(args.keyframes, args.kf_vo)
    if not keyframes:
        raise ValueError("no keyframes were loaded")
    if imu is not None:
        # the camera can start a few ms before the IMU (or keyframes.txt's rounding puts the first keyframe a hair before
        # it): pad_imu_start covers up to 50 ms, a bigger gap raises
        # (in the IMU's own stamps: the backend adds the time offset after this)
        imu = pad_imu_start(*imu, keyframes[0].stamp - args.imu_time_offset)
    loops = load_vo_loops(args.loops) if args.loops else []
    loops_by_new_id = {}
    for loop in loops:
        loops_by_new_id.setdefault(loop.new_id, []).append(loop)

    options = dict(use_imu=imu is not None, imu_noise_scale=args.imu_noise_scale, imu_time_offset=args.imu_time_offset)
    if args.t_cam_imu:
        options["T_cam_imu"] = np.loadtxt(args.t_cam_imu)
    if args.imu_noise:
        options["imu_noise"] = ImuNoise(*np.loadtxt(args.imu_noise, ndmin=1))
    backend = IncrementalBackend(**options)
    rejected = []
    for keyframe in keyframes:
        rejected += backend.add_keyframe(keyframe, imu)
        new_loops = loops_by_new_id.get(keyframe.id, [])
        if new_loops:
            rejected += backend.apply(LoopUpdate(added=new_loops))

    estimates = backend.poses()
    print(f"Loaded keyframes: {len(keyframes)}")
    print(f"Optimized poses: {len(estimates)}")
    print(f"First keyframe: X{keyframes[0].id}")
    print(f"Last keyframe: X{keyframes[-1].id}")

    if args.loops:
        print(f"Loaded loop closures: {len(loops)}")
        for loop in loops:
            status = "rejected by the graph check" if loop.id in rejected else "kept"
            print(f"  X{loop.old_id} -> X{loop.new_id} ({loop.n_inliers} inliers): {status}")

    if args.output:
        with args.output.open("w") as output:
            output.write("# timestamp tx ty tz qx qy qz qw\n")
            for keyframe in keyframes:
                tum_pose = to_tum(estimates[keyframe.id])
                output.write(
                    f"{keyframe.stamp:.9f} "
                    + " ".join(f"{value:.9f}" for value in tum_pose)
                    + "\n"
                )
        print(f"Wrote optimized trajectory: {args.output}")


if __name__ == "__main__":
    main()
