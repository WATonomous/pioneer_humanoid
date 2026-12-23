#!/usr/bin/env python3
"""Score trajectories' start-to-end rotation against gravity, measured by the accelerometer.

    python slam_tools/tilt_check.py RUN                                  # VO (RUN/kf_vo.txt)
    python slam_tools/tilt_check.py RUN out/kf_imu.txt out/kf_noimu.txt  # any TUM trajectories of the same run

A start-to-end rotation gap assumes the camera ended as it started, and it usually doesn't: on the four D455 office
recordings the accelerometer shows the camera's tilt changed by 0.2-4.6 deg between start and end. This scores the part
of the rotation that has a real reference. Gravity, averaged by the accelerometer over the first and last --window
seconds of the trajectory, is measured in the camera frame at both ends. A trajectory's start-to-end rotation R predicts
the end one from the start one (R^T g_start); the angle between that and the measured end gravity is the trajectory's
tilt error (roll and pitch). Yaw, a rotation about gravity, has no reference here.

The accelerometer measures gravity plus the camera's own acceleration, so the ends should be still: the script prints
how much the readings vary in each window and warns when the camera was moving (then the reference is only good to a
degree or two; on the office bags moving ends shifted the measured tilt by up to 1.6 deg with the window length).

RUN needs imu.txt; trajectories are TUM rows (stamp tx ty tz qx qy qz qw) of the camera the keyframes are in, and
T_cam_imu is RUN/t_cam_imu.txt if there is one, else --t-cam-imu, else the D455 left IR calibration.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slam_core"))

from slam_core.backend.imu_fusion.imu import read_imu  # noqa: E402
from slam_core.backend.imu_fusion.preintegration import T_CAM_IMU  # noqa: E402
from slam_core.types.pose import from_tum, rotation_angle  # noqa: E402

MOVING_ACCEL_STD = 0.2      # m/s^2: more variation than this in a window means the camera was not still there


def angle_deg(u, v):
    return np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder with imu.txt (and kf_vo.txt, the default trajectory)")
    ap.add_argument("trajectories", nargs="*", help="TUM trajectory files (default RUN/kf_vo.txt)")
    ap.add_argument("--window", type=float, default=0.5, help="seconds of accelerometer averaged at each end")
    ap.add_argument("--t-cam-imu", help="4x4 text file; default RUN/t_cam_imu.txt, else the D455 left IR calibration")
    args = ap.parse_args()

    tci_path = args.t_cam_imu or os.path.join(args.run, "t_cam_imu.txt")
    R_cam_imu = (np.loadtxt(tci_path) if os.path.exists(tci_path) else T_CAM_IMU)[:3, :3]
    stamp, _, accel = read_imu(os.path.join(args.run, "imu.txt"))
    paths = args.trajectories or [os.path.join(args.run, "kf_vo.txt")]

    print(f"{'trajectory':40s} {'span s':>7s} {'real tilt change':>17s} {'rotation gap':>13s} {'tilt error':>11s}")
    for path in paths:
        rows = np.loadtxt(path, comments="#", ndmin=2)
        t0, t1 = rows[0, 0], rows[-1, 0]
        w0 = (stamp >= t0) & (stamp <= t0 + args.window)
        w1 = (stamp >= t1 - args.window) & (stamp <= t1)
        if w0.sum() < 10 or w1.sum() < 10:
            print(f"{path}: the IMU does not cover both ends ({w0.sum()} and {w1.sum()} samples)")
            continue
        g0, g1 = R_cam_imu @ accel[w0].mean(axis=0), R_cam_imu @ accel[w1].mean(axis=0)
        R = from_tum(rows[0, 1:8])[:3, :3].T @ from_tum(rows[-1, 1:8])[:3, :3]
        name = os.path.relpath(path, args.run) if path.startswith(args.run) else path
        print(f"{name[-40:]:40s} {t1 - t0:7.1f} {angle_deg(g0, g1):16.2f}° {np.degrees(rotation_angle(R)):12.2f}° "
              f"{angle_deg(R.T @ g0, g1):10.2f}°")
        motion = (accel[w0].std(axis=0).max(), accel[w1].std(axis=0).max())
        if max(motion) > MOVING_ACCEL_STD:
            print(f"  warning: the camera was moving at the {'start' if motion[0] > MOVING_ACCEL_STD else 'end'} "
                  f"(accel std {motion[0]:.2f} / {motion[1]:.2f} m/s^2): the reference is only good to a degree or two")


if __name__ == "__main__":
    main()
