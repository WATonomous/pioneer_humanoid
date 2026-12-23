"""Synthetic camera motion, VO keyframes and ideal D455 IMU readings for the backend's IMU tests (from PR #625).

A smooth, known camera motion is made up. From it come the VO measurements (with a slow pitch drift, the kind of error
the IMU should remove) and the IMU readings an ideal D455 IMU would give, mounted at the Kalibr T_CAM_IMU (so the lever
arm is exercised too).
"""
import gtsam
import numpy as np

from slam_core.backend.imu_fusion.preintegration import GRAVITY, T_CAM_IMU
from slam_core.types import Keyframe
from slam_core.types.pose import covariance_from_sigmas

KF_DT = 0.2            # s between keyframes
IMU_RATE = 200.0       # Hz, as the D455
N_KEYFRAMES = 250      # longer than the 139 where Cholesky failed on a real recording
TILT0 = np.radians(15.0)        # camera pitched at keyframe 0
PITCH_DRIFT = np.radians(0.1)   # VO error per keyframe step; 25 deg after 250 steps
G_WORLD = np.array([0.0, GRAVITY, 0.0])   # world frame: y down, as the backend's levelled frame


def rot_x(a):
    return gtsam.Rot3.Rx(a).matrix()


def rot_y(a):
    return gtsam.Rot3.Ry(a).matrix()


def rot_z(a):
    return gtsam.Rot3.Rz(a).matrix()


# True camera pose in the world (y down) at time t. At t = 0 it is a pure tilt at the origin,
# so the backend's levelled frame (which keeps keyframe 0's yaw and position) is this world frame.
def T_world_cam(t):
    T = np.eye(4)
    yaw = 0.6 * np.sin(0.25 * t)                       # turning left and right about vertical
    pitch = TILT0 + 0.05 * np.sin(0.7 * t)             # nodding
    roll = 0.05 * np.sin(0.9 * t)
    T[:3, :3] = rot_y(yaw) @ rot_x(pitch) @ rot_z(roll)
    T[:3, 3] = [0.4 * np.sin(0.3 * t),                 # side to side
                0.03 * np.sin(1.3 * t),                # bobbing
                0.25 * t + 0.1 * np.sin(0.5 * t)]      # walking forward, ~0.3 m/s
    return T


def T_world_imu(t):
    return T_world_cam(t) @ T_CAM_IMU


# What an ideal IMU reads at time t: angular velocity and specific force, both in the IMU frame
def imu_reading(t, h=1e-3):
    R = T_world_imu(t)[:3, :3]
    R_prev, R_next = T_world_imu(t - h)[:3, :3], T_world_imu(t + h)[:3, :3]
    gyro = gtsam.Rot3.Logmap(gtsam.Rot3(R_prev.T @ R_next)) / (2 * h)
    p_prev, p_now, p_next = (T_world_imu(s)[:3, 3] for s in (t - h, t, t + h))
    accel_world = (p_next - 2 * p_now + p_prev) / h**2
    accel = R.T @ (accel_world - G_WORLD)   # at rest this is [0, -9.81, 0], as the D455 reports
    return gyro, accel


def make_imu(t_end):
    stamp = np.arange(-0.05, t_end + 0.05, 1.0 / IMU_RATE)
    readings = [imu_reading(t) for t in stamp]
    return stamp, np.array([g for g, _ in readings]), np.array([a for _, a in readings])


# Keyframes as VO would send them: relative poses from the truth plus a pitch drift each step
def make_keyframes(n=N_KEYFRAMES):
    drift = np.eye(4)
    drift[:3, :3] = rot_x(PITCH_DRIFT)
    truth = [T_world_cam(k * KF_DT) for k in range(n)]
    keyframes, T_odom = [], np.eye(4)
    for k in range(n):
        T_prev_kf = np.eye(4) if k == 0 else np.linalg.inv(truth[k - 1]) @ truth[k] @ drift
        T_odom = T_odom @ T_prev_kf
        keyframes.append(Keyframe(id=k, prev_id=k - 1, stamp=k * KF_DT, T_prev_kf=T_prev_kf,
                                  covariance=covariance_from_sigmas(0.01, 0.02), T_odom_kf=T_odom))
    return keyframes, truth


# Angle (deg) between where each pose thinks "down" is and where it really is: roll/pitch error only
def tilt_error_deg(T_est, T_true):
    down_est = T_est[:3, :3].T @ np.array([0.0, 1.0, 0.0])
    down_true = T_true[:3, :3].T @ np.array([0.0, 1.0, 0.0])
    return np.degrees(np.arccos(np.clip(down_est @ down_true, -1.0, 1.0)))
