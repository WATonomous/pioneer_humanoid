"""EuRoC MAV loader (ASL folder layout: stereo grayscale, nanosecond timestamps, IMU, ground truth; no depth sensor).

Depth comes from the stereo pair. Both images are rectified (warped so a point sits on the same pixel row in each),
StereoSGBM finds each pixel's left/right shift (disparity), and depth = fx * baseline / disparity. A Frame is the
rectified left image with that depth, so VO runs on EuRoC unchanged.

Rectification turns the left camera slightly, so every pose here is for the RECTIFIED left camera: the T_cam_imu the
backend needs and the ground truth from load_groundtruth both account for it. EuRoC's ground truth is the pose of the
body frame (the IMU on EuRoC) with the quaternion written w first; load_groundtruth turns it into TUM rows of the camera.

Layout read (root may be the sequence folder or its mav0 folder):
    mav0/cam0/data.csv, cam0/data/*.png, cam0/sensor.yaml     left camera
    mav0/cam1/...                                            right camera
    mav0/imu0/data.csv, imu0/sensor.yaml                     200 Hz IMU, gyro (rad/s) then accel (m/s^2)
    mav0/state_groundtruth_estimate0/data.csv                body pose in the world, quaternion w x y z
"""
import os
from dataclasses import dataclass

import cv2
import numpy as np
import yaml

from slam_core.backend.imu_fusion.preintegration import ImuNoise
from slam_core.types.frame import Frame
from slam_core.types.pose import inv_T, make_T, quat_to_rot, to_tum

NS = 1e-9


def _mav0(root):
    return os.path.join(root, "mav0") if os.path.isdir(os.path.join(root, "mav0")) else root


# EuRoC sensor.yaml files start with OpenCV's "%YAML:1.0" line, which PyYAML refuses; the rest is plain YAML
def read_sensor_yaml(path):
    with open(path) as f:
        return yaml.safe_load("\n".join(line for line in f.read().splitlines() if not line.startswith("%YAML")))


def _T_BS(sensor):
    d = sensor["T_BS"]
    return np.array(d["data"], dtype=float).reshape(d["rows"], d["cols"])


def _camera(sensor):
    fu, fv, cu, cv = sensor["intrinsics"]
    if sensor.get("distortion_model", "radial-tangential") != "radial-tangential":
        raise ValueError(f"unsupported distortion model {sensor['distortion_model']}")
    return np.array([[fu, 0, cu], [0, fv, cv], [0, 0, 1]]), np.array(sensor["distortion_coefficients"], dtype=float)


# Data rows of a EuRoC csv (the header line starts with #)
def _rows(path):
    with open(path) as f:
        return [line.strip().split(",") for line in f if line.strip() and not line.startswith("#")]


@dataclass
class StereoCalibration:
    K: np.ndarray           # 3x3 intrinsics of the rectified left camera (no distortion left)
    baseline: float         # m, between the rectified cameras, along the rectified x axis
    size: tuple             # (width, height)
    maps: tuple             # cv2.remap maps: (left x, left y, right x, right y)
    R1: np.ndarray          # raw left camera -> rectified left camera (points: X_rect = R1 @ X_cam0)
    R2: np.ndarray          # raw right camera -> rectified right camera
    T_B_cam: np.ndarray     # 4x4 pose of the rectified left camera in the body frame
    T_cam_imu: np.ndarray   # 4x4 pose of the IMU in the rectified left camera (the backend's T_cam_imu)


def stereo_calibration(root):
    mav = _mav0(root)
    s0, s1 = (read_sensor_yaml(os.path.join(mav, c, "sensor.yaml")) for c in ("cam0", "cam1"))
    s_imu = read_sensor_yaml(os.path.join(mav, "imu0", "sensor.yaml"))
    (K0, d0), (K1, d1) = _camera(s0), _camera(s1)
    size = tuple(s0["resolution"])
    T_B_c0, T_B_c1 = _T_BS(s0), _T_BS(s1)
    T_c1_c0 = inv_T(T_B_c1) @ T_B_c0                         # points from the left camera into the right one
    R1, R2, P1, P2, _, _, _ = cv2.stereoRectify(K0, d0, K1, d1, size, T_c1_c0[:3, :3], T_c1_c0[:3, 3:],
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    maps = (*cv2.initUndistortRectifyMap(K0, d0, R1, P1, size, cv2.CV_32FC1),
            *cv2.initUndistortRectifyMap(K1, d1, R2, P2, size, cv2.CV_32FC1))
    T_B_cam = T_B_c0 @ make_T(R1.T)                          # the rectified camera is the raw one turned by R1
    return StereoCalibration(K=P1[:3, :3].copy(), baseline=float(-P2[0, 3] / P2[0, 0]), size=size, maps=maps,
                             R1=R1, R2=R2, T_B_cam=T_B_cam, T_cam_imu=inv_T(T_B_cam) @ _T_BS(s_imu))


# Depth (float32 m, 0 = none) of the rectified left image from the rectified pair
def stereo_depth(left, right, fx, baseline, num_disparities=64, block_size=5):
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=num_disparities, blockSize=block_size,
                                 P1=8 * block_size**2, P2=32 * block_size**2, disp12MaxDiff=1, uniquenessRatio=10,
                                 speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM)
    disparity = sgbm.compute(left, right).astype(np.float32) / 16.0     # SGBM returns 16 x the disparity
    depth = np.zeros_like(disparity)
    valid = disparity > 1.0                 # below 1 px the depth is too far and too uncertain to use
    depth[valid] = fx * baseline / disparity[valid]
    return depth


class EuRoCDataset:
    """Iterate a EuRoC sequence as Frames: the rectified left image with its stereo depth."""

    # Pairs every left image with the right image closest in time (EuRoC's cameras are triggered together)
    def __init__(self, root, max_dt=0.002, num_disparities=64, block_size=5):
        self.mav = _mav0(root)
        self.calib = stereo_calibration(root)
        self.num_disparities, self.block_size = num_disparities, block_size
        left, right = (_rows(os.path.join(self.mav, c, "data.csv")) for c in ("cam0", "cam1"))
        right_t = np.array([int(r[0]) for r in right])
        self.pairs = []     # (stamp s, left file, right file)
        for r in left:
            t = int(r[0])
            j = int(np.argmin(np.abs(right_t - t)))
            if abs(right_t[j] - t) * NS <= max_dt:
                self.pairs.append((t * NS, r[1], right[j][1]))

    @property
    def K(self):
        return self.calib.K

    @property
    def T_cam_imu(self):
        return self.calib.T_cam_imu

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        t, fl, fr = self.pairs[i]
        raw = [cv2.imread(os.path.join(self.mav, c, "data", f), cv2.IMREAD_GRAYSCALE) for c, f in (("cam0", fl), ("cam1", fr))]
        if raw[0] is None or raw[1] is None:
            raise FileNotFoundError(f"frame {i}: could not read {fl} / {fr}")
        lx, ly, rx, ry = self.calib.maps
        left = cv2.remap(raw[0], lx, ly, cv2.INTER_LINEAR)
        right = cv2.remap(raw[1], rx, ry, cv2.INTER_LINEAR)
        depth = stereo_depth(left, right, self.K[0, 0], self.calib.baseline, self.num_disparities, self.block_size)
        return Frame(stamp=t, image=left, depth=depth, K=self.K, dist=np.zeros(5), seq=i)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


# The IMU as the backend takes it: stamp (N,) s, gyro (N, 3) rad/s, accel (N, 3) m/s^2, in the IMU frame
def load_imu(root):
    rows = _rows(os.path.join(_mav0(root), "imu0", "data.csv"))
    stamp = np.array([int(r[0]) for r in rows]) * NS          # int first: ns stamps lose digits as floats
    values = np.array([r[1:7] for r in rows], dtype=float)
    return stamp, values[:, :3], values[:, 3:]


# The IMU's four noise terms from imu0/sensor.yaml (EuRoC's own values, as given: not inflated)
def load_imu_noise(root):
    s = read_sensor_yaml(os.path.join(_mav0(root), "imu0", "sensor.yaml"))
    return ImuNoise(gyro_noise=s["gyroscope_noise_density"], accel_noise=s["accelerometer_noise_density"],
                    gyro_random_walk=s["gyroscope_random_walk"], accel_random_walk=s["accelerometer_random_walk"])


# Ground truth as TUM rows (stamp tx ty tz qx qy qz qw) of the rectified left camera in the world, for ATE
def load_groundtruth(root):
    rows = _rows(os.path.join(_mav0(root), "state_groundtruth_estimate0", "data.csv"))
    T_B_cam = stereo_calibration(root).T_B_cam
    out = []
    for r in rows:
        p, (qw, qx, qy, qz) = np.array(r[1:4], dtype=float), np.array(r[4:8], dtype=float)
        T_world_B = make_T(quat_to_rot([qx, qy, qz, qw]), p)
        out.append(np.concatenate([[int(r[0]) * NS], to_tum(T_world_B @ T_B_cam)]))
    return np.array(out)
