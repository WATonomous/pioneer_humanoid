"""Gyro prediction and the known-rotation fallback on synthetic data. No network and no GPU needed."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
import cv2  # noqa: E402

from slam_core.frontend.gyro import GyroPredictor  # noqa: E402
from slam_core.frontend.pose_estimation import estimate_translation  # noqa: E402

K = np.array([[520.0, 0, 320], [0, 520, 240], [0, 0, 1]])


def angle_deg(R):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))


def rot(*w):
    return cv2.Rodrigues(np.array(w, float))[0]


def test_between_integrates_in_the_camera_frame():
    t = np.arange(0, 1, 0.005)
    R_cam_imu = rot(0.3, -1.2, 0.5)
    w_cam = np.array([0.4, -0.8, 0.2])
    g = GyroPredictor(t, np.tile(R_cam_imu.T @ w_cam, (len(t), 1)), R_cam_imu)
    # stamps between samples; the camera at t1 seen from t0
    assert angle_deg(g.between(0.1012, 0.1346).T @ rot(*(w_cam * 0.0334))) < 1e-6


def test_between_needs_imu_data_over_the_whole_interval():
    t = np.arange(0, 1, 0.005)
    g = GyroPredictor(t, np.zeros((len(t), 3)), np.eye(3))
    assert g.between(-0.01, 0.02) is None
    assert g.between(0.99, 1.02) is None
    assert g.between(0.5, 0.5) is None


def test_learns_a_constant_bias_but_ignores_a_wrong_pose():
    t, bias = np.arange(0, 20, 0.005), np.array([0.004, -0.01, 0.006])
    g = GyroPredictor(t, np.tile(bias, (len(t), 1)), np.eye(3))
    for a in np.arange(0, 15, 0.033):       # the camera stands still
        g.learn(g.between(a, a + 0.033), np.eye(3), 0.033)
    # not exact: cv2.Rodrigues rounds rotations below ~1e-5 rad to zero
    assert np.abs(g.bias - bias).max() < 5e-4
    g.learn(g.between(16, 16.033), rot(0, 0.2, 0), 0.033)
    assert np.abs(g.bias - bias).max() < 5e-4


def scene(n, seed=0):
    g = np.random.default_rng(seed)
    X = np.c_[g.uniform(-1, 1, n), g.uniform(-0.8, 0.8, n), g.uniform(2, 4, n)]
    R, t = rot(0.02, -0.1, 0.01), np.array([0.05, -0.02, 0.04])
    P = X @ R.T + t
    return g, X, R, t, P[:, :2] / P[:, 2:] * 520 + [320, 240], P[:, 2]


def test_translation_from_mostly_wrong_matches():
    g, X, R, t, px, z = scene(60)
    px[:42] += g.uniform(30, 120, (42, 2))      # 70% wrong
    z[42:48] = 0                                # and some without depth
    res = estimate_translation(X, px, z, K, R)
    assert res.ok and np.abs(res.T[:3, 3] - t).max() < 1e-6
    assert set(res.inliers) == set(range(42, 60))


def test_translation_refuses_too_few_matches_or_a_jump():
    g, X, R, t, px, z = scene(60)
    assert not estimate_translation(X[:8], px[:8], z[:8], K, R).ok
    assert not estimate_translation(X, px, z, K, R, max_trans_m=0.01).ok
    assert not estimate_translation(X, px + g.uniform(-200, 200, px.shape), z, K, R).ok
