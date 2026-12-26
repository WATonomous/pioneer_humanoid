"""Local map and RGB-D pose refinement on synthetic points. No network and no GPU needed."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
import cv2  # noqa: E402

from slam_core.frontend.local_map import LocalMap  # noqa: E402
from slam_core.frontend.pose_estimation import refine_pose_rgbd  # noqa: E402

K = np.array([[520.0, 0, 320], [0, 520, 240], [0, 0, 1]])


def scene(n=300, seed=0):
    g = np.random.default_rng(seed)
    X = np.c_[g.uniform(-1, 1, n), g.uniform(-0.8, 0.8, n), g.uniform(2, 4, n)]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(np.array([0.02, -0.05, 0.01]))[0], [0.05, -0.02, 0.04]
    P = X @ T[:3, :3].T + T[:3, 3]
    d = g.normal(size=(n, 64)).astype(np.float32)
    return g, X, T, P[:, :2] / P[:, 2:] * 520 + [320, 240], P[:, 2], d / np.linalg.norm(d, axis=1, keepdims=True)


def test_refine_recovers_pose_despite_outliers_and_missing_depth():
    g, X, T, px, z, _ = scene()
    px[:30] += 40       # wrong matches
    z[30:100] = 0       # no depth
    got, err = refine_pose_rgbd(X, px, z, K, np.eye(4))
    assert np.abs(got - T).max() < 2e-3
    assert err[:30].min() > 10 and err[30:].max() < 1


def test_depth_makes_the_pose_better():
    g, X, T, px, z, _ = scene(40)
    px += g.normal(0, 1, px.shape)
    with_z = refine_pose_rgbd(X, px, z, K, np.eye(4))[0]
    without = refine_pose_rgbd(X, px, np.zeros(len(z)), K, np.eye(4))[0]
    assert np.linalg.norm((with_z - T)[:3, 3]) < np.linalg.norm((without - T)[:3, 3])


def test_match_finds_projected_points_only():
    _, X, T, px, z, d = scene()
    m = LocalMap()
    ids = m.add(X, z, d, 0)
    free = np.ones(len(X), bool)
    free[:10] = False                       # features already taken
    px[20:30] += 50                         # too far from the projection
    got_ids, got_f = m.match(T, K, (640, 480), px, d, free, ids[10:20])
    inside = np.all((px >= 0) & (px < (640, 480)), axis=1)
    expect = np.flatnonzero(inside)
    assert np.array_equal(got_ids, got_f)
    assert np.array_equal(np.sort(got_f), expect[expect >= 30])


def test_observe_averages_and_drop_old_renumbers():
    m = LocalMap(window=3)
    d = np.eye(3, 64, dtype=np.float32)
    ids = m.add(np.zeros((3, 3)), np.full(3, 2.0), d, 0)
    m.observe(ids[1:2], np.ones((1, 3)), np.array([2.0]), d[1:2], 2)
    assert np.allclose(m.X[1], 0.5)
    assert m.drop_old(np.array([-1, 0, 1, 2]), 3).tolist() == [-1, -1, 0, -1]
    assert len(m) == 1 and np.allclose(m.X[0], 0.5)
