"""Local bundle adjustment on synthetic keyframes. No network and no GPU needed."""
import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

from slam_core.frontend.local_ba import bundle_adjust, exp_so3, residuals  # noqa: E402
from slam_core.frontend.local_map import LocalMap  # noqa: E402

K = np.array([[520.0, 0, 320], [0, 520, 240], [0, 0, 1]])


def scene(n_cam=6, n=150, noise_px=0.3, seed=0):
    g = np.random.default_rng(seed)
    X = np.c_[g.uniform(-1, 1, n), g.uniform(-0.8, 0.8, n), g.uniform(2, 4, n)]
    Ts = np.tile(np.eye(4), (n_cam, 1, 1))      # world -> camera
    for i in range(n_cam):
        Ts[i, :3, :3], Ts[i, :3, 3] = exp_so3([0.01 * i, -0.03 * i, 0]), [-0.05 * i, 0.01 * i, 0]
    cam, pt = np.repeat(np.arange(n_cam), n), np.tile(np.arange(n), n_cam)
    P = np.einsum("nij,nj->ni", Ts[cam, :3, :3], X[pt]) + Ts[cam, :3, 3]
    px = P[:, :2] / P[:, 2:] * 520 + [320, 240] + g.normal(0, noise_px, (len(P), 2))
    return g, X, Ts, cam, pt, px, P[:, 2].copy()


def perturb(g, Ts, first):
    bad = Ts.copy()
    for i in range(first, len(Ts)):
        bad[i, :3, :3] = exp_so3(g.normal(0, 0.01, 3)) @ bad[i, :3, :3]
        bad[i, :3, 3] += g.normal(0, 0.02, 3)
    return bad


def test_jacobian_matches_numbers():
    _, X, Ts, cam, pt, px, z = scene(2, 20)
    R, t, X = Ts[cam, :3, :3], Ts[cam, :3, 3], X[pt] + 0.01
    J = residuals(R, t, X, px, z, K)[1]
    for k in range(3):      # moving the camera's translation moves the point in the camera
        d = np.eye(3)[k] * 1e-6
        num = (residuals(R, t + d, X, px, z, K, False) - residuals(R, t - d, X, px, z, K, False)) / 2e-6
        assert np.abs(num - J[:, :, k]).max() < 1e-3


def test_recovers_poses_and_points_despite_wrong_matches():
    g, X, Ts, cam, pt, px, z = scene()
    wrong = g.random(len(px)) < 0.05
    px[wrong] += 40
    z[::7] = 0      # no depth
    bad = perturb(g, Ts, 2)
    got, Xg, err = bundle_adjust(bad, X + g.normal(0, 0.02, X.shape), cam, pt, px, z, K, iters=15)
    assert np.array_equal(got[:2], bad[:2])     # the first two stay put
    assert np.abs(got[:, :3, 3] - Ts[:, :3, 3]).max() < 4e-3 < np.abs(bad[:, :3, 3] - Ts[:, :3, 3]).max()
    assert np.median(np.linalg.norm(Xg - X, axis=1)) < 5e-3
    assert err[wrong].min() > 5 > np.percentile(err[~wrong], 99)


def test_map_adjust_updates_keyframes_and_drops_wrong_sightings():
    g, X, Ts, cam, pt, px, z = scene()
    m, n = LocalMap(), len(X)
    bad = perturb(g, Ts, 2)
    px[3 * n + 5] += 60
    m.add(X.copy(), z[:n], np.zeros((n, 64), np.float32), 0)
    lone = m.add(np.ones((1, 3)), np.ones(1), np.zeros((1, 64), np.float32), 5)     # only the last keyframe sees it
    for i in range(6):
        ids, p, d = np.arange(n), px[cam == i], z[cam == i]
        if i == 5:
            ids, p, d = np.r_[ids, lone], np.vstack([p, [[1, 1]]]), np.r_[d, 1.0]
        m.add_keyframe(np.linalg.inv(bad[i]), ids, p, d)
    m.adjust(K)
    T = np.stack([k["T"] for k in m.kfs])
    assert np.abs(T - np.linalg.inv(Ts)).max() < 5e-3
    assert m.kfs[3]["ids"][5] == -1 and m.kfs[4]["ids"][5] == 5
    D = T[5] @ bad[5]       # the lone point moved along with its keyframe
    assert np.allclose(m.X[lone[0]], D[:3, :3] @ np.ones(3) + D[:3, 3])


def test_map_adjust_waits_for_enough_keyframes_and_clear_forgets_them():
    m = LocalMap()
    m.add_keyframe(np.eye(4), np.full(4, -1), np.zeros((4, 2)), np.zeros(4))
    m.adjust(K)
    assert np.array_equal(m.kfs[0]["T"], np.eye(4))
    m.clear()
    assert m.kfs == []
