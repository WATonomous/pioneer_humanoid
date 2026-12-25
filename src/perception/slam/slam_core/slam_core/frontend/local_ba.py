"""Local bundle adjustment: refines recent keyframe poses and the 3D points they share. Numpy only."""
import numpy as np
from .pose_estimation import BF, HUBER


def skew(v):
    z = np.zeros(len(v))
    return np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3)


def exp_so3(w):
    a = np.linalg.norm(w)
    k = skew(np.asarray(w)[None])[0]
    if a < 1e-9:
        return np.eye(3) + k
    return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / a ** 2 * k @ k


def residuals(R, t, X, px, z, K, jac=True):
    """Error of each observation in (u, v, disparity) px, and with jac also its derivative by the point in the camera.
    R, t: (M, 3, 3), (M, 3) world -> camera, one per observation. z: measured depth, 0 = none."""
    P = np.einsum("nij,nj->ni", R, X) + t
    iz = 1.0 / np.maximum(P[:, 2], 1e-3)
    fx, fy = K[0, 0], K[1, 1]
    has = z > 0
    r = np.stack([fx * P[:, 0] * iz + K[0, 2] - px[:, 0], fy * P[:, 1] * iz + K[1, 2] - px[:, 1],
                  np.where(has, BF * iz - BF / np.where(has, z, 1), 0)], 1)
    if not jac:
        return r
    J = np.zeros((len(X), 3, 3))
    J[:, 0, 0], J[:, 0, 2] = fx * iz, -fx * P[:, 0] * iz ** 2
    J[:, 1, 1], J[:, 1, 2] = fy * iz, -fy * P[:, 1] * iz ** 2
    J[:, 2, 2] = np.where(has, -BF * iz ** 2, 0)
    return r, J, P


def huber(r):
    """Weight of each residual, and the total cost."""
    e = np.linalg.norm(r, axis=1)
    return np.where(e <= HUBER, 1.0, HUBER / np.maximum(e, 1e-9)), np.where(e <= HUBER, e ** 2, 2 * HUBER * e - HUBER ** 2).sum()


def bundle_adjust(Ts, X, cam, pt, px, z, K, n_fixed=2, iters=6):
    """Ts: (C, 4, 4) world -> camera, X: (N, 3), observations cam/pt/px/z. The first n_fixed cameras stay put.
    Returns (Ts, X, residual norm of each observation). Levenberg-Marquardt: every step first solves for the cameras alone
    (the points are eliminated, since each one is a small 3x3 problem once the cameras are known), then for the points."""
    Ts, X, C, N = Ts.copy(), X.copy(), len(Ts), len(X)
    F, lam = C - n_fixed, 1e-4
    c = cam - n_fixed
    free = np.flatnonzero(c >= 0)

    def cost(Ts, X):
        return huber(residuals(Ts[cam, :3, :3], Ts[cam, :3, 3], X[pt], px, z, K, False))[1]
    best = cost(Ts, X)
    for _ in range(iters):
        R = Ts[cam, :3, :3]
        r, J, P = residuals(R, Ts[cam, :3, 3], X[pt], px, z, K)
        w, _ = huber(r)
        Jx = J @ R
        Jp = np.concatenate([-J @ skew(P), J], 2)
        wJx = w[:, None, None] * Jx
        V, gx = np.zeros((N, 3, 3)), np.zeros((N, 3))
        np.add.at(V, pt, np.einsum("nki,nkj->nij", wJx, Jx))
        np.add.at(gx, pt, np.einsum("nki,nk->ni", wJx, r))
        U, gp, W = np.zeros((F, 6, 6)), np.zeros((F, 6)), np.zeros((N, F, 6, 3))
        wJp = w[free, None, None] * Jp[free]
        np.add.at(U, c[free], np.einsum("nki,nkj->nij", wJp, Jp[free]))
        np.add.at(gp, c[free], np.einsum("nki,nk->ni", wJp, r[free]))
        W[pt[free], c[free]] = np.einsum("nki,nkj->nij", wJp, Jx[free])      # each camera sees a point once
        Vi = np.linalg.inv(V + lam * np.einsum("nii->n", V)[:, None, None] * np.eye(3) + 1e-9 * np.eye(3))
        Wf = W.reshape(N, 6 * F, 3)
        WV = Wf @ Vi
        A = -np.tensordot(WV, Wf, ([0, 2], [0, 2]))
        for k in range(F):
            A[6 * k:6 * k + 6, 6 * k:6 * k + 6] += U[k] * (1 + lam * np.eye(6))
        dp = np.linalg.solve(A + 1e-9 * np.eye(6 * F), -gp.ravel() + np.einsum("nij,nj->i", WV, gx))
        dx = np.einsum("nij,nj->ni", Vi, -gx - np.einsum("nij,i->nj", Wf, dp))
        T2 = Ts.copy()
        for k, d in enumerate(dp.reshape(F, 6)):
            D = np.eye(4)
            D[:3, :3], D[:3, 3] = exp_so3(d[:3]), d[3:]
            T2[k + n_fixed] = D @ T2[k + n_fixed]
        new = cost(T2, X + dx)
        if new >= best:
            lam *= 10
            continue
        done = best - new < 1e-3 * best
        Ts, X, best, lam = T2, X + dx, new, lam / 5
        if done:
            break
    return Ts, X, np.linalg.norm(residuals(Ts[cam, :3, :3], Ts[cam, :3, 3], X[pt], px, z, K, False), axis=1)
