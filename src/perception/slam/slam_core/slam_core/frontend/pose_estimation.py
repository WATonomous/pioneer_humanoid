"""PnP RANSAC and refinement."""
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
# instead of returning 5 loose values, we return one object with named feilds
class PoseResult:
    T: np.ndarray        # 4x4, maps reference-camera points into the current camera
    inliers: np.ndarray  # indices into the input points
    ok: bool             # passed every sanity check
    reason: str = ""     # why it was rejected, if it was
    ratio: float = 0.0   # inliers / points

# 3D points, their matched pixels, intrinsics, and the image size. Everything after * is tuning


def estimate_pose(X, pts, K, image_size, *, reproj_px=2.0, iters=200,
                  min_inliers=30, min_ratio=0.30, min_cells=6,
                  max_trans_m=0.3, max_rot_deg=30.0):

    # if there are not enough points for PnP + RANSAC to use to run then we bail
    if len(X) < 6:
        return PoseResult(np.eye(4), np.empty(0, int), False, "too few points")

    # Solving PnP + RANSAC. P3P needs 4 points per try instead of 5 and is about twice as fast as the default solver
    X, pts = X.astype(np.float64), pts.astype(np.float64)
    success, rvec, tvec, inl = cv2.solvePnPRansac(
        X, pts, K, None, iterationsCount=iters, reprojectionError=reproj_px, confidence=0.999, flags=cv2.SOLVEPNP_P3P)

    # if the RANSAC can't find any pose then it bails
    if not success or inl is None:
        return PoseResult(np.eye(4), np.empty(0, int), False, "ransaac failed")

    # returns the inlier indices in an awkward (N, 1) shape, and ravel() flattens them to a plain list.
    # Then rvec and tvec get turned into one 4x4 matrix T
    inl = inl.ravel()

    # RANSAC's pose is rough: minimize the reprojection error over the inliers, then twice more after picking the
    # inliers again with the better pose
    rvec, tvec = cv2.solvePnPRefineLM(X[inl], pts[inl], K, None, rvec, tvec)
    for _ in range(2):
        err = np.linalg.norm(cv2.projectPoints(X, rvec, tvec, K, None)[0].reshape(-1, 2) - pts, axis=1)
        better = np.flatnonzero(err < reproj_px)
        if len(better) < 6:
            break
        inl = better
        rvec, tvec = cv2.solvePnPRefineLM(X[inl], pts[inl], K, None, rvec, tvec)

    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.ravel()
    ratio = len(inl) / len(X)

    # spread: how many cells of a 4x4 grid over the image contain an inlier
    w, h = image_size
    cells = {(int(4 * x / w), int(4 * y / h)) for x, y in pts[inl]}
    trans = np.linalg.norm(tvec)
    angle = np.degrees(np.linalg.norm(rvec))

    # sanity checks
    reason = ""
    if len(inl) < min_inliers:
        reason = f"{len(inl)} inliers < {min_inliers}"
    elif ratio < min_ratio:
        reason = f"inlier ratio {ratio:.0%} < {min_ratio:.0%}"
    elif len(cells) < min_cells:
        reason = f"inliers in only {len(cells)}/16 cells"
    elif trans > max_trans_m:
        reason = f"jump of {trans:.2f} m"
    elif angle > max_rot_deg:
        reason = f"turn of {angle:.0f} deg"
    return PoseResult(T, inl, reason == "", reason, ratio)


BF = 120.0    # turns depth into a stereo-like disparity in px, whose noise is about the same at any depth
HUBER = 2.45  # residuals above this (px) count less and less: about 5% of the good ones


def refine_pose_rgbd(X, px, z, K, T, iters=8):
    """Refines T (4x4, reference points -> camera) using the pixels and also the depth the camera measured there.

    X: (N, 3) points, px: (N, 2) undistorted pixels, z: (N,) measured depth in m, 0 = none.
    Returns (T, error of each point in px). Gauss-Newton with a Huber loss on (u, v, disparity).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    has_z = z > 0
    disparity = BF / np.where(has_z, z, 1.0)

    def residuals(T):
        P = X @ T[:3, :3].T + T[:3, 3]
        iz = 1.0 / np.maximum(P[:, 2], 1e-3)
        r = np.stack([fx * P[:, 0] * iz + cx - px[:, 0], fy * P[:, 1] * iz + cy - px[:, 1],
                      np.where(has_z, BF * iz - disparity, 0.0)], axis=1)
        return P, iz, r, np.linalg.norm(r, axis=1)

    for _ in range(iters):
        P, iz, r, err = residuals(T)
        w = np.where(err <= HUBER, 1.0, HUBER / np.maximum(err, 1e-9))
        # derivative of r by the point in the camera, then by a small camera rotation and translation
        J = np.zeros((len(X), 3, 6))
        J[:, 0, 3], J[:, 0, 5] = fx * iz, -fx * P[:, 0] * iz ** 2
        J[:, 1, 4], J[:, 1, 5] = fy * iz, -fy * P[:, 1] * iz ** 2
        J[:, 2, 5] = np.where(has_z, -BF * iz ** 2, 0.0)
        J[:, :, :3] = np.cross(P[:, None, :], J[:, :, 3:])
        A = np.einsum("n,nki,nkj->ij", w, J, J) + 1e-6 * np.eye(6)
        step = -np.linalg.solve(A, np.einsum("n,nki,nk->i", w, J, r))
        dT = np.eye(4)
        dT[:3, :3], dT[:3, 3] = cv2.Rodrigues(step[:3])[0], step[3:]
        T = dT @ T
        if np.linalg.norm(step) < 1e-6:
            break
    return T, residuals(T)[3]


# Camera translation when its rotation is already known (from the gyro). X: reference points, R: reference -> camera.
# Every match with depth gives the translation by itself, so far fewer good matches are enough than for a full PnP
def estimate_translation(X, px, z, K, R, *, reproj_px=4.0, min_inliers=10, max_trans_m=0.3):
    fail = PoseResult(np.eye(4), np.empty(0, int), False, "too few matches for the gyro fallback")
    has = np.flatnonzero(z > 0)
    if len(has) < min_inliers:
        return fail
    seen = np.stack([(px[has, 0] - K[0, 2]) * z[has] / K[0, 0], (px[has, 1] - K[1, 2]) * z[has] / K[1, 1], z[has]], 1)
    Xr = X @ R.T
    ts = seen - Xr[has]                                                  # one candidate per match
    P = Xr[None] + ts[:, None]
    uv = P[..., :2] / np.maximum(P[..., 2:], 1e-3) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    good = np.linalg.norm(uv - px[None], axis=2) < reproj_px
    good[:, has] &= np.abs(P[:, has, 2] - z[has]) < 0.05 * z[has]
    best = good[np.argmax(good.sum(1))]
    if best.sum() < min_inliers:
        return fail
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.median(ts[best[has]], axis=0) if best[has].any() else ts[np.argmax(good.sum(1))]
    ok = np.linalg.norm(T[:3, 3]) <= max_trans_m
    return PoseResult(T, np.flatnonzero(best), ok, "" if ok else "gyro fallback: jump", best.mean())
