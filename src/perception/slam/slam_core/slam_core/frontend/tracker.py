"""VOCore: Frame in, pose + stats + optional keyframe out. Tracking-loss detection and recovery."""
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from slam_core.types.keyframe import Keyframe
from .features import FeatureExtractor, Features
from .local_map import LocalMap
from .matching import Matcher
from .pose_estimation import estimate_pose, estimate_translation, refine_pose_rgbd

MAX_GYRO_ERR_DEG = 3.0   # a pose whose rotation is further than this from the gyro's is a wrong pose
MAX_POINT_ERR_PX = 3.5   # a map point further than this from where it was seen is a wrong match


def undistort(pts, K, dist):
    # Raw pixels to pizels of an ideal pinhole camera with same K
    if len(pts) == 0 or not np.any(dist):
        return pts.astype(np.float64)
    return cv2.undistortPoints(pts.reshape(-1, 1, 2).astype(np.float64), K, dist, P=K).reshape(-1, 2)


def depth_at(depth, pts):
    # Depth at each raw pixel
    h, w = depth.shape
    u = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return depth[v, u]


def back_project(pts, z, K):
    # Undistorted pizels and depth to points on a camera frame
    x = (pts[:, 0] - K[0, 2]) * z / K[0, 0]
    y = (pts[:, 1] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


@dataclass
class TrackResult:
    ok: bool                             # pose is trustworthy (passed the checks)
    T_odom_cur: np.ndarray               # 4x4; the last good pose if not ok
    reason: str = ""                     # why tracking failed, if it did
    n_matches: int = 0
    n_inliers: int = 0
    keyframe: Optional[Keyframe] = None  # set when this frame became a new keyframe


# Placeholder VO uncertainty: (0.01 rad)^2 rotation, (1 cm)^2 translation, GTSAM order
# (rx ry rz tx ty tz). TODO FE-17: replace with the covariance from the final Hessian.
COV_PLACEHOLDER = np.diag([1e-4] * 3 + [1e-4] * 3)


class Tracker:
    # Visual odometry: match every frame to the current keyframe, then refine its pose on the local map: the points of the
    # last keyframes, plus the frame's own depth. Every new keyframe runs a local bundle adjustment over the last ones
    def __init__(self, extractor=None, *, kf_min_inliers=100, kf_max_trans=0.15,
                 kf_max_rot_deg=15.0, max_lost=5, pose_kwargs=None, gyro=None):
        self.extractor = extractor or FeatureExtractor()
        self.matcher = Matcher(self.extractor)
        self.kf_min_inliers = kf_min_inliers  # fewer inliers than this -> new keyframe
        self.kf_max_trans = kf_max_trans      # m moved from the keyframe -> new keyframe
        self.kf_max_rot_deg = kf_max_rot_deg  # deg turned from the keyframe -> new keyframe
        self.max_lost = max_lost              # failed frames in a row before restarting
        self.pose_kwargs = pose_kwargs or {}  # passed to estimate_pose (thresholds)
        self.kf = None          # current keyframe: frame, features, 3D points, valid mask
        self.kf_id = -1
        self.T_odom_kf = np.eye(4)
        self.T_odom_cur = np.eye(4)
        self.n_lost = 0
        self.map = LocalMap()
        self.gyro = gyro        # GyroPredictor, optional: rotation between frames
        self.stamp = None       # of the last frame, tracked or not
        self.R_pred = None      # camera rotation in odom that the gyro predicts for this frame
        self.n_gyro = 0         # frames whose rotation came from the gyro
        self.last = None  # (frame, features, T_odom, n_inliers, map point of each feature) of the last tracked frame
        self.vel = np.eye(4)
        loose_min_ratio = 0.15
        self.loose_min_ratio = loose_min_ratio

    def _set_keyframe(self, frame, feats, T_odom_frame, T_prev_kf, n_inliers, seen=None, gap=False):
        # Make `frame` the new tracking reference and return its Keyframe message
        # seen: map point of each feature, -1 = none (from _track)
        z = depth_at(frame.depth, feats.keypoints)
        valid = z > 0
        px = undistort(feats.keypoints, frame.K, frame.dist)
        points = back_project(px, z, frame.K)

        prev_id = self.kf_id
        self.kf_id += 1
        ids = self._update_map(points, valid, feats.descriptors, T_odom_frame, seen, gap)
        self.map.add_keyframe(T_odom_frame, ids, px, np.where(valid, z, 0.0))
        self.map.adjust(frame.K)        # moves the last keyframes and their points
        T_odom_frame, ids = self.map.kfs[-1]["T"].copy(), self.map.kfs[-1]["ids"]
        if len(self.map.kfs) > 1:
            T_prev_kf = np.linalg.inv(self.map.kfs[-2]["T"]) @ T_odom_frame
        in_map = np.zeros_like(points)
        in_map[ids >= 0] = (self.map.X[ids[ids >= 0]] - T_odom_frame[:3, 3]) @ T_odom_frame[:3, :3]
        self.kf = dict(frame=frame, feats=feats, points=in_map, valid=ids >= 0, ids=ids)
        self.T_odom_kf = T_odom_frame

        cov = COV_PLACEHOLDER * (1e4 if gap else 1.0)  # a tracking gap is just a guess
        return Keyframe(
            id=self.kf_id, prev_id=prev_id, stamp=frame.stamp,
            T_prev_kf=T_prev_kf, covariance=cov, T_odom_kf=T_odom_frame,
            tracking_gap=gap, n_inliers=n_inliers,
            keypoints=feats.keypoints[valid].astype(np.float32),
            descriptors=feats.descriptors[valid],
            points_3d=points[valid].astype(np.float32))

    # Adds the keyframe's points to the local map. Returns the map point of each feature (-1 = none)
    def _update_map(self, points, valid, desc, T, seen, gap):
        if gap:
            self.map.clear()    # the pose is a guess, so old points would not line up with new ones
        if seen is None or gap:
            seen = np.full(len(points), -1)
        ids = self.map.drop_old(seen, self.kf_id)
        X, z = points @ T[:3, :3].T + T[:3, 3], points[:, 2]
        both = np.flatnonzero(valid & (ids >= 0))
        far = np.linalg.norm(X[both] - self.map.X[ids[both]], axis=1) > 0.05 * z[both]
        ids[both[far]] = -1     # the depth disagrees: an object edge or a wrong match
        both, new = both[~far], np.flatnonzero(valid & (ids < 0))
        self.map.observe(ids[both], X[both], z[both], desc[both], self.kf_id)
        ids[new] = self.map.add(X[new], z[new], desc[new], self.kf_id)
        return ids

    def _track(self, feats, frame, size, min_ratio=None, use_gyro=False):
        # match against the current keyframe and estimate the pose, then refine it with the rest of the local map
        m = self.matcher.match(self.kf["feats"], feats, size)
        keep = self.kf["valid"][m.idx_a]
        a, b = m.idx_a[keep], m.idx_b[keep]
        px = undistort(feats.keypoints, frame.K, frame.dist)
        kwargs = dict(self.pose_kwargs)
        if min_ratio is not None:
            kwargs["min_ratio"] = min_ratio
        res = estimate_pose(self.kf["points"][a], px[b], frame.K, size, **kwargs)
        if self.R_pred is not None:
            R_cur_kf = self.R_pred.T @ self.T_odom_kf[:3, :3]
            if res.ok:
                off = np.degrees(np.linalg.norm(cv2.Rodrigues(R_cur_kf @ res.T[:3, :3].T)[0]))
                if off > MAX_GYRO_ERR_DEG * (1 + self.n_lost):
                    res.ok, res.reason = False, "rotation disagrees with the gyro"
            if not res.ok and use_gyro:
                z = depth_at(frame.depth, feats.keypoints[b])
                res = estimate_translation(self.kf["points"][a], px[b], z, frame.K, R_cur_kf)
                self.n_gyro += res.ok
        seen = np.full(len(px), -1)     # map point of each feature
        if res.ok:
            z = depth_at(frame.depth, feats.keypoints)
            T_kf_odom = np.linalg.inv(self.T_odom_kf)
            f, ids = b[res.inliers], self.kf["ids"][a[res.inliers]]
            T, _ = refine_pose_rgbd(self.map.X[ids], px[f], z[f], frame.K, res.T @ T_kf_odom)
            free = np.ones(len(px), bool)
            free[f] = False
            more_ids, more_f = self.map.match(T, frame.K, size, px, feats.descriptors, free, self.kf["ids"][a], self.matcher.device)
            f, ids = np.r_[f, more_f], np.r_[ids, more_ids]
            T, err = refine_pose_rgbd(self.map.X[ids], px[f], z[f], frame.K, T)
            res.T = T @ self.T_odom_kf
            good = err < MAX_POINT_ERR_PX
            seen[f[good]] = ids[good]
        return m, res, seen

    def process(self, frame):
        # Track one Frame. Returns a TrackResult (pose, stats, maybe a new Keyframe)
        if not frame.has_depth:
            raise ValueError("Tracker needs depth (RGB-D input)")
        feats = self.extractor.extract(frame.image)
        if frame.mask is not None:      # drop features on the robot itself
            keep = depth_at(frame.mask, feats.keypoints)
            feats = Features(feats.keypoints[keep], feats.scores[keep], feats.descriptors[keep])
        size = (frame.width, frame.height)

        # how far the camera turned since the last frame, from the gyro
        turn, dt = None, 0.0
        if self.gyro is not None and self.stamp is not None:
            turn, dt = self.gyro.between(self.stamp, frame.stamp), frame.stamp - self.stamp
        self.stamp = frame.stamp
        self.R_pred = None if turn is None else self.T_odom_cur[:3, :3] @ turn

        # first frame: becomes keyframe 0 and defines the odom origin
        if self.kf is None:
            kf = self._set_keyframe(frame, feats, np.eye(4), np.eye(4), len(feats.keypoints))
            self.last = (frame, feats, np.eye(4), len(feats.keypoints), self.kf["ids"])
            return TrackResult(True, self.T_odom_cur.copy(), keyframe=kf)

        m, res, seen = self._track(feats, frame, size)

        # too far from the keyframe: promote the last good frame to keyframe and retry from it
        promoted = None
        if not res.ok and self.last[0] is not self.kf["frame"]:
            lf, lfeats, T_odom_last, n_last, seen_last = self.last
            T_prev_kf = np.linalg.inv(self.T_odom_kf) @ T_odom_last
            promoted = self._set_keyframe(lf, lfeats, T_odom_last, T_prev_kf, n_last, seen_last)
            m, res, seen = self._track(feats, frame, size)

        # still failing: accept a rougher pose than coast blind (with a gyro: take its rotation, find only the translation)
        if not res.ok:
            m, res, seen = self._track(feats, frame, size, min_ratio=self.loose_min_ratio, use_gyro=True)

        # still failing: publish nothing; after max_lost in a row, restart from here
        if not res.ok:
            self.T_odom_cur = self.T_odom_cur @ self.vel  # keep moving like the last frame
            if turn is not None:
                self.T_odom_cur[:3, :3] = self.R_pred     # but turn like the gyro says
            self.n_lost += 1
            kf = promoted
            if kf is None and self.n_lost >= self.max_lost:
                T_guess = np.linalg.inv(self.T_odom_kf) @ self.T_odom_cur  # last good pose, as a guess
                kf = self._set_keyframe(frame, feats, self.T_odom_cur.copy(), T_guess, 0, gap=True)
                self.last = (frame, feats, self.T_odom_cur.copy(), 0, self.kf["ids"])
                self.n_lost = 0
            return TrackResult(False, self.T_odom_cur.copy(), res.reason, len(m), len(res.inliers), kf)

        # success: chain into odom. res.T is T_cur_kf, so the camera's pose in the keyframe is its inverse
        was_lost = self.n_lost > 0
        self.n_lost = 0
        T_kf_cur = np.linalg.inv(res.T)
        T_prev = self.T_odom_cur
        self.T_odom_cur = self.T_odom_kf @ T_kf_cur
        if not was_lost:  # only learn the velocity from two real poses in a row
            self.vel = np.linalg.inv(T_prev) @ self.T_odom_cur
            if turn is not None and len(res.inliers) >= self.kf_min_inliers:
                self.gyro.learn(turn, self.vel[:3, :3], dt)
        self.last = (frame, feats, self.T_odom_cur.copy(), len(res.inliers), seen)

        # new keyframe if tracking is weakening or we've moved far (skip if we just promoted one)
        kf = promoted
        if kf is None:
            trans = np.linalg.norm(T_kf_cur[:3, 3])
            angle = np.degrees(np.linalg.norm(cv2.Rodrigues(T_kf_cur[:3, :3])[0]))
            if len(res.inliers) < self.kf_min_inliers or trans > self.kf_max_trans or angle > self.kf_max_rot_deg:
                kf = self._set_keyframe(frame, feats, self.T_odom_cur.copy(), T_kf_cur, len(res.inliers), seen)
                self.T_odom_cur = self.T_odom_kf.copy()     # as bundle adjustment left it
        return TrackResult(True, self.T_odom_cur.copy(), "", len(m), len(res.inliers), kf)
