"""Incremental pose graph backend (GTSAM iSAM2), optionally with IMU factors.

The batch script (prototype/pose_graph.py) solves the whole graph once at the end. This keeps one running solution:
odometry edges are added as keyframes arrive, and loop edges come from the loop closure detector's LoopUpdate. iSAM2
only re-solves the part of the graph a new edge touches, so it keeps up live.

Loops are retractable. Every loop edge's factor index is remembered, so a loop the detector takes back (`retracted`)
is removed from the graph, the same way RTAB-Map does it. After a loop goes in, its residual is checked against its
own covariance: if the rest of the graph strongly disagrees (the RTAB-Map "optimization error ratio" idea), the loop
is removed again and reported back as rejected. Loop edges get a Huber loss as a further safety net.

With use_imu=True every keyframe also gets a velocity V(i) and an IMU bias B(i). Each keyframe is linked to the keyframe
just before it in time by a preintegrated ImuFactor and a bias random-walk factor. The IMU factors need gravity along +y
in the graph's frame, so the graph is "levelled": R_level rotates VO's odom frame so that +y points down. The IMU path
and its first-keyframe priors come from PR #625's PoseGraphBackend.

Needs gtsam. ROS-free.
"""
import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X

from slam_core.backend.imu_fusion.imu import imu_between
from slam_core.backend.imu_fusion.preintegration import ACCEL_RANDOM_WALK, GYRO_RANDOM_WALK, T_CAM_IMU, make_params, preintegrate
from slam_core.loop_closure.gate import CHI2_6_999
from slam_core.loop_closure.se3 import mahalanobis2, pose_error

# Starting priors on the first keyframe when the IMU is used
PRIOR_VEL_SIGMA = 0.5                 # m/s
PRIOR_ACCEL_BIAS_SIGMA = 0.2          # m/s^2
PRIOR_GYRO_BIAS_SIGMA = 0.02          # rad/s
PRIOR_TILT_SIGMA = np.radians(3.0)    # rad, roll/pitch of keyframe 0 (the levelling can be a few degrees off)
# rad and m, yaw and position of keyframe 0. Not 1e-6: with 1e-6 iSAM2 raised IndeterminateSystemException once the
# levelling axis was off a coordinate axis
PRIOR_PINNED_SIGMA = 1e-4


# Keyframe 0's pose prior with the IMU: pinned in yaw and position, loose in tilt (gravity decides the tilt)
def kf0_prior_noise(R_level):
    up = R_level.T @ np.array([0.0, 1.0, 0.0])
    rot_cov = PRIOR_TILT_SIGMA**2 * np.eye(3) + (PRIOR_PINNED_SIGMA**2 - PRIOR_TILT_SIGMA**2) * np.outer(up, up)
    cov = np.zeros((6, 6))
    cov[:3, :3] = rot_cov
    cov[3:, 3:] = PRIOR_PINNED_SIGMA**2 * np.eye(3)
    return gtsam.noiseModel.Gaussian.Covariance(cov)


def bias_sigmas(accel, gyro):
    return gtsam.noiseModel.Diagonal.Sigmas(np.array([accel] * 3 + [gyro] * 3))


class IncrementalBackend:
    # settle_iters: extra iSAM2 iterations after loops change. One iSAM2 update is a single solver step, so right after a
    # big correction the trajectory has not finished bending; checking a loop before it settles rejects true loops.
    # use_imu: every add_keyframe then needs the IMU data, and R_level (3x3) levels the graph's frame.
    def __init__(self, huber=1.345, max_loop_chi2=CHI2_6_999, relinearize_threshold=0.05, settle_iters=3,
                 use_imu=False, R_level=None, T_cam_imu=T_CAM_IMU):
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(relinearize_threshold)
        params.relinearizeSkip = 1
        if use_imu:
            # QR, not the default Cholesky: the bias random-walk sigmas (~1e-6 per keyframe) next to the bias prior
            # made Cholesky raise IndeterminateSystemException on a real D455 recording (found in PR #625)
            params.setFactorization("QR")
        self.isam = gtsam.ISAM2(params)
        self.huber = gtsam.noiseModel.mEstimator.Huber.Create(huber)
        self.max_loop_chi2 = max_loop_chi2
        self.estimate = gtsam.Values()
        self.loops = {}             # loop id -> (factor index, LoopConstraint)
        self.settle_iters = settle_iters
        self.last_chi2 = {}         # loop id -> its check value the last time it was added (for debugging)

        self.use_imu = use_imu
        self.stamps = {}            # keyframe id -> stamp
        self.last_id = None         # newest keyframe in time: where the next IMU factor starts (not VO's prev_id)
        if use_imu:
            if R_level is None:
                raise ValueError("use_imu needs R_level, the rotation that makes +y point down")
            self.T_level = np.eye(4)
            self.T_level[:3, :3] = np.asarray(R_level, dtype=float)
            self.imu_params = make_params(np.asarray(T_cam_imu, dtype=float))
            self.bias0 = gtsam.imuBias.ConstantBias()

    # Pose of keyframe i in the graph's frame (4x4): the odom frame, levelled when the IMU is used
    def pose(self, i):
        return self.estimate.atPose3(X(i)).matrix()

    def poses(self):
        return {i: self.pose(i) for i in self.keys()}

    def keys(self):
        return sorted(gtsam.Symbol(k).index() for k in self.estimate.keys() if gtsam.Symbol(k).chr() == ord("x"))

    # Adds one keyframe: a prior if it is the first, else an odometry edge to its previous keyframe. With use_imu, imu is
    # the IMU data as (stamp, gyro, accel) arrays covering this keyframe and the one before it in time
    def add_keyframe(self, kf, imu=None):
        if self.use_imu != (imu is not None):
            raise ValueError("give imu to add_keyframe exactly when the backend was made with use_imu=True")
        if self.last_id is not None and kf.stamp <= self.stamps[self.last_id]:
            raise ValueError(f"keyframe {kf.id}: stamp {kf.stamp} is not after the newest keyframe's")
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        if kf.is_first:
            T0 = self.T_level @ kf.T_odom_kf if self.use_imu else kf.T_odom_kf
            noise = kf0_prior_noise(self.T_level[:3, :3]) if self.use_imu else gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 1e-6))
            guess = gtsam.Pose3(T0)
            graph.add(gtsam.PriorFactorPose3(X(kf.id), guess, noise))
        else:
            noise = gtsam.noiseModel.Gaussian.Covariance(kf.covariance)
            graph.add(gtsam.BetweenFactorPose3(X(kf.prev_id), X(kf.id), gtsam.Pose3(kf.T_prev_kf), noise))
            # From the previous OPTIMIZED pose, not VO's T_odom_kf, which drifts away from the graph's frame once the
            # IMU or a loop corrects the trajectory
            guess = self.estimate.atPose3(X(kf.prev_id)).compose(gtsam.Pose3(kf.T_prev_kf))
        values.insert(X(kf.id), guess)
        if self.use_imu:
            self._add_imu_factors(kf, imu, guess, graph, values)
        self.isam.update(graph, values)
        self.estimate = self.isam.calculateEstimate()
        self.stamps[kf.id] = kf.stamp
        self.last_id = kf.id

    # Velocity and bias for keyframe kf, and the IMU factors from the newest keyframe in time. Not VO's prev_id: after a
    # tracking recovery VO can measure from an older keyframe, but the IMU (and the velocity/bias chain) runs through time
    def _add_imu_factors(self, kf, imu, guess, graph, values):
        if self.last_id is None:
            values.insert(V(kf.id), np.zeros(3))
            values.insert(B(kf.id), self.bias0)
            graph.add(gtsam.PriorFactorVector(V(kf.id), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, PRIOR_VEL_SIGMA)))
            graph.add(gtsam.PriorFactorConstantBias(B(kf.id), self.bias0, bias_sigmas(PRIOR_ACCEL_BIAS_SIGMA, PRIOR_GYRO_BIAS_SIGMA)))
            return
        last, t0, t1 = self.last_id, self.stamps[self.last_id], kf.stamp
        prev_position = self.estimate.atPose3(X(last)).translation()
        values.insert(V(kf.id), (guess.translation() - prev_position) / (t1 - t0))
        values.insert(B(kf.id), self.bias0)
        pim = preintegrate(*imu_between(*imu, t0, t1), self.imu_params, self.bias0)
        graph.add(gtsam.ImuFactor(X(last), V(last), X(kf.id), V(kf.id), B(last), pim))
        sq = np.sqrt(t1 - t0)
        graph.add(gtsam.BetweenFactorConstantBias(B(last), B(kf.id), self.bias0,
                                                  bias_sigmas(ACCEL_RANDOM_WALK * sq, GYRO_RANDOM_WALK * sq)))

    # Applies a LoopUpdate from the detector. Returns the ids of loops this backend rejected after optimizing
    def apply(self, update):
        graph = gtsam.NonlinearFactorGraph()
        for L in update.added:
            noise = gtsam.noiseModel.Robust.Create(self.huber, gtsam.noiseModel.Gaussian.Covariance(L.covariance))
            graph.add(gtsam.BetweenFactorPose3(X(L.old_id), X(L.new_id), gtsam.Pose3(L.T_old_new), noise))
        remove = [self.loops.pop(i)[0] for i in update.retracted if i in self.loops]
        if not update.added and not remove:
            return []
        res = self.isam.update(graph, gtsam.Values(), remove)
        for L, idx in zip(update.added, res.getNewFactorsIndices()):
            self.loops[L.id] = (idx, L)
        for _ in range(self.settle_iters):
            self.isam.update()
        self.estimate = self.isam.calculateEstimate()

        # The graph-level check: a loop the rest of the graph cannot live with is taken back out
        self.last_chi2.update({L.id: self._loop_chi2(L) for L in update.added})
        bad = [L.id for L in update.added if self.last_chi2[L.id] > self.max_loop_chi2]
        if bad:
            self.isam.update(gtsam.NonlinearFactorGraph(), gtsam.Values(), [self.loops.pop(i)[0] for i in bad])
            self.estimate = self.isam.calculateEstimate()
        return bad

    # Squared Mahalanobis residual of loop L under the current solution
    def _loop_chi2(self, L):
        T_est = np.linalg.inv(self.pose(L.old_id)) @ self.pose(L.new_id)
        return mahalanobis2(pose_error(T_est, L.T_old_new), L.covariance)
