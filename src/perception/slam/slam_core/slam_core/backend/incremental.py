"""Incremental pose graph backend (GTSAM iSAM2), optionally with IMU factors.

The batch script (prototype/pose_graph.py) solves the whole graph once at the end. This keeps one running solution:
odometry edges are added as keyframes arrive, and loop edges come from the loop closure detector's LoopUpdate. iSAM2
only re-solves the part of the graph a new edge touches, so it keeps up live.

Loops are retractable. Every loop edge's factor index is remembered, so a loop the detector takes back (`retracted`)
is removed from the graph, the same way RTAB-Map does it. After a loop goes in, its residual is checked against its
own covariance: if the rest of the graph strongly disagrees (the RTAB-Map "optimization error ratio" idea), the loop
is removed again and reported back as rejected. Loop edges get a robust loss (Huber by default, or Cauchy) as a further
safety net.

With use_imu=True every keyframe also gets a velocity V(i) and an IMU bias B(i). Each keyframe is linked to the keyframe
just before it in time by a preintegrated ImuFactor and a bias random-walk factor. The IMU factors need gravity along +y
in the graph's frame, so the graph is "levelled": R_level rotates VO's odom frame so that +y points down. Give R_level,
or leave it None: the first gravity_keyframes keyframes are then held back until gravity can be estimated from their IMU
data, and inserted levelled (loops touching them wait too). If the robot was still between the first two keyframes, the
mean gyro reading over that stretch becomes the starting gyro bias.

The IMU comes in one of two ways. Replay: pass the whole recording to every add_keyframe. Live (live_imu=True): push
samples with add_imu as they arrive, and add_keyframe takes them from a buffer; if the IMU has not reached a keyframe's
stamp yet it raises ImuNotReadyError, and the caller keeps the keyframe and tries again later. The buffer drops samples
once no IMU factor can need them. The IMU path, its first-keyframe priors, the gravity estimate and the live buffer come
from PR #625's PoseGraphBackend.

Needs gtsam. ROS-free.
"""
import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X

from slam_core.backend.imu_fusion.gravity import gravity_in_frame, level_rotation
from slam_core.backend.imu_fusion.imu import imu_between
from slam_core.backend.imu_fusion.preintegration import (D455_ALLAN, IMU_NOISE_SCALE, IMU_TIME_OFFSET, T_CAM_IMU, make_params,
                                                         preintegrate)
from slam_core.loop_closure.gate import CHI2_6_999
from slam_core.loop_closure.se3 import mahalanobis2, pose_error
from slam_core.loop_closure.types import LoopUpdate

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


# "Still" means the readings barely vary: the D455's own noise is ~0.006 rad/s and ~0.02 m/s^2 per sample at 200 Hz, a
# camera on a moving robot varies far more
STILL_GYRO_STD = 0.02       # rad/s
STILL_ACCEL_STD = 0.1       # m/s^2
STILL_MIN_SAMPLES = 100     # 0.5 s at 200 Hz
STILL_MAX_WINDOW = 2.0      # s


# Gyro bias from a still start: while nothing rotates, the gyro reads only its bias, so the mean reading is the bias.
# Uses the IMU samples in [t0, t1) (at most STILL_MAX_WINDOW). Returns the 3-vector, or None if the robot was not still there
def still_start_gyro_bias(stamp, gyro, accel, t0, t1):
    inside = (stamp >= t0) & (stamp < min(t1, t0 + STILL_MAX_WINDOW))
    if inside.sum() < STILL_MIN_SAMPLES:
        return None
    if gyro[inside].std(axis=0).max() > STILL_GYRO_STD or accel[inside].std(axis=0).max() > STILL_ACCEL_STD:
        return None
    return gyro[inside].mean(axis=0)


MAX_GYRO_BIAS = 0.3     # rad/s (17 deg/s): a bigger estimate from VO's rotations means VO was wrong there, not the gyro


# Gyro bias from VO's rotations, for a start that was not still (the way VIO systems initialize it): between consecutive
# keyframes, the gyro integrated with the right bias turns the camera as much as VO says it turned. Gauss-Newton on that
# rotation difference over all the keyframe pairs, with numerical derivatives. rotations: 3x3 camera rotations of the
# keyframes (in any one frame). Returns the 3-vector, or None if the estimate is implausible
def gyro_bias_from_rotations(stamp, gyro, accel, kf_stamps, rotations, params, iters=4, eps=1e-4):
    segments = [imu_between(stamp, gyro, accel, kf_stamps[k], kf_stamps[k + 1]) for k in range(len(kf_stamps) - 1)]
    R_vo = [gtsam.Rot3(rotations[k].T @ rotations[k + 1]) for k in range(len(rotations) - 1)]

    def residuals(b):
        bias = gtsam.imuBias.ConstantBias(np.zeros(3), b)
        return np.concatenate([gtsam.Rot3.Logmap(R.between(preintegrate(*seg, params, bias).deltaRij()))
                               for seg, R in zip(segments, R_vo)])

    b = np.zeros(3)
    for _ in range(iters):
        r = residuals(b)
        J = np.column_stack([(residuals(b + eps * e) - r) / eps for e in np.eye(3)])
        b = b - np.linalg.lstsq(J, r, rcond=None)[0]
    return b if np.linalg.norm(b) <= MAX_GYRO_BIAS else None


class ImuNotReadyError(RuntimeError):
    """live_imu: the IMU has not reached this keyframe's stamp yet. Nothing was changed; add_imu more, then retry."""


class IncrementalBackend:
    # settle_iters: extra iSAM2 iterations after loops change. One iSAM2 update is a single solver step, so right after a
    # big correction the trajectory has not finished bending; checking a loop before it settles rejects true loops.
    # use_imu: every add_keyframe then needs the IMU data. R_level (3x3) levels the graph's frame; None estimates it from
    # the first gravity_keyframes keyframes. live_imu: the IMU comes through add_imu instead (implies use_imu).
    # imu_noise: the IMU's four noise terms as measured (Allan values, preintegration.ImuNoise; default our D455's Kalibr
    # values), all four inflated by imu_noise_scale (default IMU_NOISE_SCALE, chosen on EuRoC; see preintegration.py).
    # imu_time_offset (s): added to every IMU stamp, from add_imu and from add_keyframe's imu alike, so a reading stamped
    # s counts at camera time s + imu_time_offset (default IMU_TIME_OFFSET; see preintegration.py for the sign).
    # loop_kernel: the robust loss on loop edges, "huber" or "cauchy", with scale loop_kernel_scale.
    def __init__(self, loop_kernel="huber", loop_kernel_scale=1.345, max_loop_chi2=CHI2_6_999, relinearize_threshold=0.05,
                 settle_iters=3, use_imu=False, R_level=None, T_cam_imu=T_CAM_IMU, gravity_keyframes=4, live_imu=False,
                 imu_noise=D455_ALLAN, imu_noise_scale=IMU_NOISE_SCALE, imu_time_offset=IMU_TIME_OFFSET):
        use_imu = use_imu or live_imu
        params = gtsam.ISAM2Params()
        params.setRelinearizeThreshold(relinearize_threshold)
        params.relinearizeSkip = 1
        if use_imu:
            # QR, not the default Cholesky: the bias random-walk sigmas (~1e-6 per keyframe) next to the bias prior
            # made Cholesky raise IndeterminateSystemException on a real D455 recording (found in PR #625)
            params.setFactorization("QR")
        self.isam = gtsam.ISAM2(params)
        kernels = {"huber": gtsam.noiseModel.mEstimator.Huber, "cauchy": gtsam.noiseModel.mEstimator.Cauchy}
        if loop_kernel not in kernels:
            raise ValueError("loop_kernel must be 'huber' or 'cauchy'")
        self.loop_kernel = kernels[loop_kernel].Create(loop_kernel_scale)
        self.max_loop_chi2 = max_loop_chi2
        self.estimate = gtsam.Values()
        self.loops = {}             # loop id -> (factor index, LoopConstraint)
        self.settle_iters = settle_iters
        self.last_chi2 = {}         # loop id -> its check value the last time it was added (for debugging)

        self.use_imu = use_imu
        self.stamps = {}            # keyframe id -> stamp
        self.last_id = None         # newest keyframe in time: where the next IMU factor starts (not VO's prev_id)
        self.pending = []           # (keyframe, imu) held back until gravity is known
        self.pending_loops = []     # loops touching a held-back keyframe, added once it is in the graph
        self.still_start_bias = None
        self.start_gyro_bias_source = None     # "still", "vo" (from VO's rotations) or None (started at zero)
        self.live_imu = live_imu
        self.imu_time_offset = float(imu_time_offset)
        self.imu_chunks = []        # live_imu: (stamp, gyro, accel) chunks as add_imu got them, joined when a keyframe needs them
        if use_imu:
            if gravity_keyframes < 3:
                raise ValueError("gravity_keyframes must be at least 3")
            self.gravity_keyframes = gravity_keyframes
            self.holding_back = True                    # until the first gravity_keyframes keyframes are in
            self.T_level = None
            if R_level is not None:
                self.T_level = np.eye(4)
                self.T_level[:3, :3] = np.asarray(R_level, dtype=float)
            self.imu_noise = imu_noise.scaled(imu_noise_scale)       # the values the factors use
            self.imu_params = make_params(np.asarray(T_cam_imu, dtype=float), self.imu_noise)
            self.bias0 = gtsam.imuBias.ConstantBias()   # starting bias: zero, or the gyro bias found while holding back

    # Pose of keyframe i in the graph's frame (4x4): the odom frame, levelled when the IMU is used
    def pose(self, i):
        return self.estimate.atPose3(X(i)).matrix()

    def poses(self):
        return {i: self.pose(i) for i in self.keys()}

    def keys(self):
        return sorted(gtsam.Symbol(k).index() for k in self.estimate.keys() if gtsam.Symbol(k).chr() == ord("x"))

    # Live IMU input: push samples as they arrive, one (a stamp, two 3-vectors) or N at a time. Stamps must keep
    # increasing, on the same clock as the keyframe stamps
    def add_imu(self, stamp, gyro, accel):
        if not self.live_imu:
            raise ValueError("add_imu needs IncrementalBackend(live_imu=True)")
        stamp = np.atleast_1d(np.asarray(stamp, dtype=float)) + self.imu_time_offset
        gyro = np.asarray(gyro, dtype=float).reshape(-1, 3)
        accel = np.asarray(accel, dtype=float).reshape(-1, 3)
        if not len(stamp) == len(gyro) == len(accel):
            raise ValueError("add_imu: stamp, gyro and accel need the same number of samples")
        if len(stamp) == 0:
            return
        newest = self.imu_chunks[-1][0][-1] if self.imu_chunks else -np.inf
        if np.any(np.diff(stamp) <= 0) or stamp[0] <= newest:
            raise ValueError("add_imu: IMU stamps must be strictly increasing")
        self.imu_chunks.append((stamp, gyro, accel))

    # The buffer as one (stamp, gyro, accel), or None if it is empty
    def _buffered(self):
        if len(self.imu_chunks) > 1:
            self.imu_chunks = [tuple(np.concatenate(part) for part in zip(*self.imu_chunks))]
        return self.imu_chunks[0] if self.imu_chunks else None

    # The buffered IMU for keyframe kf, once it reaches kf's stamp
    def _buffered_imu(self, kf):
        imu = self._buffered()
        if imu is None or imu[0][-1] < kf.stamp:
            upto = f"{imu[0][-1]:.6f}" if imu is not None else "nothing yet"
            raise ImuNotReadyError(f"keyframe {kf.id} at {kf.stamp:.6f}: IMU only up to {upto}")
        if imu[0][0] > kf.stamp:
            raise ValueError(f"keyframe {kf.id}: the IMU starts after it ({imu[0][0]:.6f}); "
                             "start the IMU stream before the first keyframe")
        return imu

    # Drops samples no IMU factor can need: keeps the last one at or before the newest keyframe, where the next factor
    # starts. Nothing is dropped while keyframes are held back (the gravity estimate needs the IMU from keyframe 0 on)
    def _trim_imu(self):
        imu = self._buffered()
        if self.pending or self.last_id is None or imu is None:
            return
        keep_from = max(np.searchsorted(imu[0], self.stamps[self.last_id], side="right") - 1, 0)
        self.imu_chunks = [tuple(a[keep_from:] for a in imu)]

    # Adds one keyframe: a prior if it is the first, else an odometry edge to its previous keyframe. With use_imu, imu is
    # the IMU data as (stamp, gyro, accel) arrays covering this keyframe and the one before it in time; with live_imu it
    # comes from add_imu instead. Returns the ids of loops rejected while inserting (only ever non-empty when held-back
    # keyframes and their queued loops go in)
    def add_keyframe(self, kf, imu=None):
        if self.live_imu:
            if imu is not None:
                raise ValueError("live_imu: the IMU comes from add_imu, do not also pass it to add_keyframe")
        elif self.use_imu != (imu is not None):
            raise ValueError("give imu to add_keyframe exactly when the backend was made with use_imu=True")
        elif imu is not None and self.imu_time_offset:
            imu = (np.asarray(imu[0], dtype=float) + self.imu_time_offset, imu[1], imu[2])
        newest = self.pending[-1][0].stamp if self.pending else self.stamps.get(self.last_id)
        if newest is not None and kf.stamp <= newest:
            raise ValueError(f"keyframe {kf.id}: stamp {kf.stamp} is not after the newest keyframe's")
        holding = self.use_imu and self.holding_back
        if not holding:                                     # (held-back keyframes are checked in _hold_back)
            if kf.id in self.stamps or (not kf.is_first and kf.prev_id not in self.stamps):
                raise ValueError(f"keyframe {kf.id}: already added, or its previous keyframe {kf.prev_id} was not")
        if self.live_imu:
            imu = self._buffered_imu(kf)            # may raise ImuNotReadyError; nothing has changed yet
        if holding:
            rejected = self._hold_back(kf, imu)
        else:
            self._insert(kf, imu)
            rejected = []
        if self.live_imu:
            self._trim_imu()
        return rejected

    # The first keyframes wait. Once there are gravity_keyframes of them, estimate the starting gyro bias (from the
    # stillness if the start was still, else from VO's rotations) and, unless R_level was given, gravity with that bias;
    # then insert them all levelled and add the loops that waited for them
    def _hold_back(self, kf, imu):
        held = {k.id for k, _ in self.pending}
        if kf.id in held or (not kf.is_first and kf.prev_id not in held):
            raise ValueError(f"keyframe {kf.id}: already added, or its previous keyframe {kf.prev_id} was not")
        self.pending.append((kf, imu))
        if len(self.pending) < self.gravity_keyframes:
            return []
        kfs = [k for k, _ in self.pending]
        stamp, gyro, accel = imu                    # the newest IMU data covers every held-back keyframe
        kf_stamps = np.array([k.stamp for k in kfs])
        bias = still_start_gyro_bias(stamp, gyro, accel, kfs[0].stamp, kfs[1].stamp)
        if bias is not None:
            self.still_start_bias, self.start_gyro_bias_source = bias, "still"
        else:
            bias = gyro_bias_from_rotations(stamp, gyro, accel, kf_stamps, [k.T_odom_kf[:3, :3] for k in kfs], self.imu_params)
            self.start_gyro_bias_source = "vo" if bias is not None else None
        if bias is not None:
            self.bias0 = gtsam.imuBias.ConstantBias(np.zeros(3), bias)
        if self.T_level is None:
            T0_inv = np.linalg.inv(kfs[0].T_odom_kf)
            g_kf0 = gravity_in_frame(stamp, gyro, accel, kf_stamps, [T0_inv @ k.T_odom_kf for k in kfs], self.imu_params,
                                     self.bias0)
            self.T_level = np.eye(4)
            self.T_level[:3, :3] = level_rotation(kfs[0].T_odom_kf[:3, :3] @ g_kf0)
        self.holding_back = False
        for k in kfs:
            self._insert(k, imu)
        self.pending = []
        queued, self.pending_loops = self.pending_loops, []
        return self.apply(LoopUpdate(added=queued)) if queued else []

    # Puts one keyframe into the graph (its odometry edge, and with use_imu its velocity, bias and IMU factors)
    def _insert(self, kf, imu):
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
        graph.add(gtsam.BetweenFactorConstantBias(B(last), B(kf.id), gtsam.imuBias.ConstantBias(),   # expected change: none
                                                  bias_sigmas(self.imu_noise.accel_random_walk * sq, self.imu_noise.gyro_random_walk * sq)))

    # Applies a LoopUpdate from the detector. Returns the ids of loops this backend rejected after optimizing. A loop that
    # touches a keyframe still held back for the gravity estimate waits in pending_loops until that keyframe is in
    def apply(self, update):
        held = {k.id for k, _ in self.pending}
        added = []
        for L in update.added:
            in_graph = L.old_id in self.stamps and L.new_id in self.stamps
            if not in_graph and not {L.old_id, L.new_id} <= set(self.stamps) | held:
                raise ValueError(f"loop {L.id}: keyframe {L.old_id} or {L.new_id} was never added")
            (added if in_graph else self.pending_loops).append(L)
        queued_ids = {L.id for L in self.pending_loops}
        retracted = [i for i in update.retracted if i not in queued_ids]
        self.pending_loops = [L for L in self.pending_loops if L.id not in update.retracted]

        graph = gtsam.NonlinearFactorGraph()
        for L in added:
            noise = gtsam.noiseModel.Robust.Create(self.loop_kernel, gtsam.noiseModel.Gaussian.Covariance(L.covariance))
            graph.add(gtsam.BetweenFactorPose3(X(L.old_id), X(L.new_id), gtsam.Pose3(L.T_old_new), noise))
        remove = [self.loops.pop(i)[0] for i in retracted if i in self.loops]
        if not added and not remove:
            return []
        res = self.isam.update(graph, gtsam.Values(), remove)
        for L, idx in zip(added, res.getNewFactorsIndices()):
            self.loops[L.id] = (idx, L)
        for _ in range(self.settle_iters):
            self.isam.update()
        self.estimate = self.isam.calculateEstimate()

        # The graph-level check: a loop the rest of the graph cannot live with is taken back out
        self.last_chi2.update({L.id: self._loop_chi2(L) for L in added})
        bad = [L.id for L in added if self.last_chi2[L.id] > self.max_loop_chi2]
        if bad:
            self.isam.update(gtsam.NonlinearFactorGraph(), gtsam.Values(), [self.loops.pop(i)[0] for i in bad])
            for _ in range(self.settle_iters):      # settle back too, or the trajectory stays bent toward the bad loop
                self.isam.update()
            self.estimate = self.isam.calculateEstimate()
        return bad

    # Squared Mahalanobis residual of loop L under the current solution
    def _loop_chi2(self, L):
        T_est = np.linalg.inv(self.pose(L.old_id)) @ self.pose(L.new_id)
        return mahalanobis2(pose_error(T_est, L.T_old_new), L.covariance)
