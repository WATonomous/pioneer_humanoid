"""IncrementalBackend with IMU factors, on synthetic data (tests ported from PR #625's PoseGraphBackend tests).

Step 1 of merging the IMU into IncrementalBackend: the levelling rotation is given (the true one), so these tests check the
IMU factors themselves. Estimating the levelling from the first keyframes comes next.
"""
import numpy as np
import pytest

pytest.importorskip("gtsam")

import gtsam  # noqa: E402
from gtsam.symbol_shorthand import V, X  # noqa: E402

from imu_synthetic import KF_DT, N_KEYFRAMES, T_world_cam, make_imu, make_keyframes, tilt_error_deg  # noqa: E402
from slam_core.backend.imu_fusion.imu import imu_between  # noqa: E402
from slam_core.backend.imu_fusion.preintegration import T_CAM_IMU, make_params, preintegrate  # noqa: E402
from slam_core.backend.incremental import IncrementalBackend  # noqa: E402
from slam_core.loop_closure import LoopConstraint, LoopUpdate  # noqa: E402
from slam_core.types import Keyframe  # noqa: E402
from slam_core.types.pose import covariance_from_sigmas, rotation_angle  # noqa: E402


@pytest.fixture(scope="module")
def run():
    keyframes, truth = make_keyframes()
    imu = make_imu(keyframes[-1].stamp)
    R_level = truth[0][:3, :3]      # keyframe 0 is a pure tilt at the origin, so the levelling is its rotation
    vio = IncrementalBackend(use_imu=True, R_level=R_level)
    for kf in keyframes:
        vio.add_keyframe(kf, imu)
    vo = IncrementalBackend()
    for kf in keyframes:
        vo.add_keyframe(kf)
    return dict(keyframes=keyframes, truth=truth, imu=imu, R_level=R_level,
                vio=[vio.pose(kf.id) for kf in keyframes],
                # VO alone has no idea which way is down: give it the true start so only drift is compared
                vo=[truth[0] @ vo.pose(kf.id) for kf in keyframes])


def loop(lid, old_id, new_id, truth, offset=None):
    T = np.linalg.inv(truth[old_id]) @ truth[new_id]
    if offset is not None:
        T = T @ offset
    return LoopConstraint(lid, old_id, new_id, T, covariance_from_sigmas(0.02, 0.03), 100, 0.9)


def test_synthetic_imu_matches_backend_conventions(run):
    # Check the test's own IMU model first (gravity sign, frames, lever arm): preintegrating it from the true state at one
    # keyframe must land on the true pose of the next
    params, bias, h = make_params(T_CAM_IMU), gtsam.imuBias.ConstantBias(), 1e-4
    for k in (5, 100, 200):
        t0, t1 = k * KF_DT, (k + 1) * KF_DT
        pim = preintegrate(*imu_between(*run["imu"], t0, t1), params, bias)
        v0 = (T_world_cam(t0 + h)[:3, 3] - T_world_cam(t0 - h)[:3, 3]) / (2 * h)
        pred = pim.predict(gtsam.NavState(gtsam.Pose3(run["truth"][k]), v0), bias).pose().matrix()
        assert np.linalg.norm(pred[:3, 3] - run["truth"][k + 1][:3, 3]) < 1e-3
        assert np.degrees(rotation_angle(run["truth"][k + 1][:3, :3].T @ pred[:3, :3])) < 0.01


def test_long_run_does_not_raise(run):
    # Regression for the IndeterminateSystemException iSAM2 raised with Cholesky on a real recording (at B(139))
    assert len(run["vio"]) == N_KEYFRAMES


def test_imu_removes_vo_tilt_drift(run):
    vo_err = tilt_error_deg(run["vo"][-1], run["truth"][-1])
    vio_err = tilt_error_deg(run["vio"][-1], run["truth"][-1])
    assert vo_err > 10.0       # the drift is really there
    assert vio_err < 1.0       # and the IMU takes it out


def test_imu_keeps_trajectory_close_to_truth(run):
    pos = [np.linalg.norm(e[:3, 3] - t[:3, 3]) for e, t in zip(run["vio"], run["truth"])]
    rot = [np.degrees(rotation_angle(t[:3, :3].T @ e[:3, :3])) for e, t in zip(run["vio"], run["truth"])]
    vo_pos = [np.linalg.norm(e[:3, 3] - t[:3, 3]) for e, t in zip(run["vo"], run["truth"])]
    assert max(pos) < 0.25 * max(vo_pos)
    assert max(rot) < 2.0      # yaw is unobservable from gravity, so it may drift a little


def test_imu_factor_follows_time_not_vo_prev_id(run):
    # After a tracking recovery VO can measure a keyframe from an older one (prev_id skips back). The IMU factor must still
    # start at the keyframe just before in time, or it double-counts that stretch of IMU
    truth, n = run["truth"], 40
    kfs = []
    for k in range(n):
        prev = -1 if k == 0 else (k - 3 if k == 30 else k - 1)   # keyframe 30 measured from 27
        T_prev_kf = np.eye(4) if k == 0 else np.linalg.inv(truth[prev]) @ truth[k]
        kfs.append(Keyframe(id=k, prev_id=prev, stamp=k * KF_DT, T_prev_kf=T_prev_kf,
                            covariance=covariance_from_sigmas(0.01, 0.02), T_odom_kf=np.linalg.inv(truth[0]) @ truth[k]))
    backend = IncrementalBackend(use_imu=True, R_level=run["R_level"])
    for kf in kfs:
        backend.add_keyframe(kf, run["imu"])

    graph = backend.isam.getFactorsUnsafe()
    imu_links = set()
    for i in range(graph.size()):
        f = graph.at(i)
        if isinstance(f, gtsam.ImuFactor):
            keys = f.keys()
            imu_links.add((gtsam.Symbol(keys[0]).index(), gtsam.Symbol(keys[2]).index()))
    assert (29, 30) in imu_links and (27, 30) not in imu_links
    assert max(np.linalg.norm(backend.pose(k)[:3, 3] - truth[k][:3, 3]) for k in range(n)) < 0.01


@pytest.mark.parametrize("with_loop", [False, True])
def test_new_keyframe_starting_guess_is_in_the_optimized_frame(run, with_loop):
    # Regression: a new keyframe's starting pose and velocity were built from VO's own T_odom_kf, which drifts away from the
    # optimized frame once the IMU (or a loop) corrects the trajectory. It must come from the previous optimized pose plus
    # VO's relative step
    k, keyframes = 100, run["keyframes"]
    backend = IncrementalBackend(use_imu=True, R_level=run["R_level"])
    for kf in keyframes[:k + 1]:
        backend.add_keyframe(kf, run["imu"])
    if with_loop:
        assert backend.apply(LoopUpdate(added=[loop(1, 0, k, run["truth"])])) == []   # moves the whole map
    seen = {}
    real_update = backend.isam.update

    class Recorder:                        # remembers the starting values handed over with the next update
        def __getattr__(self, name):
            return getattr(real_update.__self__, name)

        def update(self, *args):
            if len(args) >= 2:
                seen["initial"] = args[1]
            return real_update(*args)

    backend.isam = Recorder()
    kf = keyframes[k + 1]
    prev_position = backend.pose(k)[:3, 3]
    backend.add_keyframe(kf, run["imu"])
    step = np.linalg.norm(kf.T_prev_kf[:3, 3])
    guess = seen["initial"]
    assert np.linalg.norm(guess.atPose3(X(kf.id)).translation() - prev_position) == pytest.approx(step, abs=1e-6)
    assert np.linalg.norm(guess.atVector(V(kf.id))) == pytest.approx(step / KF_DT, abs=1e-6)


def test_loops_still_work_with_the_imu(run):
    # The loop handling (chi-squared check, retraction) is unchanged with IMU factors in the graph
    backend = IncrementalBackend(use_imu=True, R_level=run["R_level"])
    for kf in run["keyframes"][:120]:
        backend.add_keyframe(kf, run["imu"])
    wild = np.eye(4)
    wild[:3, 3] = [3.0, 0.0, 0.0]               # claims a 3 m jump: the IMU and VO both disagree
    assert backend.apply(LoopUpdate(added=[loop(1, 10, 110, run["truth"]),
                                           loop(2, 20, 115, run["truth"], wild)])) == [2]
    assert set(backend.loops) == {1}
    backend.apply(LoopUpdate(retracted=[1]))
    assert backend.loops == {}


def test_imu_must_be_given_exactly_when_enabled(run):
    kf0 = run["keyframes"][0]
    with pytest.raises(ValueError):
        IncrementalBackend().add_keyframe(kf0, run["imu"])
    with pytest.raises(ValueError):
        IncrementalBackend(use_imu=True, R_level=run["R_level"]).add_keyframe(kf0)
    with pytest.raises(ValueError):
        IncrementalBackend(use_imu=True)        # no levelling rotation
