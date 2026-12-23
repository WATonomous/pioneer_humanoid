"""IncrementalBackend with IMU factors, on synthetic data (tests ported from PR #625's PoseGraphBackend tests).

Step 1 tests give the levelling rotation (the true one), so they check the IMU factors themselves. Step 2 tests check the
levelling estimated from the first keyframes, loops queued during that wait, and the still-start gyro bias. Step 3 tests
check the live IMU buffer (add_imu, ImuNotReadyError, trimming).
"""
import numpy as np
import pytest

pytest.importorskip("gtsam")

import gtsam  # noqa: E402
from gtsam.symbol_shorthand import B, V, X  # noqa: E402

from imu_synthetic import G_WORLD, IMU_RATE, KF_DT, N_KEYFRAMES, T_world_cam, make_imu, make_keyframes, tilt_error_deg  # noqa: E402
from slam_core.backend.imu_fusion.imu import imu_between, pad_imu_start  # noqa: E402
from slam_core.backend.imu_fusion.preintegration import T_CAM_IMU, make_params, preintegrate  # noqa: E402
from slam_core.backend.incremental import (ImuNotReadyError, IncrementalBackend, gyro_bias_from_rotations,  # noqa: E402
                                           still_start_gyro_bias)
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
        IncrementalBackend(use_imu=True, gravity_keyframes=2)   # too few keyframes to estimate gravity


# ---- Step 2: gravity estimated from the first keyframes, loops queued meanwhile, still-start gyro bias

@pytest.fixture(scope="module")
def levelled(run):
    backend = IncrementalBackend(use_imu=True)        # no R_level: estimated from the first 4 keyframes
    for kf in run["keyframes"]:
        backend.add_keyframe(kf, run["imu"])
    return backend


def test_gravity_levelling_finds_initial_tilt(run, levelled):
    assert tilt_error_deg(levelled.pose(0), run["truth"][0]) < 0.5            # the true start is tilted 15 deg
    assert tilt_error_deg(levelled.pose(N_KEYFRAMES - 1), run["truth"][-1]) < 1.0
    assert levelled.still_start_bias is None                                  # this camera moves from the start


def test_loop_to_held_back_keyframe_is_queued_then_added(run):
    backend, kfs = IncrementalBackend(use_imu=True), run["keyframes"]
    for kf in kfs[:3]:
        assert backend.add_keyframe(kf, run["imu"]) == []                     # held back: gravity not known yet
    assert backend.apply(LoopUpdate(added=[loop(1, 0, 2, run["truth"])])) == []
    assert backend.loops == {} and [L.id for L in backend.pending_loops] == [1]
    with pytest.raises(ValueError):
        backend.apply(LoopUpdate(added=[loop(2, 0, 7, run["truth"])]))       # keyframe 7 was never added
    assert backend.add_keyframe(kfs[3], run["imu"]) == []                     # 4th: gravity, insert, then the loop
    assert set(backend.loops) == {1} and backend.pending_loops == [] and len(backend.keys()) == 4


def test_queued_loop_retracted_before_insert_is_dropped(run):
    backend, kfs = IncrementalBackend(use_imu=True), run["keyframes"]
    for kf in kfs[:3]:
        backend.add_keyframe(kf, run["imu"])
    backend.apply(LoopUpdate(added=[loop(1, 0, 2, run["truth"])]))
    backend.apply(LoopUpdate(retracted=[1]))
    backend.add_keyframe(kfs[3], run["imu"])
    assert backend.loops == {} and backend.pending_loops == []


# A camera that sits still (tilted, as keyframe 0 of the synthetic run) with a gyro that reads `bias` plus noise. VO's first
# keyframe is at t = 0 and the next only after 1.5 s (VO makes keyframes when it moves; standing still it makes none)
def still_scenario(bias, n_kf=8, seed=0):
    rng = np.random.default_rng(seed)
    stamps = [0.0] + [1.5 + 0.2 * k for k in range(n_kf - 1)]
    t = np.arange(-0.05, stamps[-1] + 0.05, 1.0 / 200)
    R = (T_world_cam(0.0) @ T_CAM_IMU)[:3, :3]
    gyro = bias + rng.normal(0, 0.003, (len(t), 3))
    accel = R.T @ (-G_WORLD) + rng.normal(0, 0.01, (len(t), 3))
    kfs = [Keyframe(id=k, prev_id=k - 1, stamp=s, T_prev_kf=np.eye(4), covariance=covariance_from_sigmas(0.01, 0.02),
                    T_odom_kf=np.eye(4)) for k, s in enumerate(stamps)]
    return kfs, (t, gyro, accel)


def test_still_start_gyro_bias_detects_still_and_moving(run):
    bias = np.array([0.01, -0.02, 0.005])
    kfs, (t, gyro, accel) = still_scenario(bias)
    assert np.allclose(still_start_gyro_bias(t, gyro, accel, 0.0, 1.5), bias, atol=1e-3)
    stamp, g, a = run["imu"]
    assert still_start_gyro_bias(stamp, g, a, 0.0, 1.5) is None               # the synthetic run moves from t = 0
    assert still_start_gyro_bias(t, gyro, accel, 0.0, 0.3) is None            # too short to trust


def test_backend_starts_from_the_still_start_gyro_bias(run):
    bias = np.array([0.01, -0.02, 0.005])                                     # 0.6 deg/s: big enough to matter
    kfs, imu = still_scenario(bias)
    backend = IncrementalBackend(use_imu=True)
    for kf in kfs:
        backend.add_keyframe(kf, imu)
    assert np.allclose(backend.still_start_bias, bias, atol=1e-3)
    last = kfs[-1].id
    assert np.allclose(backend.estimate.atConstantBias(B(last)).gyroscope(), bias, atol=2e-3)
    assert tilt_error_deg(backend.pose(last), run["truth"][0]) < 0.5         # levelled and not rotating away
    assert backend.start_gyro_bias_source == "still"


# A gyro bias the size of EuRoC's (0.08 rad/s about one axis, 4.6 deg/s), on the synthetic run that moves from the start
BIG_GYRO_BIAS = np.array([0.003, -0.021, 0.078])


def test_gyro_bias_from_rotations_with_true_rotations(run):
    # With exact camera rotations the bias comes out exactly, though the camera never stops moving
    stamp, gyro, accel = run["imu"]
    kf_stamps = np.array([kf.stamp for kf in run["keyframes"][:4]])
    rotations = [T[:3, :3] for T in run["truth"][:4]]
    b = gyro_bias_from_rotations(stamp, gyro + BIG_GYRO_BIAS, accel, kf_stamps, rotations, make_params(T_CAM_IMU))
    assert np.allclose(b, BIG_GYRO_BIAS, atol=1e-4)
    # an absurd answer (VO wildly wrong) is refused rather than used
    wrong = [rotations[0]] + [R @ gtsam.Rot3.Rz(0.5 * (k + 1)).matrix() for k, R in enumerate(rotations[1:])]
    assert gyro_bias_from_rotations(stamp, gyro, accel, kf_stamps, wrong, make_params(T_CAM_IMU)) is None


def test_big_gyro_bias_without_a_still_start(run):
    # Regression for EuRoC: starting the bias at zero, a 0.08 rad/s bias is 4 sigma outside the bias prior and the IMU
    # dragged the trajectory 7 m off. Now the backend starts from the bias VO's rotations imply. The synthetic VO drifts
    # 0.1 deg in pitch per keyframe (0.009 rad/s), which shows up in that first estimate; the graph then refines it
    stamp, gyro, accel = run["imu"]
    imu = (stamp, gyro + BIG_GYRO_BIAS, accel)
    backend = IncrementalBackend(use_imu=True)
    for kf in run["keyframes"]:
        backend.add_keyframe(kf, imu)
    assert backend.start_gyro_bias_source == "vo" and backend.still_start_bias is None
    assert np.linalg.norm(backend.bias0.gyroscope() - BIG_GYRO_BIAS) < 0.015
    last = run["keyframes"][-1].id
    assert np.linalg.norm(backend.estimate.atConstantBias(B(last)).gyroscope() - BIG_GYRO_BIAS) < 0.005
    assert tilt_error_deg(backend.pose(last), run["truth"][-1]) < 1.0
    pos = max(np.linalg.norm(backend.pose(kf.id)[:3, 3] - t[:3, 3]) for kf, t in zip(run["keyframes"], run["truth"]))
    assert pos < 0.5


def test_given_levelling_still_estimates_the_starting_bias(run):
    # R_level only says which way is down; the gyro bias is still unknown and is estimated the same way
    stamp, gyro, accel = run["imu"]
    backend = IncrementalBackend(use_imu=True, R_level=run["R_level"])
    for kf in run["keyframes"][:3]:
        backend.add_keyframe(kf, (stamp, gyro + BIG_GYRO_BIAS, accel))
    assert backend.keys() == []                                               # waiting for the bias estimate
    backend.add_keyframe(run["keyframes"][3], (stamp, gyro + BIG_GYRO_BIAS, accel))
    assert backend.keys() == [0, 1, 2, 3] and backend.start_gyro_bias_source == "vo"
    assert np.linalg.norm(backend.bias0.gyroscope() - BIG_GYRO_BIAS) < 0.015
    assert np.allclose(backend.T_level[:3, :3], run["R_level"])               # the given levelling is kept


# ---- Step 3: live IMU buffer

def test_streaming_imu_matches_whole_recording(run, levelled):
    # Live use: the IMU pushed in small chunks as it would arrive, each keyframe added once the IMU has reached it
    stamp, gyro, accel = run["imu"]
    backend, i, not_ready, max_buffer = IncrementalBackend(live_imu=True), 0, 0, 0
    for kf in run["keyframes"]:
        while True:
            try:
                backend.add_keyframe(kf)
                break
            except ImuNotReadyError:            # the IMU is behind this keyframe: feed the next chunk, retry
                not_ready += 1
                backend.add_imu(stamp[i:i + 7], gyro[i:i + 7], accel[i:i + 7])
                i += 7
        max_buffer = max(max_buffer, len(backend._buffered()[0]))
    diff = max(np.abs(backend.pose(kf.id) - levelled.pose(kf.id)).max() for kf in run["keyframes"])
    assert diff < 1e-6                          # the same answer as replaying the whole recording
    assert not_ready > 0                        # and the not-ready path really ran
    # Trimmed as keyframes go in: at most the gravity wait (4 keyframes) plus a chunk, never the whole recording
    assert max_buffer < 4 * KF_DT * IMU_RATE + 10


def test_not_ready_changes_nothing_and_retry_works(run):
    stamp, gyro, accel = run["imu"]
    kfs, backend = run["keyframes"], IncrementalBackend(live_imu=True)
    early = stamp < 0.9
    for t, g, a in zip(stamp[early], gyro[early], accel[early]):   # one sample at a time, as an IMU callback would
        backend.add_imu(t, g, a)
    for kf in kfs[:5]:                                              # up to 0.8 s
        backend.add_keyframe(kf)
    with pytest.raises(ImuNotReadyError):
        backend.add_keyframe(kfs[5])                                # 1.0 s, but the IMU stops before 0.9 s
    assert backend.keys() == [0, 1, 2, 3, 4] and backend.last_id == 4
    backend.add_imu(stamp[~early], gyro[~early], accel[~early])
    backend.add_keyframe(kfs[5])                                    # the same keyframe, retried
    assert backend.keys() == [0, 1, 2, 3, 4, 5]


def test_streaming_rejects_bad_input(run):
    stamp, gyro, accel = run["imu"]
    kf0 = run["keyframes"][0]
    with pytest.raises(ValueError):
        IncrementalBackend(use_imu=True).add_imu(stamp[0], gyro[0], accel[0])   # add_imu without live_imu
    backend = IncrementalBackend(live_imu=True)
    with pytest.raises(ImuNotReadyError):
        backend.add_keyframe(kf0)                                   # no IMU yet: waits, never silently VO-only
    backend.add_imu(stamp[20:40], gyro[20:40], accel[20:40])
    with pytest.raises(ValueError):
        backend.add_imu(stamp[30], gyro[30], accel[30])             # goes back in time
    with pytest.raises(ValueError):
        backend.add_imu(stamp[40:42], gyro[40:43], accel[40:42])    # lengths differ
    with pytest.raises(ValueError):
        backend.add_keyframe(kf0)                                   # the IMU starts after keyframe 0 (stamp[20] > 0)
    with pytest.raises(ValueError):
        backend.add_keyframe(kf0, run["imu"])                       # buffer and whole recording mixed
    assert backend.keys() == [] and backend.pending == []


TIME_OFFSET = 0.0028      # s, the size of our Kalibr camera-IMU offset


@pytest.mark.parametrize("live", [False, True])
def test_imu_time_offset_undoes_a_shifted_imu_clock(run, levelled, live):
    # An IMU whose stamps read TIME_OFFSET early: imu_time_offset=TIME_OFFSET puts them back on the camera's clock, so
    # the answer is the one with correct stamps; left at 0, the same data gives a different trajectory. Both the whole
    # recording (add_keyframe) and the live buffer (add_imu) are shifted
    stamp, gyro, accel = run["imu"]
    early = pad_imu_start(stamp - TIME_OFFSET, gyro, accel, run["keyframes"][0].stamp - TIME_OFFSET)

    def replay(offset):
        backend = IncrementalBackend(live_imu=live, use_imu=True, imu_time_offset=offset)
        if live:
            backend.add_imu(*early)
        for kf in run["keyframes"]:
            backend.add_keyframe(kf, None if live else early)
        return max(np.abs(backend.pose(kf.id) - levelled.pose(kf.id)).max() for kf in run["keyframes"])

    assert replay(TIME_OFFSET) < 1e-6
    assert replay(0.0) > 1e-4


def test_imu_time_offset_defaults_to_zero_until_the_kalibr_sign_is_checked():
    # preintegration.IMU_TIME_OFFSET: Kalibr found "about -2.8 ms", but its sign convention is not recorded in the repo
    from slam_core.backend.imu_fusion.preintegration import IMU_TIME_OFFSET
    assert IMU_TIME_OFFSET == 0.0 and IncrementalBackend(use_imu=True).imu_time_offset == 0.0


def test_imu_start_padding():
    # The camera starting 20 ms before the IMU (EuRoC MH_05): the first sample is repeated back to the first keyframe
    stamp, gyro, accel = np.array([1.02, 1.025]), np.array([[1.0, 2, 3], [4, 5, 6]]), np.array([[7.0, 8, 9], [1, 2, 3]])
    s, g, a = pad_imu_start(stamp, gyro, accel, 1.0)
    assert np.allclose(s, [1.0, 1.02, 1.025]) and np.allclose(g[0], gyro[0]) and np.allclose(a[0], accel[0])
    assert pad_imu_start(stamp, gyro, accel, 1.021)[0] is stamp             # IMU already covers it: unchanged
    with pytest.raises(ValueError):
        pad_imu_start(stamp, gyro, accel, 0.9)                              # 120 ms: too much to invent


def test_default_noise_inflates_all_four_allan_terms():
    # Review of PR #625: inflate all four measured noise terms, not only the accel random walk. The factor was chosen on
    # EuRoC (preintegration.IMU_NOISE_SCALE); scale 1 gives the raw Allan values
    from slam_core.backend.imu_fusion.preintegration import D455_ALLAN, IMU_NOISE_SCALE
    n = IncrementalBackend(use_imu=True).imu_noise
    raw = IncrementalBackend(use_imu=True, imu_noise_scale=1).imu_noise
    assert raw == D455_ALLAN and IMU_NOISE_SCALE == 10
    assert np.allclose([n.gyro_noise, n.accel_noise, n.gyro_random_walk, n.accel_random_walk],
                       [10 * D455_ALLAN.gyro_noise, 10 * D455_ALLAN.accel_noise, 10 * D455_ALLAN.gyro_random_walk,
                        10 * D455_ALLAN.accel_random_walk])
