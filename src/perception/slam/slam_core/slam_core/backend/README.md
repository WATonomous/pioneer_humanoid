# Pose-graph backend

`IncrementalBackend` in `incremental.py` maintains an incremental GTSAM iSAM2 pose graph, with
optional IMU factors.

For each `Keyframe`, it adds a pose variable. The first pose gets a prior; each later
pose gets a `BetweenFactorPose3` from the relative VO pose and its covariance. A later
keyframe's initial estimate is the previous keyframe's *optimized* pose plus VO's relative
step, so it stays in the same frame as the graph (VO's own odometry pose drifts away from
that frame once the IMU or a loop corrects the trajectory).

Loops come from the loop closure detector as a `LoopUpdate` (`slam_core.loop_closure`):
`added` loops become between factors with a robust loss (Huber by default, or
`loop_kernel="cauchy"`), and `retracted` loop ids are removed from the graph again. After
loops change, `settle_iters` (3) extra iSAM2 updates let the trajectory finish bending: one
update is a single solver step. Then each new loop's residual is checked against its own
covariance (chi-square, 99.9%); a loop the rest of the graph strongly disagrees with is
taken back out and reported as rejected.

```python
backend = IncrementalBackend()
backend.add_keyframe(keyframe)
rejected = backend.apply(loop_update)     # ids of loops the graph check took back out
poses = backend.poses()                   # {keyframe id: 4x4}
```

`add_keyframe` also returns a list of rejected loop ids (only ever non-empty when keyframes
held back for gravity, and the loops that waited for them, go in). It raises `ValueError`
for a duplicate or unknown keyframe or keyframe stamps that do not increase; `apply` raises
`ValueError` for a loop naming a keyframe that was never added.

## IMU factors (optional)

Replay: pass the whole IMU recording with each keyframe.

```python
from slam_core.backend.imu_fusion.imu import read_imu

imu = read_imu("imu.txt")            # (stamp, gyro, accel) for the whole recording
backend = IncrementalBackend(use_imu=True)
for keyframe in keyframes:
    backend.add_keyframe(keyframe, imu)
```

Live: push samples as they arrive, and add keyframes without IMU data.

```python
backend = IncrementalBackend(live_imu=True)
backend.add_imu(stamp, gyro, accel)  # one sample or N, from the IMU callback
try:
    backend.add_keyframe(keyframe)
except ImuNotReadyError:             # the IMU has not reached this keyframe yet: nothing changed,
    ...                              # keep the keyframe and retry after more add_imu
```

The buffer drops samples once no IMU factor can need them.

With the IMU each keyframe also gets a velocity and an IMU bias variable. The first keyframe
gets loose priors on both. Each later keyframe gets an `ImuFactor` from the IMU readings
between it and the newest keyframe in time (not VO's `prev_id`, which can be older after a
tracking recovery), preintegrated by `imu_fusion/preintegration.py`, and a bias random-walk
factor between the two bias variables.

**Noise values.** `imu_noise` takes the IMU's four noise terms as measured (Allan values: gyro
and accel noise density, gyro and accel random walk; default `D455_ALLAN`, our Kalibr run;
`slam_core.io.euroc.load_imu_noise` reads EuRoC's). All four are inflated by `imu_noise_scale`
(default `IMU_NOISE_SCALE` = 10): Allan values come from a still IMU on a desk, and taken as
they are they made the IMU override good VO. The factor was chosen on EuRoC by ATE with
`slam_tools/euroc_imu_sweep.py` (tuned on the machine hall, checked on the held-out Vicon rooms;
numbers in `preintegration.py`).

- **Every keyframe or none.** With `use_imu`, `add_keyframe` without IMU data raises
  `ValueError`, and the other way round.
- **The IMU must cover every keyframe interval**, or `add_keyframe` raises `ValueError`.
- **Camera-IMU extrinsic.** `T_cam_imu` (constructor argument, default `T_CAM_IMU` in
  `preintegration.py`) is the IMU's pose in the left IR camera frame. It is derived (the
  factory color-to-IR transform times the Kalibr color-camera result), not measured directly.
- **Solver.** The IMU graph uses QR factorization. The default Cholesky raised
  `IndeterminateSystemException` on a long real run, where the bias random-walk sigmas
  (about 1e-6 per keyframe) sit next to the 0.02 bias prior.

### Gravity and the levelled frame

The IMU factors assume gravity points along +y in the graph's frame. VO's frame is just the
first camera pose, which is usually tilted. Either:

- pass `R_level`, the levelling rotation, to the constructor; or
- leave it `None`: the first `gravity_keyframes` keyframes (default 4, at least 3) are held
  back, gravity is estimated from them (`imu_fusion/gravity.py`), and they are inserted
  levelled. Yaw cannot be observed from gravity, so keyframe 0's yaw and position stay pinned.

While keyframes are held back they are not in the graph yet (`poses()` leaves them out), and a
loop that touches one waits and goes through `apply` as soon as it is inserted. A queued loop
that is retracted meanwhile is dropped.

**Starting gyro bias.** The first `gravity_keyframes` keyframes are held back even when `R_level`
is given, to estimate the gyro bias before the graph starts:

- if the robot stood still between the first two keyframes (the gyro and accelerometer readings
  barely vary over at least 0.5 s), the mean gyro reading there is the bias;
- otherwise, from VO's rotations: the bias that makes the integrated gyro turn the camera as
  much as VO says it turned between the held-back keyframes (as VIO systems initialize it).

The graph keeps estimating the bias after that. Without this, a gyro bias outside the prior
(EuRoC's IMU: 0.078 rad/s) dragged a whole EuRoC trajectory 7 m off.

## Replay and tests

```bash
python slam_tools/backend/replay_vo_keyframes.py keyframes.txt kf_vo.txt \
    --loops loops.txt --imu imu.txt --output trajectory.txt
cd slam_core && pytest tests -q   # test_incremental_backend*.py
```

`--imu` is optional; `--imu-noise FILE` and `--imu-noise-scale K` set the noise values. If the
camera started a few ms before the IMU, the first sample is repeated back to the first keyframe
(`imu_fusion.imu.pad_imu_start`, at most 50 ms). `--t-cam-imu FILE` (needs `--imu`) gives the IMU's 4x4 pose in the camera
frame the keyframes are in, as a text file; the default is the left IR camera calibration, so
use it when the VO ran on another camera (for example the color camera). The IMU tests use
synthetic data (`tests/imu_synthetic.py`): a known camera motion with a pitch drift added to
the VO and an ideal IMU at the Kalibr mount. `slam_tools/backend/evaluate_loop_robustness.py`
sweeps false-loop errors for a plain Gaussian, Huber and Cauchy loop factor (with the
chi-square check off, so it shows the robust loss alone).

EuRoC (stereo, with ground truth): `slam_tools/fetch_euroc.py` downloads single sequences,
`slam_tools/run_tum_loop.py SEQUENCE --set zmax=8` runs VO on one (depth from the stereo pair,
`slam_core.io.euroc`) and writes the IMU files for a replay, and `slam_tools/euroc_imu_sweep.py`
replays all of them through this backend for a grid of noise scales.

## Not handled

This module handles pose-graph optimization only. It does not detect loops (that is
`slam_core.loop_closure`), consume ROS topics, publish TF, or save and reload a graph.
For the IMU path:

- The camera-IMU time offset is supported (`imu_time_offset`, `--imu-time-offset` in the replay tool) but defaults to 0:
  Kalibr found about -2.8 ms, and its sign convention is not recorded in the repo (see `IMU_TIME_OFFSET` in
  `imu_fusion/preintegration.py`). On the D455 office recordings either sign moves the result by at most 1 cm and 0.1 deg.
- Velocity and bias estimates are not exposed through a public method.
- The noise inflation was chosen on EuRoC and checked on four D455 recordings, not tuned on the
  robot while walking.
- A `tracking_gap` keyframe is treated like any other: it relies on its large covariance.

The runtime needs NumPy and the GTSAM Python bindings. GTSAM is an optional extra in
this package's `pyproject.toml`; install it with `pip install -e ".[backend]"`.
