# IMU noise tuning on EuRoC, confirmed on the D455

Follows the review of PR #625: inflate all four Allan noise terms rather than only the accel random
walk, choose the factor on EuRoC by ATE (not from one run's end gap), then confirm on the D455.

**Result:** all four terms ×10 (`IMU_NOISE_SCALE` in `backend/imu_fusion/preintegration.py`). On
EuRoC the IMU then helps or ties on all 11 sequences, with and without loop closure. On the four
D455 recordings it improves the start-to-end gap in 7 of 8 position cells and 6 of 8 rotation cells.

## Setup

- **Data.** EuRoC MAV, all 11 sequences (`slam_tools/fetch_euroc.py`). Depth from the stereo pair
  (`slam_core/io/euroc.py`, StereoSGBM on the rectified pair); our VO and loop closure module,
  every 2nd frame, depth up to 8 m (`run_tum_loop.py --set zmax=8`; with 4 m VO lost track 139
  times on MH_01).
- **Replays.** VO runs once per sequence; each IMU setting is a replay of its keyframes and loops
  through `IncrementalBackend` (`slam_tools/euroc_imu_sweep.py`). ATE of the keyframe poses
  against EuRoC's ground truth, rigid alignment. EuRoC's own IMU noise values
  (`imu0/sensor.yaml`) are the base that gets scaled.
- **Choice, fixed before the results.** The setting with the lowest geometric mean of
  ATE(with IMU) / ATE(without IMU), over the tuning sequences and over with/without loops.
  Tuned on the machine hall (MH_01-05); the Vicon rooms (V1, V2) are held out.
- **Swept.** Scale ×1, 2, 5, 10, 20, 50 on all four terms; gravity estimated from 4, 10 or 20
  keyframes.

Two fixes were needed before the IMU could be judged at all, and are part of this branch:

1. **Starting gyro bias.** EuRoC's gyro bias is 0.078 rad/s, four standard deviations outside the
   bias prior, and starting from zero dragged MH_01 7 m off (VO alone: 0.19 m). The backend now
   estimates it from VO's rotations over the first keyframes when the start was not still (as VIO
   systems initialize it); on EuRoC it lands within 0.001-0.008 rad/s of the truth.
2. **IMU starting after the camera.** MH_05's camera starts 20 ms before its IMU; the first sample
   is now repeated back to the first keyframe (at most 50 ms, `pad_imu_start`).

## EuRoC: the choice

IMU error / no-IMU error, geometric mean over the machine hall (below 1 = the IMU helps):

| scale | gravity 4 kf | 10 kf | 20 kf |
|---|---|---|---|
| ×1 (raw Allan) | 1.153 | 0.959 | 0.950 |
| ×2 | 0.765 | 0.677 | 0.666 |
| ×5 | 0.468 | 0.451 | 0.451 |
| **×10** | **0.389** | 0.390 | 0.391 |
| ×20 | 0.412 | 0.414 | 0.414 |
| ×50 | 0.463 | 0.463 | 0.463 |

Chosen: ×10, gravity from 4 keyframes (the window hardly matters once the noise is inflated). On
the held-out Vicon rooms ×10 gives 0.649, which is also the best of any setting there.

## EuRoC: per sequence (ATE of keyframes, m; gravity from 4 keyframes)

Without loop closure:

| sequence | no IMU | ×1 | ×2 | ×5 | **×10** | ×20 | ×50 |
|---|---|---|---|---|---|---|---|
| MH_01_easy | 0.193 | 0.650 | 0.449 | 0.175 | **0.084** | 0.126 | 0.167 |
| MH_02_easy | 0.195 | 0.405 | 0.319 | 0.149 | **0.079** | 0.078 | 0.093 |
| MH_03_medium | 0.182 | 0.418 | 0.300 | 0.210 | **0.179** | 0.168 | 0.158 |
| MH_04_difficult | 3.075 | 0.385 | 0.333 | 0.301 | **0.297** | 0.319 | 0.422 |
| MH_05_difficult | 3.497 | 0.530 | 0.274 | 0.156 | **0.153** | 0.167 | 0.208 |
| V1_01_easy (held out) | 0.126 | 0.105 | 0.082 | 0.075 | **0.073** | 0.072 | 0.078 |
| V1_02_medium (held out) | 0.214 | 0.172 | 0.136 | 0.110 | **0.095** | 0.094 | 0.112 |
| V1_03_difficult (held out) | 0.512 | 0.238 | 0.229 | 0.243 | **0.248** | 0.247 | 0.244 |
| V2_01_easy (held out) | 0.163 | 0.210 | 0.177 | 0.159 | **0.150** | 0.147 | 0.150 |
| V2_02_medium (held out) | 0.581 | 0.401 | 0.350 | 0.344 | **0.349** | 0.361 | 0.393 |
| V2_03_difficult (held out) | 2.663 | 0.662 | 0.641 | 0.716 | **0.813** | 1.088 | 1.896 |

With loop closure:

| sequence | no IMU | ×1 | ×2 | ×5 | **×10** | ×20 | ×50 |
|---|---|---|---|---|---|---|---|
| MH_01_easy | 0.048 | 0.361 | 0.151 | 0.048 | **0.041** | 0.040 | 0.043 |
| MH_02_easy | 0.050 | 0.120 | 0.064 | 0.044 | **0.042** | 0.044 | 0.045 |
| MH_03_medium | 0.050 | 0.084 | 0.066 | 0.050 | **0.046** | 0.044 | 0.043 |
| MH_04_difficult | 0.449 | 0.183 | 0.145 | 0.125 | **0.125** | 0.131 | 0.150 |
| MH_05_difficult | 0.163 | 0.177 | 0.120 | 0.094 | **0.095** | 0.101 | 0.106 |
| V1_01_easy (held out) | 0.041 | 0.070 | 0.050 | 0.041 | **0.040** | 0.040 | 0.040 |
| V1_02_medium (held out) | 0.032 | 0.071 | 0.050 | 0.037 | **0.032** | 0.028 | 0.028 |
| V1_03_difficult (held out) | 0.063 | 0.076 | 0.059 | 0.051 | **0.051** | 0.051 | 0.054 |
| V2_01_easy (held out) | 0.063 | 0.096 | 0.077 | 0.067 | **0.062** | 0.058 | 0.056 |
| V2_02_medium (held out) | 0.106 | 0.147 | 0.106 | 0.088 | **0.086** | 0.091 | 0.093 |
| V2_03_difficult (held out) | 1.035 | 0.406 | 0.344 | 0.352 | **0.438** | 0.447 | 0.634 |

Raw Allan values (×1) make the IMU hurt on most easy sequences, the same thing PR #625 saw on the
D455. The IMU helps most where VO struggles (MH_04/05, V2_03: tracking lost on 10-26% of frames).
V2_03 without loops prefers a smaller factor (×2); a single factor for all sequences is a
compromise.

## D455: confirmation

The four recordings of the "IMU Testing" doc (walks that start and end at the same spot), scored
like the doc: start-to-end gap of the per-frame trajectory, position (m) and rotation (deg). Same
keyframes, loops and IMU files as the doc's runs; the old backend (PoseGraphBackend on `backend`)
reproduces the doc's numbers exactly. The new backend uses its defaults, chosen on EuRoC, with
nothing adjusted for these recordings. Reproduce the table with `slam_tools/backend/d455_compare.py`
(its docstring says how to check out the old backend).

| bag | VO only | loops, no IMU | loops + IMU: old → new | no loops + IMU: old → new |
|---|---|---|---|---|
| 1 | 0.147, 8.2 | 0.061, 6.6 | 0.037, 2.8 → **0.010**, 3.7 | 0.128, 2.7 → **0.095**, 4.4 |
| 2 | 0.182, 2.4 | 0.056, 1.2 | 0.072, 1.4 → **0.041, 0.5** | 0.146, 1.8 → **0.140, 0.5** |
| 3 | 0.430, 10.2 | 0.150, 6.2 | 0.109, 2.8 → **0.055, 2.3** | 0.172, 2.8 → 0.185, **1.0** |
| 4 | 0.115, 1.2 | 0.028, 1.7 | 0.031, 4.1 → **0.030, 2.5** | 0.143, 4.6 → **0.060, 1.5** |

Bag 4, where the IMU used to make good VO worse, improves most (no loops: 0.143 m / 4.6° →
0.060 m / 1.5°). Not everything improves: bag 1's rotation gets worse (2.8° → 3.7° with loops),
and on bag 4 with loops the IMU still doesn't beat loops alone in rotation (2.5° vs 1.7°). A
start-to-end gap is one number per recording, so these are a sanity check, not a measurement of
accuracy along the path.

## Limits

- The D455 comparison reuses the keyframes, loops and IMU from the doc's own runs, so old and new
  backends see identical input. Re-running VO from the raw recordings was not done: they are
  realsense2_camera ROS 2 bags (`/camera/camera/...` topics), which `vo.py --play` cannot read;
  `slam_core/io/ros2bag.py` on main can, and a re-run also has to pick the IR or color stream and
  the matching `T_cam_imu`.
- One VO run per sequence; the replays are deterministic, VO is not exactly (RANSAC).
- EuRoC's IMU and flying differ from the D455 on a walking humanoid. The factor transfers to the
  D455 recordings above, but it was not tuned while walking.
- Loose coupling: the IMU only adds factors between keyframes. As the review notes, the bigger gain
  during walking is likely the IMU as a motion prior for the tracker, which is not done here.
