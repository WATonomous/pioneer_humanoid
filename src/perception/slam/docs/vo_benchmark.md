# VO frontend benchmark

Raw visual odometry only (no backend, no loop closure, no IMU), except the last section,
which adds the GTSAM backend + IMU on the D455 office bags.
TUM: ATE RMSE vs ground truth (`evo_ape -a`, every frame).
D455 bag 001: start-to-end loop error on a 360° turn (color camera + aligned depth).

## Tracker vs prototype

| Sequence | Prototype `vo.py` | Tracker (`frontend/tracker.py`) |
|---|---|---|
| fr1/xyz | 6.4 cm | **4.4 cm** |
| fr1/desk | 7.5 cm | **6.3 cm** |
| fr1/desk2 | 12.6 cm | **11.7 cm** |
| fr1/room | **16.9 cm** | 27.2 cm |
| D455 bag 001 (loop) | 9.3 cm / **3.2°** | **4.9 cm** / 6.0° |

RTAB-Map VO only on bag 001: 11.0 cm / 8.8°.

The tracker tracks 100% of frames on every sequence above. It is more accurate in
translation; the prototype is better in rotation and on the long fr1/room loop.
Rotation drift is the main target for IMU fusion.

## Keyframe threshold (`--kf-min-inliers`)

| | 100 (default) | 50 |
|---|---|---|
| fr1/xyz | 4.4 cm | 6.0 cm |
| fr1/desk | 6.3 cm | 4.8 cm |
| fr1/desk2 | 11.7 cm | 9.6 cm |
| fr1/room | 27.2 cm | 20.5 cm |
| D455 bag 001 (loop) | 4.9 cm / 6.0° | 7.9 cm / 5.4° |

Holding keyframes longer (50) improves TUM on average but hurts translation on our D455
bag. The default stays 100; worth re-testing on more D455 bags.

## Other findings
- Runs are deterministic (fixed RANSAC seed), so single-run comparisons are valid.
- Restricting depth to 0.3-4 m made fr1/room worse (27.2 -> 34.2 cm) and did not change
  the desk sequences, so it was not adopted.

## Reproduce

    # tracker
    PYTHONPATH=slam_core python slam_tools/run_offline.py data/rgbd_dataset_freiburg1_desk --out traj.txt
    evo_ape tum data/rgbd_dataset_freiburg1_desk/groundtruth.txt traj.txt -a
    # prototype
    PYTHONPATH=slam_core python slam_tools/run_tum_loop.py data/rgbd_dataset_freiburg1_desk --loop-mode none --step 1 --out proto_desk
    # D455 bag
    PYTHONPATH=slam_core python slam_tools/run_offline.py data/d455_001 --bag --out traj_001.txt

## VIO on the D455 office bags (new tracker + GTSAM backend + IMU)

Same 4 office bags as the IMU testing doc (`d455_bag1-4`), all loops back to the start, no ground truth,
so the metric is **loop error** (start vs end pose). No loop closure in any row, so this is odometry only.

| bag | Tracker VO | **Tracker + IMU** | Prototype VO | Prototype + IMU |
|---|---|---|---|---|
| 1 | 0.104 m / 4.9° | **0.069 m / 3.3°** | 0.147 m / 8.2° | 0.128 m / 2.7° |
| 2 | 0.187 m / 17.6° | **0.106 m / 2.1°** | 0.182 m / 2.4° | 0.146 m / 1.8° |
| 3 | 0.325 m / 44.1° | **0.197 m / 5.0°** | 0.430 m / 10.2° | 0.172 m / 2.8° |
| 4 | 0.067 m / 4.7° | **0.052 m / 3.6°** | 0.115 m / 1.2° | 0.143 m / 4.6° |
| **avg** | 0.171 m / 17.8° | **0.106 m / 3.5°** | 0.219 m / 5.5° | 0.147 m / 3.0° |

Prototype numbers are its own runs (`live_trajectories/no_loops/`). Backend without IMU gave the same
numbers as raw VO for both trackers (no new measurements to correct with), so it is left out.

### Findings
- **The IMU fixes the tracker's rotation drift.** Raw VO rotation error comes almost entirely from frames
  where tracking was lost and the pose coasted at constant velocity (bag3: three lost stretches account
  for ~50° of jumps). The gap keyframes are flagged, and the IMU factors bridge them: bag3 44.1° → 5.0°,
  bag2 17.6° → 2.1°.
- **With IMU, the tracker beats the prototype on translation on 3 of 4 bags** (avg 0.106 vs 0.147 m, about 28% less).
- **Rotation is slightly behind the prototype** (avg 3.5° vs 3.0°), almost all from bag3, the bag with the
  most tracking loss. The prototype re-localizes against its last 5 keyframes after a loss (`recover_kfs`);
  the tracker does not yet. That is the next frontend improvement.
- Caveat: one loop-error number per bag, 4 bags, no ground truth. Fair comparison (same data, same metric),
  but not an accuracy figure like ATE on TUM.

### Calibration note: use the color camera's T_cam_imu
The backend's default `T_CAM_IMU` is for the **left IR camera** (the prototype tracked on IR). The tracker
tracks on **color**, so it needs `T_color_imu = inv(T_infra1_color) @ T_CAM_IMU`, with `T_infra1_color`
from the bag's `/tf_static` (5.9 cm, the D455 baseline). Using the IR matrix puts the IMU ~6 cm off and
hurts most during turns. `slam_tools/make_t_color_imu.py` builds the file once.

### Reproduce (VIO)
    # 1. VO + backend input files
    PYTHONPATH=slam_core python slam_tools/run_offline.py <bag> --bag --out vo.txt --run-dir run/
    cp <bag>/live_trajectories/vo_run/imu.txt run/
    # 2. color extrinsic (once)
    PYTHONPATH=slam_core python slam_tools/make_t_color_imu.py <bag> T_color_imu.txt
    # 3. backend + IMU, then expand keyframes to every frame
    PYTHONPATH=slam_core python slam_tools/backend/replay_vo_keyframes.py run/keyframes.txt run/kf_vo.txt \
        --imu run/imu.txt --t-cam-imu T_color_imu.txt --output run/vio_kf.txt
    PYTHONPATH=slam_core python slam_tools/backend/export_backend_trajectory.py run/vio_kf.txt run/frames.txt run/vio.txt