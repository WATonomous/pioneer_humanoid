# VO frontend benchmark

Raw visual odometry only: no backend, no loop closure, no IMU.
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