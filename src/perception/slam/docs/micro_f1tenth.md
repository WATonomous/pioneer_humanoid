# Tracker on the micro team's F1TENTH car (RealSense D435i)

Bag: `humanoid_slam_test` (PSE 5th floor hallway, driven by hand at ~1.2 m/s, 7.8 min, ~100 s idle at the start).
Colour 640x480 JPEG + raw depth 848x480 at ~30 Hz, **not aligned**: `slam_core/io/rgbd_bag.py` aligns depth to colour
(back-project with depth K, depth->colour from /tf_static, project with colour K, nearest point wins, 2x2 splat).
Ground truth: the car's LiDAR localization (`/hal/localization/odom`), jumps > 3 m/s removed.

## Result

Current tracker (#673: gyro prediction, local map, local bundle adjustment), one run on an L4. ATE is 2D RMS against the
LiDAR localization, from `eval_vs_map.py`:

| Window | Driven | Raw VO | **With loop closure** | Drift (with loops) |
|---|---|---|---|---|
| 0-60 s | 50 m | 1.28 m | 1.23 m | 2.5% |
| 0-120 s | 113 m | 1.79 m | 1.74 m | 1.5% |
| **0-180 s** | **177 m** | 1.90 m | **1.64 m** | **0.9%** |
| 0-240 s | 224 m | 14.23 m | 13.92 m | 6.2% (GT lost, see below) |

**1.64 m is the number to quote**, as "RMS error vs LiDAR over the first 3 minutes, after loop closure". The loops happen
later in the drive, so this is the corrected path, not the error while driving: that is the raw VO column.

Against the tracker before #673, same bag and GPU type:

| | Before | Now |
|---|---|---|
| Frames tracked | 10,779/10,881 | 10,855/10,881 |
| Raw VO, 3D gap on return to the start | 38.2 m | 2.7 m (1.1 m on the floor plane, the rest is height) |
| Largest raw VO gap at any long-range loop | 56.2 m | 4.7 m |
| ATE 0-180 s, raw VO | 1.89 m | 1.90 m (no change) |
| ATE 0-180 s, with loops | 2.57 m | 1.64 m |
| Speed with loop search | 4.7 fps | 7.4 fps |

After ~180 s the car drives off the area covered by the LiDAR map (`/map`) and the localizer gets stuck at the map's
edge, so the ATE jump after that measures the ground truth failing, not the tracker. `slam_tools/eval_vs_map.py`
draws both paths on the map: the VO keeps following the corridors and closes a loop in the unmapped area.

## What mattered (measured on the tracker before #673)

- **Depth cap.** 5 m: 43% tracked, 4.9 m ATE (60 s). 10 m: 81%, 2.6 m. **20 m: 97%, 1.2 m.** The hallway opens onto
  large spaces; far points are noisy but keep rotation constrained. Lost frames had half the depth fill of tracked ones.
- Motion blur: lost frames were ~40% less sharp, but the depth cap fixed most of the losses on its own.
- The IR stereo bags (`double_loop_test`, SGBM depth) drifted much more (13.5 m over 4 min); real depth is the fix.
- The D435i's IMU is uncalibrated ("IMU Calibration is not available" in the car's config), and the backend's IMU
  made the stereo run worse at every noise scale, so the backend does not use it. The tracker does use the gyro, to
  predict rotation.

## Reproduce

    B=<bag folder>
    PYTHONPATH=slam_core python slam_tools/prep_stereo_imu.py $B imu /hal/imu camera_color_optical_frame
    PYTHONPATH=slam_core python slam_tools/run_offline.py $B --rgbd --start-sec 100 --max-depth 20 --out vo.txt \
        --loops --run-dir <run dir> --imu imu/imu.txt --t-color-imu imu/T_cam_imu.txt
    PYTHONPATH=slam_core python slam_tools/extract_odom.py $B /hal/localization/odom gt.txt
    # (drop GT jumps > 3 m/s, see the doc's history) then:
    PYTHONPATH=slam_core python slam_tools/eval_vs_map.py $B gt_clean.txt vo.txt on_map.png

## Loop closure (`run_offline.py --loops`)

The tracker's keyframes go through `slam_core.loop_closure` (bag-of-words place recognition, PnP verification,
odometry gate, confirmation, consistency) via `slam_tools/loops_online.py`. The backend uses only the long-range loops
(more than 300 keyframes apart). The numbers in this section are from the tracker before #673: two full runs on different
GPUs, same code and settings.

| | Run 1 (H100) | Run 2 (L4) |
|---|---|---|
| Frames tracked | 10,792/10,881 | 10,779/10,881 |
| Keyframes | 3856 | 3836 |
| Long-range loops | 23 | 21 (backend kept all) |
| First loop back to the start | 3333 -> 148 | 3325 -> 155 |
| Raw VO gap at that loop | 38.2 m | 38.2 m |
| ATE 0-180 s, raw VO -> with loops | 2.20 -> 2.57 m | 1.89 -> 2.57 m |
| Speed with loop search | 3.8 fps | 4.7 fps |

Results are close but not identical between machines, so `loops.txt` keyframe ids may not match a tracker run on another
machine. `export_foxglove.py` reruns the tracker: check that its keyframe count matches the run the loops came from.

Effect in run 1, as the distance between the two keyframes of each loop (the loop's own PnP says how far apart they
really are):

| Revisit (keyframes) | Loop measurement | Raw VO | **VO + loops** |
|---|---|---|---|
| 3333 -> 148 (back at the start) | 1.41 m | 38.2 m | **1.40 m** |
| 3354 -> 172 | 0.44 m | 42.5 m | **0.43 m** |
| 3374 -> 193 | 0.20 m | 47.1 m | **0.17 m** |
| 3062 -> 1744 (mid-run) | 0.51 m | 5.4 m | **0.50 m** |

This shows the loops are applied, not that the whole path is accurate: the optimizer is fitting these measurements.

Known limits:
- With the tracker before #673, loops made ATE over 0-180 s worse in both runs: the ~38 m correction was spread over the
  whole trajectory and bent the early part. With the current tracker there is far less to correct and loops improve it
  (1.90 -> 1.64 m, one run). The ground truth fails after ~180 s, where the loops act, so ATE can't score the rest.
- What drift is left on return to the start is mostly height. Using gravity from the IMU is the next step.
- `LoopParams.min_hops = 20` was tuned on TUM, where keyframes are sparse. Here keyframes are ~3 frames apart, so it
  also accepts "loops" to ~2 s ago (3 of 26 in run 1). Raising min_hops / min_path is the clean fix.
- Loop search is fine offline but too slow for live use.

## Demo

    R=<run dir>     # from run_offline.py --loops --run-dir; slam_long.txt = backend output with the long-range loops
    PYTHONPATH=slam_core:prototype python slam_tools/export_foxglove.py $B micro.mcap --rgbd --start-sec 100 \
        --traj $R/slam_long.txt --loops $R/loops_long.txt --snap-gap 2 \
        --imu imu/imu.txt --t-color-imu imu/T_cam_imu.txt --keyframes $R/keyframes.txt
    PYTHONPATH=slam_core python slam_tools/make_map_video.py $B $R/slam_long.txt gt_clean.txt micro_demo.mp4 \
        --run-dir <folder with keyframes.txt and loops_long.txt as loops.txt> --start-sec 100

- `export_foxglove.py`: the 3D map builds at raw VO poses, then snaps to the loop-closed poses at the first big loop.
- `make_map_video.py`: camera next to the final (loop-closed) path on the LiDAR map, aligned on the first 180 s.
