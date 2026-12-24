# Tracker on the micro team's F1TENTH car (RealSense D435i)

Bag: `humanoid_slam_test` (PSE 5th floor hallway, driven by hand at ~1.2 m/s, 7.8 min, ~100 s idle at the start).
Colour 640x480 JPEG + raw depth 848x480 at ~30 Hz, **not aligned**: `slam_core/io/rgbd_bag.py` aligns depth to colour
(back-project with depth K, depth->colour from /tf_static, project with colour K, nearest point wins, 2x2 splat).
Ground truth: the car's LiDAR localization (`/hal/localization/odom`), jumps > 3 m/s removed.

## Result

| Window | Driven | ATE (2D) | Drift |
|---|---|---|---|
| 0-60 s | 50 m | 1.22 m | 2.5% |
| 0-120 s | 113 m | 1.69 m | 1.5% |
| **0-180 s** | **177 m** | **1.89 m** | **1.1%** |
| 0-240 s | 224 m | 13.66 m | 6.1% (GT lost, see below) |

99% of frames tracked over the whole run (10,779/10,881). Raw VO only: no backend, IMU or loop closure.

After ~180 s the car drives off the area covered by the LiDAR map (`/map`) and the localizer gets stuck at the map's
edge, so the ATE jump after that measures the ground truth failing, not the tracker. `slam_tools/eval_vs_map.py`
draws both paths on the map: the VO keeps following the corridors and closes a loop in the unmapped area.

## What mattered

- **Depth cap.** 5 m: 43% tracked, 4.9 m ATE (60 s). 10 m: 81%, 2.6 m. **20 m: 97%, 1.2 m.** The hallway opens onto
  large spaces; far points are noisy but keep rotation constrained. Lost frames had half the depth fill of tracked ones.
- Motion blur: lost frames were ~40% less sharp, but the depth cap fixed most of the losses on its own.
- The IR stereo bags (`double_loop_test`, SGBM depth) drifted much more (13.5 m over 4 min); real depth is the fix.
- The D435i's IMU is uncalibrated ("IMU Calibration is not available" in the car's config), and the backend's IMU
  made the stereo run worse at every noise scale. Not used here.

## Reproduce

    B=<bag folder>
    PYTHONPATH=slam_core python slam_tools/run_offline.py $B --rgbd --start-sec 100 --max-depth 20 --out vo.txt
    PYTHONPATH=slam_core python slam_tools/extract_odom.py $B /hal/localization/odom gt.txt
    # (drop GT jumps > 3 m/s, see the doc's history) then:
    PYTHONPATH=slam_core python slam_tools/eval_vs_map.py $B gt_clean.txt vo.txt on_map.png
