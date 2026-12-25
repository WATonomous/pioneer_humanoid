# Randomized-spawn 15 cm Rubik’s cube lift and return

The camera-guided π₀.₅ controller grasps the cube at a randomized tabletop pose, lifts it to at least 15 cm above its resting height, holds it still, then returns it to the nominal spawn center at X = 0.45 m and Y = 0.29 m. MuJoCo contact feedback guides the carry and descent. A trial succeeds when the cube is released within 5 mm of the nominal center and remains there for 11 consecutive frames.

| Cube pose range | Verified 15 cm hold | Lift, hold, and return | Median XY error on success |
| --- | ---: | ---: | ---: |
| ±2 cm per axis, ±10° yaw | 199/200 | 199/200 (99.5%) | 1.3 mm |
| ±6 cm per axis, ±30° yaw | 179/200 | 172/200 (86%) | 1.5 mm |

The same controller succeeded on 85/100 additional wider-range layouts (seeds 73000–73099). When the stillness check completes late, the controller shortens the carry and descent to leave time for release and placement checks.

[Watch 12 synchronized wider-range trials](media/randomized-15cm-return-12-demos.mp4).

The fitted checkpoint is [pi05-return-to-spawn-15cm.npz](../../models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz). It includes the nominal return target and placement tolerance.

## Evaluate the checkpoint

Use the recording-era simulator revision `66b5961d07b0c0706441f3f6ce5952d3fc1862f5` and the pinned LeRobot 0.7.0 environment. Fetch the simulator revision before submitting the Slurm job.

```bash
rubiks_sim_revision=66b5961d07b0c0706441f3f6ce5952d3fc1862f5
git fetch --no-tags origin "$rubiks_sim_revision"
rubiks_pi05_policy=models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz
sbatch scripts/training/eval_watcloud_rubiks_pi05.slurm \
  "$rubiks_pi05_policy" --suite fresh-test
```

For a local run in the same environment, put the pinned revision’s `src/robot_learning`, `src/pioneer_humanoid`, and `src/simulation/mujoco_scenes` directories and their assets on `PYTHONPATH`.

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test \
  --checkpoint models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz \
  --output outputs/eval/rubiks-pi05-return-to-spawn-fresh
```

The original and wider suites each use 100 held-out randomized starts. Trial reports include the layout seed, randomized cube pose, estimated camera pose, hold result, and final placement error.

## Refit the controller

The trainer uses the checked-in camera pose estimator and the elevated-hold checkpoint as its starting controller. Fit motion parameters on the training layouts, then evaluate the resulting checkpoint on both held-out suites.

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite train --optimize-motion --return-to-spawn --lift-height-cm 15 \
  --source models/rubiks_camera_pose/pi05-elevated-hold.npz \
  --output outputs/eval/rubiks-pi05-return-to-spawn-train
```

The training report contains the selected controller parameters and checkpoint. Pass that checkpoint with `--suite test` and `--suite fresh-test` to reproduce the archived comparison and fresh holdout.
