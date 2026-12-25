# Randomized-spawn 15 cm Rubik’s cube lift and return

The camera-guided π₀.₅ controller grasps the cube at a randomized tabletop pose, lifts it to at least 15 cm above its resting height, holds it still, then returns it to the nominal spawn center at X = 0.45 m and Y = 0.29 m. The evaluator uses MuJoCo contact feedback during the carry and descent. It counts a success when the cube is released within 5 mm of the nominal center and remains there for 11 consecutive frames.

| Cube pose range | Verified 15 cm hold | Lift, hold, and return | Median XY error on success |
| --- | ---: | ---: | ---: |
| ±2 cm per axis, ±10° yaw | 199/200 | 199/200 (99.5%) | 1.3 mm |
| ±6 cm per axis, ±30° yaw | 179/200 | 172/200 (86%) | 1.5 mm |

The return controller also succeeded on 85/100 additional wider-range layouts (seeds 73000–73099). The fitted checkpoint includes the return target and tolerance.

[Watch 12 synchronized wider-range trials](../../docs/research/media/randomized-15cm-return-12-demos.mp4).

## Evaluate the fitted controller

Use the recording-era simulator revision and LeRobot 0.7.0 environment described below. Set `TRAIN_STORAGE` to the WATcloud training directory when submitting the evaluation.

```bash
rubiks_pi05_policy=models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz
sbatch scripts/training/eval_watcloud_rubiks_pi05.slurm \
  "$rubiks_pi05_policy" --suite fresh-test
```

For a local evaluation in the same environment:

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test \
  --checkpoint models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz \
  --output outputs/eval/rubiks-pi05-return-to-spawn-fresh
```

The report records each layout seed, randomized cube pose, estimated camera pose, hold outcome, and final placement error. The original and wider test suites each use 100 held-out randomized starts.

## Simulator setup

The scene and robot assets come from recording-era simulator revision `66b5961d07b0c0706441f3f6ce5952d3fc1862f5`. Fetch it from the upstream remote before submitting the Slurm evaluation.

```bash
rubiks_sim_revision=66b5961d07b0c0706441f3f6ce5952d3fc1862f5
git fetch --no-tags origin "$rubiks_sim_revision"
```

The Slurm evaluator packages that revision into the job directory and uses the pinned LeRobot 0.7.0 environment at `$TRAIN_STORAGE/venv-lerobot070`. For local evaluation, put the revision’s `src/robot_learning`, `src/pioneer_humanoid`, and `src/simulation/mujoco_scenes` directories on `PYTHONPATH`, along with their robot and scene assets.

## Refit the return controller

The trainer uses the checked-in ACT-derived camera pose estimator and the fitted elevated grasp checkpoint as its source. Run the optimization on the training layouts, then evaluate the selected checkpoint on both held-out randomized suites.

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite train --optimize-motion --return-to-spawn --lift-height-cm 15 \
  --source models/rubiks_camera_pose/pi05-elevated-hold.npz \
  --output outputs/eval/rubiks-pi05-return-to-spawn-train
```

The training report contains the selected motion parameters and checkpoint. Use that checkpoint with `--suite test` and `--suite fresh-test` to reproduce the archived comparison and fresh holdout.
