# Improving Rubik’s cube placement with π₀.₅

The revised camera-guided π₀.₅ controller placed the cube on **99/100 original-range and 95/100 wider-range layouts** on the fresh MuJoCo test split. Camera-guided ACT placed 99/100 and 66/100 on the same layouts. On the archived wider-range split, the revised controller improved from the bandit’s 69/100 to 95/100. [Fresh π₀.₅ results](../evaluations/rubiks_camera_pose/pi05-approach-fresh-test.json) · [Fresh ACT results](../evaluations/rubiks_camera_pose/act-fresh-test.json)

## Lifting, holding still, and setting the cube down

The controller lifts the cube, waits for the elevated stillness criterion, then lowers it near the pickup spot. It uses MuJoCo contact feedback to keep gripping until the table supports the cube. The evaluator checks that the gripper begins opening while the cube is supported and then verifies stable placement for 11 consecutive frames. It measures distance traveled by the wrist and total arm joint travel through verified placement.

The fit sweeps approach and retreat clearances, lift height, and descent time. It prioritizes completing the full sequence on both training ranges, then favors shorter wrist and joint travel.

The selected checkpoint succeeded on 100/100 original-range and 76/100 wider-range archived layouts, and on 98/100 and 77/100 fresh layouts. Across the 162 fresh layouts where both the selected and longer-clearance controllers succeeded, mean wrist travel fell from 38.13 cm to 30.81 cm and total joint travel fell from 6.97 to 5.97 rad. [Fitted lift, hold, and place checkpoint](../../models/rubiks_camera_pose/pi05-hold-and-place.npz)

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite train --optimize-motion --output outputs/eval/rubiks-pi05-hold-and-place-train
rubiks_place=outputs/eval/rubiks-pi05-hold-and-place-train/checkpoint.npz
python scripts/training/train_rubiks_pi05_approach.py \
  --suite test --checkpoint "$rubiks_place" --output outputs/eval/rubiks-pi05-hold-and-place-test
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test --checkpoint "$rubiks_place" --output outputs/eval/rubiks-pi05-hold-and-place-fresh-test
```

### Taller lifts

Use `--lift-height-cm 10` or `--lift-height-cm 15` with `--optimize-motion` to refit for a higher stationary hold. The trainer scales the lift and descent timings with height and sweeps partial camera-derived yaw correction above 10 cm. The selected 15 cm controller used one-quarter of the estimated yaw correction.

| Target height | Archived original | Archived wider | Fresh original | Fresh wider |
| --- | ---: | ---: | ---: | ---: |
| 5 cm | 100/100 | 76/100 | 98/100 | 77/100 |
| 10 cm | 99/100 | 67/100 | 99/100 | 77/100 |
| 15 cm | 99/100 | 80/100 | 98/100 | 80/100 |

Across both wider-range holdouts, the 10 cm checkpoint was 4.5 percentage points below the 5 cm checkpoint, within the five-point tolerance used to proceed to 15 cm. On successful fresh trials at 15 cm, the median verified hold height was 16.02 cm in the original range and 15.95 cm in the wider range. [10 cm checkpoint](../../models/rubiks_camera_pose/pi05-hold-and-place-10cm.npz) · [15 cm checkpoint](../../models/rubiks_camera_pose/pi05-hold-and-place-15cm.npz)

### Return to the nominal spawn after a 15 cm lift

The cube starts at a randomized tabletop position. The camera guides the pickup, and the arm lifts the cube vertically and holds it still at or above 15 cm. It then carries the cube back to the scene’s original spawn center, X = 0.45 m and Y = 0.29 m. During the transfer and descent it uses MuJoCo cube position and contact feedback. A successful trial opens the gripper while the table supports the cube and verifies that the released cube stays within 5 mm of the nominal center in the table plane for 11 consecutive samples.

| Cube X and Y offsets (per axis) | Cube yaw offset | Verified 15 cm hold | Lift, hold, and return | Median XY error on success |
| ---: | ---: | ---: | ---: | ---: |
| ±2 cm | ±10° | 199/200 | 199/200 (99.5%) | 1.3 mm |
| ±6 cm | ±30° | 179/200 | 172/200 (86%) | 1.5 mm |

These results combine the two standard evaluation suites. The completed controller also succeeded on 85/100 additional wider-range layouts (seeds 73000–73099). When the stillness check completes late in the rollout, the controller shortens the transfer and descent to preserve time for the release and placement checks.

[Watch 12 synchronized wider-range trials](media/randomized-15cm-return-12-demos.mp4).

The return target and tolerance are enabled in the fitted checkpoint. The `--return-to-spawn` flag also enables this task when evaluating an existing lift, hold, and placement checkpoint.

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test --checkpoint models/rubiks_camera_pose/pi05-return-to-spawn-15cm.npz \
  --output outputs/eval/rubiks-pi05-return-to-spawn-fresh
```

## Holding the cube still above the table

The elevated-hold evaluator requires both fingers to stay in contact with the cube at least 5 cm above its resting height for five consecutive samples at 25 Hz. During those samples, cube translation must stay at or below 5 mm/s, and cube rotation and each arm and gripper joint must stay at or below 2°/s. The evaluation records time from first two-finger contact and from first reaching the target height to verified stillness.

The fit starts from the camera-guided grasp checkpoint and varies the closing pause, lift duration, and clearance. It compares a straight lift with a shortened version of the recorded π₀.₅ lift that stops at its peak. It ranks controllers by success rate on the weaker training range, total training successes, then time from grasp to stillness. Both test suites use the saved height and speed thresholds and evaluate the original controller on the same layouts for comparison.

The selected controller uses a four-frame closing pause and raises the wrist 7 cm over eight frames before holding its final pose. It verified stillness on 40/40 original-range and 85/100 wider-range training layouts, with a median of 0.88 seconds from first grasp in each range. [Fitted elevated-hold checkpoint](../../models/rubiks_camera_pose/pi05-elevated-hold.npz)

| MuJoCo holdout | Original range | Wider range |
| --- | ---: | ---: |
| Archived comparison | 100/100 | 85/100 |
| Fresh holdout | 99/100 | 88/100 |

On successful trials, median time to verified stillness was 0.88 seconds from first grasp and 0.40 seconds from first reaching the target height in all four groups.

In the recording-era simulator and LeRobot environment described below, run these commands to refit and evaluate the controller. To train for a different minimum height, pass `--lift-height-cm` to the training command.

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite train --optimize-hold --output outputs/eval/rubiks-pi05-elevated-train
rubiks_elevated=outputs/eval/rubiks-pi05-elevated-train/checkpoint.npz
python scripts/training/train_rubiks_pi05_approach.py \
  --suite test --checkpoint "$rubiks_elevated" --output outputs/eval/rubiks-pi05-elevated-test
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test --checkpoint "$rubiks_elevated" --output outputs/eval/rubiks-pi05-elevated-fresh-test
```

## Training a steadier grasp approach

On 60 wider-range development layouts, replay with full yaw correction placed 35/60 using the camera pose estimate and 35/60 using the simulator pose. Keeping the reference yaw placed 50/60. A staged approach that also raised the grasp target by 6 mm placed 58/60. These development layouts used seeds 53500–53559.

The revised controller measures the wrist-to-cube transform at the first closing command in the successful nominal π₀.₅ replay. On each layout, it uses the initial ego-camera image and arm joint positions to move above the grasp target, descend with the fingers open, and close after a brief pause. It follows the reference wrist trajectory during the lift and placement, then retreats with the fingers open. Inverse kinematics translates the motion to the estimated cube position. The archived π₀.₅ checkpoint supplied the reference trajectory and stayed frozen. [Training and evaluation script](../../scripts/training/train_rubiks_pi05_approach.py)

The training split compared three approach settings on 40 original-range layouts (53700–53739) and 100 wider-range layouts (53800–53899). All three placed 40/40 original-range layouts. Keeping the reference yaw placed 93/100 wider-range layouts at the original grasp height and 94/100 with a 6 mm raise. Applying half of the estimated yaw correction with the same raise placed 87/100. The 6 mm raise with reference yaw was frozen before evaluation on the archived comparison split and a fresh holdout containing 100 original-range layouts (71000–71099) and 100 wider-range layouts (72000–72099). Both evaluations used the existing reset distributions, eight-second limit, and stable-placement criterion. [Training trial results](../evaluations/rubiks_camera_pose/pi05-approach-train.json)

| Test split | Revised π₀.₅ original | Revised π₀.₅ wider | Camera-guided ACT original | Camera-guided ACT wider |
| --- | ---: | ---: | ---: | ---: |
| Fresh holdout | 99/100 | 95/100 | 99/100 | 66/100 |
| Archived comparison | 100/100 | 95/100 | 98/100 | 67/100 |

On the fresh wider-range split, the revised controller placed 31 cubes that ACT missed and missed two that ACT placed. Its 95% Wilson interval for wider-range placement success was 88.8%–97.8% on each test split. The results measure camera-guided replay of a recorded π₀.₅ trajectory in MuJoCo. [Archived comparison trial results](../evaluations/rubiks_camera_pose/pi05-approach-test.json) · [Archived ACT trial results](../evaluations/rubiks_camera_pose/test.json)

### Why the controller was fast to tune

The previous bandit lifted the cube in 72 of 100 wider-range trials and placed it in 69. That made the approach and grasp the first phases to investigate. The development comparison with exact simulator pose produced the same placement count as the camera estimate under full yaw correction. Stabilizing the descent and closing sequence let us keep the successful π₀.₅ lift and placement motion.

The fit compared three settings across 140 layouts, for 420 candidate rollouts. Each layout used one ego-camera frame, the existing pose estimator, inverse kinematics, and MuJoCo physics. The π₀.₅ forward passes used to generate the reference trajectory had already run on WATcloud. Replaying those saved actions avoided running the model at every replan and removed the need for gradient updates. The fit and both holdouts ran locally, with graphics used for MuJoCo camera rendering. This compute profile applies to the cached-trajectory controller in the fixed simulation setup. [Bandit failure counts](../evaluations/rubiks_camera_pose/pi05-bandit-test.json) · [Approach training report](../evaluations/rubiks_camera_pose/pi05-approach-train.json)

### Reproduce the revised controller

Use the recording-era simulator and LeRobot environment described below. Fit on the designated training split, then pass the fitted checkpoint to both test commands. The archived checkpoint can be used directly for evaluation. [Fitted approach checkpoint](../../models/rubiks_camera_pose/pi05-grasp-approach.npz)

```bash
python scripts/training/train_rubiks_pi05_approach.py \
  --suite train --output outputs/eval/rubiks-pi05-approach-train
rubiks_approach=outputs/eval/rubiks-pi05-approach-train/checkpoint.npz
python scripts/training/train_rubiks_pi05_approach.py \
  --suite test --checkpoint "$rubiks_approach" --output outputs/eval/rubiks-pi05-approach-test
python scripts/training/train_rubiks_pi05_approach.py \
  --suite fresh-test --checkpoint "$rubiks_approach" --output outputs/eval/rubiks-pi05-approach-fresh-test
```

For the ACT comparison, use the camera-guided ACT checkpoint from job 760323 and the same fresh split.

```bash
python scripts/training/train_rubiks_camera_pose.py evaluate \
  --split fresh-test --policy "$rubiks_policy" \
  --pose-model models/rubiks_camera_pose/ego-pose.npz --output outputs/eval/rubiks-act-fresh-test
```

## Benchmark and baseline

The original range varied the cube’s starting position by ±2 cm per axis and its yaw by ±10°. The wider range used ±6 cm and ±30°. Both included arm joint offsets of up to ±3°. A successful trial lifted the cube at least 5 cm, then released it within 5 mm of its original height and maintained placement without robot contact for 11 consecutive frames. Each trial ran for up to eight seconds at 25 Hz. The archived held-out seeds were 55000–55099 for the original range and 56000–56099 for the wider range.

The earlier Flow-SDE PPO pilot tied its frozen π₀.₅ baseline at 4/20 on development layouts. The later direct holdout ran the 12,000-step checkpoint with live inference every 10 actions, policy noise seed 0, and the archived camera-guided ACT hold count. It placed 38/100 in the original range and 8/100 in the wider range. [Experiment history](../../src/robot_learning/rubiks_cube.md) · [Direct π₀.₅ holdout summary](../evaluations/rubiks_camera_pose/pi05-frozen-test.json)

## How the bandit was trained

1. **Record a successful reference.** The nominal π₀.₅ run on WATcloud (job 773613) reached stable placement with policy seed 0 and 10-action replans. Its trace supplied 166 applied joint and gripper targets.
2. **Retarget with the ego camera.** The existing pose estimator converts the first ego image into cube position and yaw. The controller transforms the reference wrist trajectory to that pose and solves inverse kinematics for the joint targets.
3. **Learn which correction to apply.** On each of 96 training layouts (seeds 51120–51215), the simulator tried all 13 candidate actions and recorded whether each produced stable placement. The actions included zero correction, small position and yaw offsets, changes to gripper timing or closure, and keeping the gripper open after release. The bandit uses placement outcomes from training poses near the estimated start pose to score those actions. The last 24 training layouts selected a kernel bandwidth of 0.25. At evaluation, the bandit chooses one correction per layout before trajectory execution. [Trainer](../../scripts/training/train_rubiks_pi05_bandit.py)

## Held-out results for the earlier controllers

| Controller | Original range | Wider range |
| --- | ---: | ---: |
| Direct π₀.₅ with live inference | 38/100 | 8/100 |
| Camera-guided ACT | 98/100 | 67/100 |
| Camera-retargeted π₀.₅ with zero correction | 98/100 | 58/100 |
| Camera-retargeted π₀.₅ with the learned bandit | **98/100** | **69/100** |

Against zero correction, the bandit recovered 16 wider-range placements and lost five, for a net gain of 11. Reloading the fitted checkpoint reproduced all 200 bandit outcomes. The bandit and archived ACT used the same layout seeds and reset offsets. [Paired trial results](../evaluations/rubiks_camera_pose/pi05-bandit-test.json)

The separate live π₀.₅ TD3 pilot (WATcloud job 783010) learned bounded corrections to each new action chunk. It used camera-guided ACT rollouts for a behavior-cloning warm start. The warm start and the best TD3 checkpoint each placed 6/20 on the same development layouts. The 69/100 result applies to the cached-trajectory controller in the recording-era MuJoCo scene. [Live TD3 development summary](../evaluations/rubiks_camera_pose/pi05-td3-development.json)

## Reproduce the bandit evaluation

From the repository root, activate the π₀.₅ evaluation environment with LeRobot 0.7.0 and MuJoCo 3.17.0. Use the recording-era simulator revision `66b5961d07b0c0706441f3f6ce5952d3fc1862f5` on `PYTHONPATH`. The fitted checkpoint contains the reference trajectory and learned correction policy. The evaluator loads the existing ego-camera pose estimator. [Simulator setup](../../src/robot_learning/rubiks_cube.md#checkpoint-and-simulator) · [Fitted checkpoint](../../models/rubiks_camera_pose/pi05-residual-bandit.npz)

```bash
python scripts/training/train_rubiks_pi05_bandit.py \
  --checkpoint models/rubiks_camera_pose/pi05-residual-bandit.npz \
  --suite test --output outputs/eval/rubiks-pi05-bandit
```

The output includes a summary with per-layout results for both the learned bandit and zero correction. To refit the bandit, use the direct evaluator’s `--suite nominal --action-steps 10 --policy-seeds 0 --record-trials 1` options. Pass its `replan-10-nominal-layout-0-policy-0.json` and `summary.json` to the trainer as `--trace` and `--source-summary` with a new output directory. [Direct evaluator](../../scripts/training/eval_rubiks_pi05.py)
