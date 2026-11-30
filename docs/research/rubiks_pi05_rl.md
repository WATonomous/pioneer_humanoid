# Improving Rubik’s cube placement with π₀.₅

The revised camera-guided π₀.₅ controller placed the cube on **99/100 original-range and 95/100 wider-range layouts** on the fresh MuJoCo test split. Camera-guided ACT placed 99/100 and 66/100 on the same layouts. On the archived wider-range split, the revised controller improved from the bandit’s 69/100 to 95/100. [Fresh π₀.₅ results](../evaluations/rubiks_camera_pose/pi05-approach-fresh-test.json) · [Fresh ACT results](../evaluations/rubiks_camera_pose/act-fresh-test.json)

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
