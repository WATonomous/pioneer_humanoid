# Rubik’s cube pick and place

The WATcloud job trains LeRobot ACT on all 31 episodes of the
[Rubik’s cube demonstration dataset](https://huggingface.co/datasets/learning-law/pioneer_v1_left_arm_rubiks_cube).
The dataset has 3,143 frames at 25 Hz from the recording-era 6-DoF left arm
and gripper, with ego and left wrist RGB images.

Camera-guided retargeting estimates the cube’s starting position and yaw
from the ego image. It shifts the policy’s nominal wrist trajectory to the
estimated cube pose, solves for joint targets, and reuses the policy’s
gripper commands.

## Held-out simulator results

Each row uses 100 starting poses with arm joint offsets of up to ±3°.
A successful rollout lifts the cube at least 5 cm, then places it within
5 mm of its original height without
robot contact for about 0.4 seconds. The rollout lasts up to eight seconds
at 25 Hz and allows any placement location.

| Cube variation | Direct π₀.₅ | Camera-guided ACT | Camera-retargeted π₀.₅ | π₀.₅ with learned corrections | π₀.₅ with a staged grasp |
| --- | ---: | ---: | ---: | ---: | ---: |
| ±2 cm per axis, ±10° yaw | 38/100 | 98/100 | 98/100 | 98/100 | 100/100 |
| ±6 cm per axis, ±30° yaw | 8/100 | 67/100 | 58/100 | 69/100 | 95/100 |

The camera estimator was fit on 800 synthetic images (seeds 51000–51799)
and selected on 100 validation images (53000–53099). Both splits mix the
original and wider pose ranges. The two test suites use separate seeds
(55000–55099 and 56000–56099). The test keeps the original camera mount,
lighting, sticker colors, and resting height. Median XY error is 0.75 mm
in the original range and 1.16 mm in the wider range. These results are
from simulation.

[Fit report](../../docs/evaluations/rubiks_camera_pose/fit.json) ·
[Direct π₀.₅ test summary](../../docs/evaluations/rubiks_camera_pose/pi05-frozen-test.json) ·
[ACT per-trial test report](../../docs/evaluations/rubiks_camera_pose/test.json) ·
[π₀.₅ bandit per-trial test report](../../docs/evaluations/rubiks_camera_pose/pi05-bandit-test.json) ·
[Staged grasp per-trial test report](../../docs/evaluations/rubiks_camera_pose/pi05-approach-test.json)

On a fresh holdout, the staged grasp placed 99/100 original-range and 95/100
wider-range layouts. Camera-guided ACT placed 99/100 and 66/100 on the same
layouts. The staged approach was selected using separate training layouts
and uses the recorded π₀.₅ trajectory for lift and placement.
[Research and reproduction instructions](../../docs/research/rubiks_pi05_rl.md)

## Fine-tune π₀.₅ on WATcloud

The π₀.₅ job uses the same 31 demonstrations, camera views, and absolute
joint and gripper targets. It starts from `lerobot/pi05_base` and fine-tunes
the action expert in BF16 with gradient checkpointing and batch size two.
Setup creates a LeRobot 0.7.0 environment with Python 3.12 and CUDA 12.6
PyTorch. It caches the base model and packages the PaliGemma tokenizer
published by [Google’s Big Vision project](https://github.com/google-research/big_vision/tree/main/big_vision/configs/proj/paligemma#tokenizer).

From the repository root, submit a smoke run, then run the 3,000-step
fine-tune once the smoke job succeeds:

```bash
SETUP_ENV=1 STEPS=10 SAVE_FREQ=10 LOG_FREQ=1 \
  sbatch --time=01:30:00 scripts/training/train_pioneer_rubiks_cube_pi05.slurm
sbatch scripts/training/train_pioneer_rubiks_cube_pi05.slurm
```

Checkpoints are saved every 1,000 steps under
`<TRAIN_STORAGE>/runs/pi05-<job ID>/checkpoints/`. Keep the entire
`pretrained_model` directory and the tokenizer it references under
`<TRAIN_STORAGE>/tokenizers/paligemma` to reload a checkpoint.

After fetching the recording-era simulator revision below, set
`rubiks_pi05_policy` to the trained `pretrained_model` directory and run:

```bash
CAMERA_RETARGET=1 sbatch --mem=40G --time=02:00:00 \
  scripts/training/eval_watcloud_rubiks.slurm "$rubiks_pi05_policy"
```

The evaluator collects 100 nominal actions from π₀.₅ at 25 Hz, stepping
the nominal simulator between policy predictions so the following chunk
can use the new observation. It retargets the resulting trajectory using
the same ego pose estimator and IK as ACT. The report scores camera-guided
retargeting on the two existing 100-pose test suites. Use
`CAMERA_SPLIT=development` for a quick check on ten starts per range drawn
from the camera estimator’s development split. Results
are written to `<TRAIN_STORAGE>/eval/rubiks-<job ID>/camera-1/test.json`.

### Evaluate π₀.₅ directly

Run the standalone π₀.₅ evaluator from the repository root after fetching
the recording-era simulator revision below. This runs the policy against
fresh simulated observations throughout each episode.

```bash
sbatch scripts/training/eval_watcloud_rubiks_pi05.slurm "$rubiks_pi05_policy" \
  --suite nominal --action-steps 10 50 --policy-seeds 0 1 2 --record-trials 1
```

The nominal suite isolates the grasp at the recorded scene's default pose.
Each action prefix uses the same policy noise seeds so replanning behavior
can be compared on paired runs. The example executes 10 or 50 actions at
25 Hz before requesting the next chunk. Use `--suite development` to tune on
20 varied starts and `--suite test` for the 200 held-out starts. Both varied
suites default to one policy noise seed per layout. Each trial runs for up
to eight simulated seconds and uses the same placement success criterion
as the camera-guided benchmark.

Find `summary.json` and `trials.jsonl` under
`<TRAIN_STORAGE>/eval/pi05-direct-<job ID>/rollouts/`. The metrics show
whether the gripper reached the cube, made two-finger contact, lifted it,
and released it stably. `--record-trials` adds synchronized camera videos
and a per-frame trace of predicted and applied actions, measured arm state,
and cube position. The traces help distinguish an approach miss, a late
gripper command, and commands clipped by the simulator.

On the default cube pose, the 12,000-step checkpoint placed the cube in
one of three trials with a 10-action replan interval. At a 50-action
interval, it placed the cube in zero of three trials. The successful
trial lifted the cube 10.46 cm and completed placement in 6.64 seconds.

The direct held-out run (WATcloud job `783019`) used 10-action replans,
one policy noise seed per layout, and `--hold-frames 11` to match
camera-guided ACT's effective hold duration.

### Fine-tune π₀.₅ with Flow-SDE PPO

Start from the 12,000-step imitation checkpoint from WATcloud job
`773023`. The pilot updates the action expert and trains a value head on
frozen vision-language features. At each replan, one randomly selected
denoising step uses Flow-SDE exploration. PPO replays the Gaussian
transition likelihood, and the direct evaluator uses ordinary π₀.₅
sampling. [πRL paper](https://arxiv.org/html/2510.25889)

The simulator rewards progress toward the cube, first two-finger contact,
the first 5 cm lift following contact, and stable placement. The training
layouts use their own seeds and mix nominal starts with both pose ranges.
The default pilot collects 96 training episodes and executes 10 actions
between replans.

WATcloud jobs `781874` and `781875` completed the paired comparison with
one policy noise seed per layout.

| Development metric | Frozen π₀.₅ | Flow-SDE PPO |
| --- | ---: | ---: |
| Stable placements, original range | 4/10 | 3/10 |
| Stable placements, wider range | 0/10 | 1/10 |
| Two-finger contacts, both ranges | 9/20 | 9/20 |
| 5 cm lifts, both ranges | 5/20 | 7/20 |

Two layouts gained a stable placement and two lost one. PPO took 37
optimizer steps across 12 iterations, reaching its KL stop in each
iteration. This pilot produced no net placement gain on development.

Run the frozen baseline on the 20 development starts, then submit the pilot.
Both evaluations use the same starts, policy noise seeds, and placement
criterion. This assumes the recording-era simulator commit below is
available in the repository.

```bash
rubiks_storage="${TRAIN_STORAGE:-/mnt/wato-drive2/$USER/pioneer-training}"
rubiks_pi05_policy="$rubiks_storage/runs/pi05-773023/checkpoints/012000/pretrained_model"
rubiks_baseline_job=$(sbatch --parsable scripts/training/eval_watcloud_rubiks_pi05.slurm \
  "$rubiks_pi05_policy" --suite development --action-steps 10)
PI05_FLOW_PPO=1 sbatch --job-name=pioneer-rubiks-flow-ppo --time=04:00:00 \
  --dependency="afterok:${rubiks_baseline_job%%;*}" \
  scripts/training/eval_watcloud_rubiks_pi05.slurm "$rubiks_pi05_policy"
```

The baseline report is under `eval/pi05-direct-<job ID>/rollouts/`.
The RL run writes training metrics, an evaluator-ready checkpoint, and a
development report under `runs/pi05-flow-ppo-<job ID>/`. Compare
`rollouts/summary.json` and pair trials by layout and policy seed in
`rollouts/trials.jsonl`. Run `--suite test` after selecting a policy on
development.

### Learn camera-conditioned corrections to a recorded π₀.₅ trajectory

The contextual bandit selects one bounded pose or gripper correction
at the start of each trial. It learns from simulator placement outcomes
for 13 candidate corrections on 96 training layouts (51120–51215).
The final quarter of those training layouts selected the kernel
bandwidth. The controller estimates the cube pose from the initial ego
image and executes the corrected trajectory with inverse kinematics.
It replays 166 actions recorded from a successful nominal rollout of
the 12,000-step π₀.₅ checkpoint using 10-action replans and policy seed
0 (WATcloud job 773613). This controller uses the cached trace at runtime.

The [fitted checkpoint](../../models/rubiks_camera_pose/pi05-residual-bandit.npz)
contains the nominal trajectory and learned correction policy. With the
recording-era simulator on `PYTHONPATH` and the π₀.₅ evaluation environment
active, reproduce the paired held-out results with the following command.

```bash
python scripts/training/train_rubiks_pi05_bandit.py \
  --checkpoint models/rubiks_camera_pose/pi05-residual-bandit.npz \
  --suite test --output outputs/eval/rubiks-pi05-bandit
```

To refit, pass the nominal evaluator's
`replan-10-nominal-layout-0-policy-0.json` as `--trace` and its
`summary.json` as `--source-summary` in place of `--checkpoint`.
The evaluator writes trial-level results for the learned controller and
the same retargeted trajectory with zero correction.

### Train an off-policy residual on frozen π₀.₅

The TD3 pilot keeps the 12,000-step π₀.₅ checkpoint frozen and learns
bounded corrections to each 10-action prefix in MuJoCo. The residual
actor observes the decoded joint and gripper targets, arm proprioception,
elapsed time, and cube pose estimated from the initial ego image.
Simulator contact, lift, and placement provide the training rewards.
The optional ACT teacher supplies trajectories from separate training
layouts. The simulator scores them after applying the residual limits,
and successful grasps and placements initialize the residual by behavior
cloning and seed replay. The pilot reports that initialization alongside
the RL runs. [Object-centric residual RL](https://arxiv.org/html/2606.18953#A1.SS8) · [PARTS](https://arxiv.org/html/2609.21788v1)

```bash
rubiks_storage="${TRAIN_STORAGE:-/mnt/wato-drive2/$USER/pioneer-training}"
rubiks_pi05_policy="$rubiks_storage/runs/pi05-773023/checkpoints/012000/pretrained_model"
rubiks_act_teacher="$rubiks_storage/runs/act-760323/checkpoints/010000/pretrained_model"
rubiks_training_job=$(PI05_RESIDUAL_TD3=1 sbatch --parsable --job-name=pioneer-rubiks-td3 \
  scripts/training/eval_watcloud_rubiks_pi05.slurm "$rubiks_pi05_policy" \
  --teacher "$rubiks_act_teacher" --joint-limit 0.85)
```

The job writes `training.jsonl`, `trials.jsonl`, `summary.json`, and `best.pt`
under `<TRAIN_STORAGE>/runs/pi05-residual-td3-<job ID>/experiment/`. It
also saves the behavior-cloning warm start as `teacher_bc.pt` when the
teacher supplies successful trajectories. Checkpoint selection uses
wide-range development placements first and total placements as the
tiebreaker. On these development layouts, camera-guided ACT placed
10/10 in the original range and 6/10 in the wider range.

WATcloud job `783010` produced these paired development outcomes.

| Live π₀.₅ controller | Original range | Wider range |
| --- | ---: | ---: |
| Frozen | 5/10 | 0/10 |
| Behavior-cloning warm start | 5/10 | 1/10 |
| TD3 after 48 episodes | 5/10 | 1/10 |
| TD3 after 96 episodes | 1/10 | 0/10 |

The 48-episode TD3 checkpoint tied its behavior-cloning warm start on
stable placements. [TD3 development summary](../../docs/evaluations/rubiks_camera_pose/pi05-td3-development.json)

The held-out target is at least 68 stable placements on the 100 wide-range
layouts. Report the original range separately. This evaluator requires
11 consecutive stable frames, which reproduces the archived
camera-guided ACT evaluator's effective hold count at 25 Hz.

```bash
rubiks_residual_checkpoint="$rubiks_storage/runs/pi05-residual-td3-${rubiks_training_job%%;*}/experiment/best.pt"
PI05_RESIDUAL_TD3=1 sbatch --job-name=pioneer-rubiks-td3-test \
  scripts/training/eval_watcloud_rubiks_pi05.slurm "$rubiks_pi05_policy" \
  --adapted "$rubiks_residual_checkpoint" --suite test
```

## Train the ACT baseline on WATcloud

From the repository root, submit a 10-step smoke run to set up the
standalone environment, then run the baseline:

```bash
SETUP_ENV=1 STEPS=10 SAVE_FREQ=10 sbatch scripts/training/train_pioneer_rubiks_cube_act.slurm
SAVE_FREQ=2000 sbatch scripts/training/train_pioneer_rubiks_cube_act.slurm
```

The smoke run was verified on an RTX 3090 in job `760320`. The baseline
uses one RTX 3090, eight CPUs, 32 GB RAM, 10,000 steps, batch size eight,
and seed 1000. The setup pins LeRobot 0.4.3, PyTorch 2.7.1 with CUDA 12.6,
torchvision 0.22.1, and TorchCodec 0.5. Video uses PyAV. Training disables
Hub and W&B uploads.

`TRAIN_STORAGE` defaults to `/mnt/wato-drive2/$USER/pioneer-training`. Set
it consistently for setup, training, and evaluation. The setup records
resolved versions in `requirements-resolved.txt`. Training writes the
run to `<TRAIN_STORAGE>/runs/act-<job ID>`.

## Checkpoint and simulator

The results use the 10,000-step checkpoint from job `760323`, originally
saved at `<TRAIN_STORAGE>/runs/act-760323/checkpoints/010000/pretrained_model`.
Use the whole LeRobot `pretrained_model` directory, including the config,
weights, and pre/postprocessor files. Keep the checkpoint under ignored
`outputs/` when working locally. The test report records the SHA-256 of
`model.safetensors`. The frozen camera estimator is checked in at
[models/rubiks_camera_pose/ego-pose.npz](../../models/rubiks_camera_pose/ego-pose.npz).

From the repository root, fetch the pinned recording-era MuJoCo revision
from the upstream GitHub remote. It provides the scene, arm, and camera
assets used to record the demonstrations.

```bash
rubiks_sim_revision=66b5961d07b0c0706441f3f6ce5952d3fc1862f5
git fetch --no-tags origin "$rubiks_sim_revision"
```

## Evaluate camera-guided retargeting

Activate a Python environment with LeRobot 0.4.3, MuJoCo 3.17.0, and
Transformers 4.57.1. For headless Linux with EGL, set `MUJOCO_GL=egl`.
From the repository root, set `rubiks_policy` to the checkpoint directory
and use the pinned revision fetched above.

```bash
rubiks_source="$(mktemp -d)"
git archive "$rubiks_sim_revision" src/robot_learning src/pioneer_humanoid \
  src/simulation/mujoco_scenes assets/pioneer_bimanual_arm/meshes \
  assets/pioneer_bimanual_arm/urdf assets/props/lightbox_mujoco | tar -x -C "$rubiks_source"
export PYTHONPATH="$rubiks_source/src/robot_learning:$rubiks_source/src/pioneer_humanoid:$rubiks_source/src/simulation/mujoco_scenes"

rubiks_camera_run=outputs/eval/rubiks-camera-pose
mkdir -p "$rubiks_camera_run"
cp models/rubiks_camera_pose/ego-pose.npz "$rubiks_camera_run/"
python scripts/training/train_rubiks_camera_pose.py evaluate \
  --output "$rubiks_camera_run" --policy "$rubiks_policy"
```

To refit the estimator, run the same script with
`fit --output "$rubiks_camera_run"` in place of the copy step. Then run
`evaluate` to write camera-guided reference and per-trial results, along
with pose estimation errors, to `test.json` in that directory.

## Earlier experiments

Job `760337` evaluated the 10,000-step ACT checkpoint on 40 varied starts
before camera-guided retargeting and scored 15/40 (95% Wilson interval
24.2% to 53.0%). Replanning after 25 or 50 actions scored 14/40 and 15/40
on those starts. Temporal ensembling at 0.01 scored 4/40.

Exact-pose retargeting was developed against the simulator before adding the
camera estimator. On a separate 100-pose holdout (29000–29099), it scored
100/100 versus 39/100 for ACT. To reproduce it in the same environment:

```bash
python scripts/training/eval_rubiks_retarget.py --policy "$rubiks_policy" \
  --seed 29000 --episodes 100 --compare-act \
  --output outputs/eval/rubiks-retarget-act-760323/holdout.json
```

A PPO residual pilot froze ACT and learned corrections using simulator pose
and velocity. Job `761116` selected its 24,576-step checkpoint on 12
development poses. It tied ACT at 17/40 on the original benchmark and
scored 20/40 versus 19/40 for ACT on fresh starts. Submit
`scripts/training/train_watcloud_rubiks_residual.slurm "$rubiks_policy"` with
`sbatch` to repeat the pilot. Its checkpoint and report are generated under
`<TRAIN_STORAGE>/runs/rubiks-residual-<job ID>`.
