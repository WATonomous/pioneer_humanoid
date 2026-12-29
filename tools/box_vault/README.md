# Box vault

The whole-body Pioneer walks up to a box about waist height, climbs over it and walks off.
Task code: `src/simulation/humanoid_rl_tasks/humanoid_rl_tasks/box_vault/`.

## Status

Simulation only. It has not been run on the real robot.

The latest policy (`BoxStudentRest`) needs no motion clip and starts from standing: **84%** of attempts from the
standing start get over the box, as logged during training (with randomized physics, pushes and sensor noise). It lets
its arms down after landing. In a rough MuJoCo copy of the setup it does not get over the 0.89 m box, so it may depend
on details of Isaac Sim.

| Policy | Starts from | Gets over | In the repo |
|---|---|---|---|
| `BoxRandom` (uses the clip) | a pose in the clip | 92% | no |
| `BoxStudentRL` | a pose in the clip | see below | `model_2999.pt` |
| `BoxStudentStand` | standing | 69% | `model_3999.pt`, used by the demo |
| `BoxStudentRest` | standing, arms down after | 84% | no (cluster only) |
| `BoxStudentSafe` (step 11000) | standing, motors at 80% torque | about 82% | `model_11000_torque80.pt`, not used by default |

The models are in `models/pioneer_box_vault/`.

### The clip-based policy

The policy that uses the clip (`Isaac-BoxRandom-PioneerHumanoid-v0`, 3500 iterations on top of an earlier 1500): **92%** of whole attempts
from a random start get over the box, as logged during training.

| Box depth (front to back) | 0.75 m | 0.9 m | 1.05 m | 1.25 m | 1.4 m |
|---|---|---|---|---|---|
| Gets over | 87% | 91% | 95% | 94% | 92% |

Box heights: 0.35 to 0.89 m. Start offset: x -0.5 to 0.4 m, y ±0.35 m, yaw ±0.35 rad.

Robustness to pushes and extra sensor noise has not been measured separately, and pushes are off in training. The
policy also observes things a real robot would have to estimate, such as where the box is.

## Policy without the motion clip

The `BoxRandom` policy also observes things that come from the clip (the next contacts, the goal and the clip's phase), so
it cannot run on a robot. Two more steps remove them:

1. `BoxStudent`: a student that sees only its own balance and joints, its last actions and the box, over 0.4 s, learns
   to output the `BoxRandom` policy's actions (500 iterations).
2. `BoxStudentRL`: PPO on that student (3000 iterations), with a larger box position error and pushes, the clip counting
   for less. The result is `models/pioneer_box_vault/model_2999.pt`.

Share of single attempts that get over, 3500 per test, no action noise, attempts cut off at 1.5 m or 2.2 rad from the
clip (`evaluate.py --cutoff loose`):

| Test | Without the clip | `BoxRandom` (uses the clip) |
|---|---|---|
| Clean | 96% | 99% |
| Sensor noise | 95% | 99% |
| Noise and pushes | 93% | 97% |
| Box position error up to 8 cm | 93% | 98% |
| Wider start positions | 88% | 96% |
| Box depths not trained on | 84% | 92% |

```bash
TASK=BoxStudent   ITERS=500  FROM=<BoxRandom checkpoint> sbatch --time=04:00:00 tools/box_vault/track_job.sh
TASK=BoxStudentRL ITERS=3000 MAX_STD=0.27 FROM=<BoxStudent checkpoint> CRITIC=<BoxRandom checkpoint> \
    sbatch --time=09:00:00 tools/box_vault/track_job.sh
$ISAACLAB -p tools/box_vault/evaluate.py --task Isaac-BoxStudentRL-PioneerHumanoid-v0 \
    --checkpoint <model.pt> --condition clean --cutoff loose --headless
```

It still needs where the box is, and its size, which a real robot would have to measure.

## Starting from standing

The clips start mid-step, but a walking policy hands the robot over standing. `BoxStudentStand` starts attempts between
the clip's first pose and standing. When more than 60% of the attempts from the hardest start get over, the start moves
5% closer to standing; below 25% it moves back. It reached a full standing start, then got over 69% of the time.

```bash
TASK=BoxStudentStand ITERS=4000 MAX_STD=0.27 FROM=<BoxStudentRL checkpoint> sbatch --time=12:00:00 tools/box_vault/track_job.sh
```

`evaluate.py --stand` tests with every attempt starting from standing.

## Arms after the climb

The retargeted clip leaves a shoulder stuck at its joint limits after the box, and a policy tracking it holds that arm
across its chest. `rest_arms.py` eases the arms to the default pose at the end of each clip:

```bash
python tools/box_vault/rest_arms.py outputs/box_vault/motions/ref_D_heights outputs/box_vault/motions/ref_D_rest
```

`BoxStudentRest` trains on those clips and rewards resting arms in the last part of the climb (`ARMS_AT_REST_WEIGHT`).
It continues a `BoxStudentStand` run with `RESUME`, which also restores the optimizer and iteration count. Copy that
run's folder into `outputs/rl/pioneer_box_student_rest/` first:

```bash
TASK=BoxStudentRest ITERS=4000 MAX_STD=0.27 RESUME=<run folder> CKPT=model_3999.pt \
    sbatch --time=12:00:00 tools/box_vault/track_job.sh
```

Continuing with a warm start (`FROM`) instead dropped the success rate by about half when the policy started updating.

The 84% policy was trained with a weight of 5 for 4000 iterations (81% over, arms still up), then with 20 (the value in
the config) for another 2000. On resuming, `train.py` sets the adaptive schedule's learning rate to the optimizer's
saved one; otherwise the run would start again from the config's learning rate.

## Lower motor torque

`BoxStudentSafe` continues a `BoxStudentRest` run with the motors held to 80% of their peak torque. The saved step 11000
model gets over about 82% of the time in training, but it is much more sensitive to delay than the full-torque policy:
in the MuJoCo copy with 4 ms of delay it got over the 0.65 m box 0 of 20 times, against 17 of 20. The lower cap limits
torque peaks, but the elbows, wrists and ankles can still stay above their rated torque for over a second. Do not run it
on the real robot.

## Keyboard demo

`tools/demo` drives one robot with five policies: flat, rough-terrain and stair walking, getting up, and this climb.
It runs in the team's Isaac Sim container, from the host:

```bash
tools/demo/run_demo.sh                       # a window on the desktop; keys go to it
tools/demo/run_demo.sh --headless --autotest # scripted check
```

| Key | Does |
|---|---|
| W, A / D, Q / E | Walk forward, step sideways, turn |
| 0, 1, 2, 3 | Walking policy: automatic, flat, rough, stairs |
| 6 | Put the robot in front of the box |
| 4 | Climb over it from there |
| H | Change the box height: 0.65, 0.89, 0.45 m |
| 7, 8, 9 | Put the robot at the flat, rough or stair area |
| B, R | Throw balls, reset |

In automatic mode, walking up to the box within reach also starts the climb. Walking takes over again once the robot has
been more than 0.35 m past the box, upright and at standing height for 1 s, or after 8.2 s. If it falls, the get-up
policy takes over.

The demo loads `model_3999.pt` by default; `--vault <model.pt>` picks another. Self-collision is off in the demo, though
the climb was trained with it on, so the arms can pass through the body.

## Tasks

| Task (`Isaac-<name>-PioneerHumanoid-v0`) | What it does |
|---|---|
| `BoxTrack` | Copies a retargeted human climb (imitation) |
| `BoxFree` | Same climb, tracking turned down in stages, plus a goal reward and contact penalties |
| `BoxRandom` | Random start positions and box depths, tracking back at full weight |
| `BoxStudent` | Distils `BoxRandom` into a policy without the clip inputs |
| `BoxStudentRL` | PPO on that student |
| `BoxStudentStand` | Moves its start towards standing |
| `BoxStudentRest` | Also rewards resting the arms after the box |
| `BoxStudentSafe` | `BoxStudentRest` with less motor torque |
| `BoxVault` | Earlier attempt with rewards only and no reference motion. It did not learn a usable climb |

Each has a `-Play-v0` version for videos. `BoxTrack`, `BoxFree` and `BoxRandom` share observations and actions, so each
one warm-starts from the previous one's checkpoint.

## 1. Make the motion reference

The motion comes from [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset), which is CC BY-NC-ND 4.0:
research use only. Keep it, and anything retargeted from it, out of git (`outputs/` is ignored).

1. Get the clip: `python -I tools/retarget/fetch_lafan1.py outputs/box_vault/motions/bvh obstacles2_subject2`
2. Cut 224.5 s to 232.5 s out of it into `outputs/box_vault/motions/clips/D.bvh` (keep the BVH header, keep only those
   frames and update `Frames:`).
3. Retarget it, with the GMR environment (see `tools/retarget/gmr_pioneer.py`):

   ```bash
   python tools/retarget/gmr_pioneer.py outputs/box_vault/motions/clips outputs/box_vault/motions/retargeted
   ```

4. Make one reference per box height:

   ```bash
   python tools/box_vault/prep_clip.py outputs/box_vault/motions/retargeted/D.npz \
       outputs/box_vault/motions/ref_D_heights \
       --start 2.1 --end 6.1 --box 2.15 3.4 0.35 1.5 \
       --heights 0.35 0.45 0.55 0.65 0.75 0.82 0.89 \
       --use 0.8542 --smooth 1 --hold 0.3 0.3
   ```

`--use 0.8542` is 41/48: the motors' no-load speed at 41 V rather than 48 V. The `BoxTrack`, `BoxFree` and `BoxRandom`
configs load `outputs/box_vault/motions/ref_D_heights` (override with `BOX_MOTION_DIR`; `track_job.sh` expects the
default).

## 2. Train (WATcloud)

Copy the repo, including `outputs/box_vault/motions/ref_D_heights`, to `~/pioneer_humanoid` on the cluster (or set
`REPO`). The job's default time limit is 30 minutes, so give real runs a longer one.

```bash
cd ~/pioneer_humanoid
ITERS=8000 sbatch --time=14:00:00 tools/box_vault/track_job.sh
TASK=BoxFree   ITERS=5000 FROM=<BoxTrack checkpoint> sbatch --time=14:00:00 tools/box_vault/track_job.sh
TASK=BoxRandom ITERS=3500 MAX_STD=0.27 FROM=<BoxFree checkpoint> sbatch --time=14:00:00 tools/box_vault/track_job.sh
```

`FROM` is a path relative to the repo, such as `outputs/rl/pioneer_box_track/<run>/model_6500.pt`. It loads the policy
and normalizers with a new optimizer, so it is a warm start, not an exact resume. `MAX_STD` caps the action noise.

The final policy was not trained in one pass of these commands: the tracker started on a slower reference and was moved
to this one partway, and the random-start run was done in two parts.

## 3. Record a video

```bash
TASK=BoxRandom PLAY=1 CKPT=outputs/rl/pioneer_box_random/<run>/model_3499.pt \
    BOX_PLAY_CLIP=6 BOX_PLAY_DEPTH=0.9 BOX_PLAY_START="-0.4,0.3,0.3" \
    sbatch --time=00:45:00 tools/box_vault/track_job.sh
```

- `BOX_PLAY_CLIP`: box height, 0 (0.35 m) to 6 (0.89 m)
- `BOX_PLAY_DEPTH`: box depth in m (`BoxRandom` only)
- `BOX_PLAY_START`: start offset `x,y,yaw` (`BoxRandom` only; random if unset)

Videos go to `outputs/rl/box_vault_videos/<job id>/`. Playing also exports `policy.onnx` and `policy.pt` next to the
checkpoint.

## Other scripts

`train_job.sh`, `play_job.sh` and `warm_start.py` belong to the reward-only `BoxVault` task.
