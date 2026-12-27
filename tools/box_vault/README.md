# Box vault

The whole-body Pioneer walks up to a box about waist height, climbs over it and walks off.
Task code: `src/simulation/humanoid_rl_tasks/humanoid_rl_tasks/box_vault/`.

## Status

Simulation only. It has not been run on the real robot.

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

## Tasks

| Task (`Isaac-<name>-PioneerHumanoid-v0`) | What it does |
|---|---|
| `BoxTrack` | Copies a retargeted human climb (imitation) |
| `BoxFree` | Same climb, tracking turned down in stages, plus a goal reward and contact penalties |
| `BoxRandom` | Random start positions and box depths, tracking back at full weight |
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
