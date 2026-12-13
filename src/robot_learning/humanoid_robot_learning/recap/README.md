# RECAP

Offline RL for a VLA policy, after π\*0.6 ([arXiv 2511.14759](https://arxiv.org/abs/2511.14759)): roll the policy out,
score every frame with a value function, tag each frame "Advantage: positive / negative", fine-tune the policy on all
of it with the tag in the prompt, and ask for "positive" at run time.

```
demos ─► SFT policy ─► rollouts (+ corrections) ─► value V(s) ─► advantage labels ─► fine-tune ─► eval "positive"
             ▲                                                                                        │
             └──────────────────────────────────── next round ◄───────────────────────────────────────┘
```

## Where everything is

| Step | Code (under `src/robot_learning/humanoid_robot_learning/` unless noted) | Output |
|---|---|---|
| Roll out + record | `sim/evaluate.py --record`, `recap/rollouts.py` | LeRobot dataset with the RECAP features |
| Merge datasets | `recap/merge.py` (`humanoid-merge-takes` + defaults) | one dataset; inputs without RECAP features get defaults |
| Corrections (scripted) | `src/teleop/pioneer_leader_arm_teleop/synthetic/synthetic_teleop.py --resume_from` | scripted takes resuming failed rollouts |
| Returns | `recap/data.py` | per-frame Monte Carlo return + value inputs |
| Value (sim state) | `recap/value.py` | `value.pt` |
| Value (images) | `recap/value_image.py`, `recap/image_encoders.py` | `value_image.pt`, `values.npy` |
| Labels | `recap/label.py` | `recap_labels_r<k>.parquet`, tagged training copy |
| Fine-tune | `train.py` (any LeRobot policy whose cameras are the dataset's size, e.g. Pioneer-1) | checkpoint |
| Eval | `sim/evaluate.py --advantage positive` | success rate |

**RECAP features** (`recap/features.py`): two extra per-frame dataset features. `observation.sim_state` is the full
MuJoCo state (the value reads it; corrections restart from it). `recap.episode` is [success, source, round, has_state], the same
on every frame of an episode. Datasets without them (teleop demos, real data) get defaults at merge (`recap/merge.py`): successful
demo, no sim state.

## Key definitions

| | |
|---|---|
| Return | −1 per step; a failure costs `--fail_s` more (default: the time limit). Normalised: successes in (−0.5, 0], failures in [−1, −0.5] |
| Value | 201-bin distribution over the return, cross-entropy on Monte Carlo targets, best held-out step kept |
| Advantage | `A_t = r_t + … + r_{t+N−1} + V(s_{t+N}) − V(s_t)`, N = `--horizon` 50 steps (2 s) |
| Positive | `A_t > ε`, ε = 30th percentile of A over successful episodes (`--positive_frac 0.7`). Corrections and frames with no sim state are always positive |
| Tag dropout | 30% of frames get no tag (`--dropout`), so the plain prompt still works |
| Smoothed rollouts (`--smooth_rollouts 15`, not in π\*0.6) | The training copy's rollout arm commands get zero-lag Savitzky–Golay smoothing (15 frames, cubic; `recap/smoothing.py`), so the policy stops copying its own jitter. Labels come from the raw rollouts. drawer_stow pi0.5: rollout jerk 0.078 → 0.0066 rad/frame³; the policy's commands 0.15 → 0.10 at equal success |

## Run one round

```bash
# 1. rollouts of the current policy, two processes in parallel on disjoint seeds (`&` backgrounds each one, `wait`
#    blocks until both exit; check both logs end with their `[EVAL] ... success` line), merged with the demos
mkdir -p outputs/recap
python -m humanoid_robot_learning.sim.evaluate --scene drawer_stow --policy <sft>/pretrained_model --round 1 \
  --episodes 50 --seed 1000 --record datasets/recap/r1_rollouts/a > outputs/recap/r1_a.log 2>&1 &
python -m humanoid_robot_learning.sim.evaluate --scene drawer_stow --policy <sft>/pretrained_model --round 1 \
  --episodes 50 --seed 1050 --record datasets/recap/r1_rollouts/b > outputs/recap/r1_b.log 2>&1 &
wait
python -m humanoid_robot_learning.recap.merge datasets/<demos> datasets/recap/r1_rollouts/a datasets/recap/r1_rollouts/b \
  --output datasets/recap/r1_all

# 2. value, then labels + tagged training copy
python -m humanoid_robot_learning.recap.value --dataset datasets/recap/r1_all --scene drawer_stow --out outputs/recap/value_r1
python -m humanoid_robot_learning.recap.label --dataset datasets/recap/r1_all --value outputs/recap/value_r1/value.pt \
  --round 1 --training_copy datasets/recap/r1_train

# 3. fine-tune from the SFT checkpoint on the tagged copy, evaluate with the positive tag (unseen seeds)
python -m humanoid_robot_learning.train --policy.path=<sft>/pretrained_model --dataset.root=datasets/recap/r1_train ...
python -m humanoid_robot_learning.sim.evaluate --scene drawer_stow --policy <recap>/pretrained_model \
  --advantage positive --episodes 100 --seed 8000
```

Optional scripted corrections between 1 and 2 (then merge them in too):

```bash
python src/teleop/pioneer_leader_arm_teleop/synthetic/synthetic_teleop.py --scene drawer_stow --record \
  --resume_from datasets/recap/r1_rollouts/a datasets/recap/r1_rollouts/b
```

## Value from images (real robot)

`value.py` reads privileged sim state, which hardware does not have. `value_image.py` sees what the policy sees (both
cameras, joints, instruction). **Use `--encoder dinov3` for real-world runs**: frozen DINOv3 (the backbone Pioneer-1
already uses) + a ~2M-param reader, cheap to retrain each round on one GPU. `--encoder gemma3` is π\*0.6's
SigLIP + Gemma 3 270M (gated weights, much heavier).

```bash
python -m humanoid_robot_learning.recap.value_image --encoder dinov3 --dataset datasets/recap/r1_all --max_s 40 \
  --out outputs/recap/value_dinov3_r1 --values
python -m humanoid_robot_learning.recap.label ... --values outputs/recap/value_dinov3_r1/values.npy
```

Still sim-only: `label.py` only judges frames that have a sim state; the rest are forced positive.

## What we know

**Rubik's cube, Pioneer-1, 19 teleop demos, one round** (100 rollouts of the SFT policy; eval on the same 100 unseen
seeds; paired exact McNemar). Run with a scratch script that calls this package's returns, value, advantage, labelling
and tag code, not through the commands above; the guidance row used guidance code that is not in the repo.

| Policy | Success |
|---|---|
| SFT (demos only) | 56/100 |
| RECAP, prompt "… Advantage: positive" | **70/100** (vs SFT: +17 / −3, p = 0.003) |
| same model, "… Advantage: negative" / no tag | 57/100 / 61/100 |
| RECAP positive + guidance g = 2 | 69/100 |

- The plain text tag works: no learned embedding is needed. The policy reads it (positive vs negative +14 / −1, p = 0.001).
- Classifier-free guidance on the tag adds nothing here.
- drawer_stow_two (earlier): fully fine-tuning on mostly failed rollouts dropped success from 38% to 12–22%. Keep
  failures a minority.

## Not RECAP

Online PPO on a frozen Pioneer-1 + head (`ppo/`, drawer_stow_two) lives in its own branch; it reuses the recorded sim
states for start states but is a different method.
