# Ccap1: policy trained under the real arm's joint speed cap (trained 2026-12-01 on the PC)

`model.zip` + `model_vecnorm.pkl` = the exponential-average weights of run Ccap1 at **36M steps** (`pc_runs\Ccap1\model_ema`, snapshotted while the run was still going to 40M).

**Needs unclipped actions and the speed cap** (`EnvConfig(clip_action=False, max_ref_speed=1.57, max_steps=360)`).
`view_policy.py` reads both from `config.json` next to the model:

    ~/mj-venv/bin/mjpython view_policy.py model/model.zip

## Result (simulation only, one training seed)
200 episodes, seed 7000, 360 steps (12 s) per goal, reference speed capped at 1.57 rad/s (the 90 deg/s software cap in `arm_actuators.yaml`, "not bench-tested"):

| | strict (1 mm and 0.2 deg over the last second) | within 5 mm | over 20 mm | median |
|---|---|---|---|---|
| all goals | 80% | 86% | 8% | 0.27 mm |
| goals more than 5% from every joint limit (107 of 200) | 92% | 95% | 2% | 0.25 mm |

The same test on C60 (C60 (backup, not in the repo), trained with no speed limit, then scaled down at test time): 82% / 91% / 0.27 mm. The two are tied within noise (about +-4 points at 200 episodes).
At 160 steps instead of 360 the capped models lose a lot of success to the clock (C60 + cap 66%, Ccap0 62%). Use 360.

## How it was made
1. Ccap0: `train_vec.py --name Ccap0 --envs 7 --steps 15000000 --eval-every 2500000 --std-init 0.4 --ent-coef 0 --max-ref-speed 1.57` (from scratch).
2. Ccap1: `train_vec.py --name Ccap1 --envs 7 --steps 40000000 --eval-every 3000000 --resume pc_runs\Ccap0\model_raw --std-init 0.4 --ent-coef 0 --max-ref-speed 1.57`
   (continued from Ccap0's raw weights and normalization at 15M steps; the weight average restarted at the resume; the 36M checkpoint is the one saved here).
Everything else is the C60 recipe (see `the C60 notes (not in the repo)`): 7 envs, 256 x 256 ELU, lr 3e-4, std init 0.4, no entropy bonus, unclipped actions, 360-step training episodes.
Scores logged during training are in the first-15M and Ccap1 score logs (kept on the PC). Those use 50 episodes at 160 steps and read high; do not compare them with the table above.

## What the speed cap is
`EnvConfig.max_ref_speed` (rad/s): each control step, if the largest joint reference move would exceed `max_ref_speed / 30`, the whole action is scaled down (same direction, smaller size).
It limits the joint *reference*, not the joint itself. The PD-controlled joints lag and then catch up, so the actual joint speed (position change per step) still passes 1.57 rad/s on about 5% of steps
(measured on this model, 100 episodes: 4.7% of steps over 1.57 rad/s, 99th percentile 1.80, peak 3.05).
Running this same model with the cap at 1.3 (`--max-ref-speed 1.3`) cuts that to 1.2% of steps (99th percentile 1.62, peak 2.63) with no accuracy loss: 80% strict, 93% on goals away from the limits (200 episodes, 360 steps).
The model was trained at 1.57, so 1.3 is a test-time change only. The remaining excess is mostly the forearm roll chattering, even at very small reference speeds. It is not removed by the cap.

## Caveats
- Simulation only. Not run on the arm. The sim has no joint speed limit of its own, and its torque limits (53/22/7 N m) are higher than the configured real caps (18/9/0.3 N m); neither is checked against datasheets.
- One seed, 200 episodes per score. Results from different sample sizes or episode lengths are not comparable.
- Goals within 5% of a joint limit are the main failure case (the policy often stalls 20 mm or more away).
- The 36M checkpoint is one of several similar ones; the 40M final was not scored.
