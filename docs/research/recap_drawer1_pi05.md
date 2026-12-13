# RECAP on pi0.5, one-block drawer_stow (Dec 2026)

**Goal:** get the pi0.5 (LeRobot 0.7) one-block `drawer_stow` policy out of its block-grasp stalls with RECAP
(π\*0.6, [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)), starting from the pre-decay 19.5k SFT checkpoint.
Tooling: `src/robot_learning/humanoid_robot_learning/recap/README.md`.

## Result

| Policy                               | Held-out stall restarts | Seeds 8000–8099 |
|--------------------------------------|-------------------------|-----------------|
| 19.5k checkpoint                     | 18% (18/100)            | 78% (78/100)    |
| Round 2, smoothed rollouts, filtered | 53% (53/100)            | 90% (90/100)    |

- **Stalls nearly tripled:** 18 → 53 of 100 held-out stall restarts, paired McNemar +38 / −3, p = 1e-8. Normal
  episodes improved too: 78 → 90, +18 / −6, p = 0.023.
- **The gain came from scripted corrections, not from rollouts.** Training on the policy's own rollouts alone made
  stalls worse (18 → 9). Adding 608 corrections, where a scripted expert takes over from the policy's own stalls,
  raised them to 45–53 in every variant.
- **Smoothing the rollouts' action targets cut the policy's jerk by a third at no cost in success**
  (command jerk 0.15 → 0.10).
- **A second RECAP loop did not add anything:** 51 vs 53 stalls (p = 0.86).

## Method

```
200 demos ─► SFT (19.5k) ─► 200 rollouts ─► scripted corrections from each stall ─► value + advantage labels ─► fine-tune ─► eval
```

- **Rollouts:** the policy on fresh layouts (seeds 10000+), recorded with the full sim state.
- **Corrections:** `synthetic_teleop.py --resume_from <rollouts> --resume_stall 10 --resume_every 2`. From 10 s after
  a failed rollout stalls, every 2 s, the scripted expert restarts from that sim state and finishes the stuck step.
  Every take succeeded. Corrections are always labelled positive.
- **Labels:**
  - Value: distributional, 201 bins.
  - Advantage: N = 50 steps (2 s).
  - Positive when above ε, the 30th percentile over successful episodes.
  - `--stall_negative 14` (not in π\*0.6): a failed rollout's frames from 14 s after its last task-step progress are
    always negative.
  - The advantage tag is dropped on 30% of frames so the plain prompt still works. Evals use `--advantage positive`.
- **Smoothed rollouts** (`label.py --smooth_rollouts 15`): after labelling, each rollout's 7 arm commands are replaced
  by a centred Savitzky–Golay fit (15 frames, cubic). It adds no lag because the whole episode is recorded. Rollout
  command jerk drops from 0.078 to 0.0066 rad/frame³, the same as the demos (0.0076). Labels come from the raw
  rollouts.

| Round                | Rollouts from (seeds)          | Rollout success | Corrections | Frames  | Trained from     |
|----------------------|--------------------------------|-----------------|-------------|---------|------------------|
| Control              | —                              | —               | —           | demos   | 19.5k            |
| 1                    | 19.5k (10000–10199)            | 153/200         | —           | —       | 19.5k            |
| 2                    | same as round 1                | 153/200         | **608**     | 371,527 | 19.5k            |
| 2, smoothed rollouts | same as round 1                | 153/200         | 608         | 371,527 | 19.5k            |
| 3, smoothed rollouts | round 2 smoothed (10400–10599) | 190/200         | 608         | 484,185 | round 2 smoothed |

Round 2's 608 corrections come from round 1's 47 failed rollouts. Label quality per round (successful episodes'
frames positive / failed rollouts' frames negative): round 2 83.7% / 82.0%, round 3 80.4% / 79.2%.

## Training recipe

| | |
|---|---|
| Init | 19.5k (round 3: round 2 smoothed), fresh optimizer |
| Trained | Gemma 2B and the action expert; SigLIP frozen |
| Actions | relative to the chunk's start state, normalised with the demos' stats |
| Precision | pure bf16 weights and AdamW state, stochastic rounding |
| Batch / LR | 32; peak 2.5e-5 after 200 warmup steps |
| Schedule | WSD: constant, then decay over the last ~20% to 2.5e-6. The pre-decay checkpoint is kept for branching |
| Steps | 1.08 passes over the round's data (round 2: 12,600) |

Re-warming a decayed pi0.5 to 2.5e-5 is what openpi does when it fine-tunes its decayed base, and Ibrahim et al. 2024
([arXiv 2403.08763](https://arxiv.org/abs/2403.08763)) show re-warm + re-decay matches retraining.

## Training optimization: bf16 with stochastic rounding

- **Pure-bf16 weights and AdamW state** (`--policy.dtype=bfloat16`). About 3.2B parameters train. bf16 weights and
  Adam state take 6 bytes per parameter instead of 12 with fp32, which is what lets the full model train on one GPU
  (20.6 GB peak at batch 32, 1.95 s/step).
- **Stochastic rounding in AdamW** (`--bf16_stochastic_round=true`, torchao `_AdamW`). With bf16 weights,
  round-to-nearest drops any update smaller than half the gap to the next bf16 value: at lr 2.5e-5 a typical Gemma
  weight (|w| ≈ 0.02, gap 1.2e-4) never moves. Stochastic rounding rounds up or down in proportion to the remainder,
  so small updates add up on average, at no extra memory (Zamirai et al. 2020,
  [arXiv 2010.06192](https://arxiv.org/abs/2010.06192)).

| Rounding   | Steps (LR)                         | Gemma weights changed | Action expert changed |
|------------|------------------------------------|-----------------------|-----------------------|
| nearest    | 2k → 6k (2.1e-5 → 2.8e-6)          | **6.8%**              | 20.7%                 |
| stochastic | 6k → 18k (2.5e-5), base SFT        | **82.3%**             | 60.7%                 |
| stochastic | 12k → 12.6k (≤ 4e-6, end of decay) | **60.0%**             | —                     |

With round-to-nearest, 93% of Gemma never changed in 4,000 steps. With stochastic rounding, 60% changed in 600 steps
at the end of the decay. (The intervals differ, and there is no success-rate ablation.)

## Evaluation

- **Held-out stalls:**
  - 50 stall states, taken from 24.5k failures 12 s into the block pick, 2 restarts each = 100 episodes.
  - Restart i uses state i mod 50 and seed 7000 + i, so every policy sees the same 100 cases. 25 s limit.
- **Normal episodes:** seeds 8000–8099, 40 s limit.
- **Never trained on:** stall states and eval seeds. Tests are paired McNemar, exact, two-sided.
- **Bar:** eval is noisy (re-running 19.5k flipped 21 of 87 seed outcomes), so the pre-registered bar was ≥ 10/100 stall
  restarts over both 19.5k and the control.
- **"Filtered":** commands pass through the real arm's `joint_command` low-pass (α = 0.4, 50 Hz) in sim. On round 2 it
  made no difference to success (47 vs 45, p = 0.86).

## Results (N = 100 each)

| Policy                                   | Held-out stalls | Seeds 8000–8099 | Command jerk (rad/frame³) |
|------------------------------------------|-----------------|-----------------|---------------------------|
| 19.5k                                    | 18              | 78              | 0.078                     |
| Control: demos only                      | 12              | 90              | 0.077                     |
| Round 1: + rollouts                      | 9               | 71              | 0.137                     |
| Round 2: + 608 corrections               | 45              | 86              | 0.151                     |
| Round 2, filtered                        | 47              | 91              | 0.15–0.17                 |
| **Round 2, smoothed rollouts, filtered** | **53**          | **90**          | **0.10–0.11**             |
| Round 3, smoothed rollouts, filtered     | 51              | 87              | —                         |

Command jerk is the median ‖Δ³a‖ of the 7 arm commands. For the demos it is 0.0076.

McNemar against 19.5k and the demos-only control. Each cell is +gained / −lost, then p: +38 / −3 means 38 episodes
this policy passed and the reference failed, and 3 the other way round.

| Policy                         | Stalls vs 19.5k    | Seeds vs 19.5k      | Stalls vs control | Seeds vs control |
|--------------------------------|--------------------|---------------------|-------------------|------------------|
| Control                        | +6 / −12, 0.24     | +20 / −8, 0.036     | —                 | —                |
| Round 1                        | +3 / −12, 0.035    | +15 / −22, 0.32     | +2 / −5, 0.45     | +4 / −23, 0.0003 |
| Round 2                        | +38 / −11, 0.00014 | +18 / −10, 0.18     | +40 / −7, 1e-6    | +8 / −12, 0.50   |
| Round 2, filtered              | +36 / −7, 9e-6     | +21 / −8, 0.024     | +40 / −5, 8e-8    | +10 / −9, 1.0    |
| **Round 2, smoothed rollouts** | **+38 / −3, 1e-8** | **+18 / −6, 0.023** | +46 / −5, 2e-9    | +8 / −8, 1.0     |
| Round 3, smoothed rollouts     | +39 / −6, 5e-7     | +16 / −7, 0.093     | +40 / −1, 4e-11   | +8 / −11, 0.65   |

Between the round 2 and 3 variants nothing is significant. Round 2 smoothed vs round 2 filtered: stalls +18 / −12,
p = 0.36. Round 3 vs round 2, both smoothed: +16 / −18, p = 0.86.

## What we learned

1. **RECAP can't invent missing behaviour.** On its own rollouts (round 1), only 4 of 153 successful rollouts were
   still picking at 14 s. The rare retries that escaped stalls were labelled negative, so "Advantage: positive"
   suppressed them: stalls 18 → 9. The value also can't see the cause early: stall vs success AUC is 0.60 at the
   start of the pick and 0.95 only after 10 s.
2. **Corrections supply it.** Scripted takeovers from the policy's own stalls put recovery into the data:
   18 → 45 stalls, +40 / −7 vs a demos-only control trained with the same recipe.
3. **Stuck frames need an explicit label.** Once the value knows a rollout is doomed, its advantage is ≈ 0, so stuck
   frames fall either side of ε by noise: 59% were positive in round 1. `--stall_negative 14` raised true negatives
   to false positives on those frames from 0.69 : 1 to 4.6 : 1.
4. **Self-imitation copies jitter, and smoothing the targets fixes it.** RECAP doubled command jerk (0.078 → 0.15)
   because the policy imitates its own rollouts. Neither the recipe (control 0.077) nor the corrections (0.009)
   caused it. Smoothing the rollouts' action targets brought it down to 0.10 at equal success.
5. **More loops didn't help.** A second round with new rollouts held at 51 / 87. Round 3 with 289 new corrections and a
   jerk penalty in the return dropped to 31 / 58. CFG on the tag (β = 2) gave 51 vs 45 stalls, p = 0.42.

## Next steps

- **Isolate tags vs corrections:** train on demos + corrections with no tags (filtered BC). On the cube task, RECAP
  equalled filtered BC.
- **More stall diversity:** corrections came from 47 stall layouts. 47 of the 100 held-out restarts still fail.
- **Ablate `--stall_negative` and stochastic rounding on success rate:** both have mechanism-level evidence only.
- **Run the best policy on the real arm.**
