# RECAP on pi0.5, one-block drawer_stow — research log (Dec 2026)

**Goal:** use RECAP (π\*0.6, [arXiv 2511.14759](https://arxiv.org/abs/2511.14759)) to get the pi0.5 (LeRobot 0.7)
one-block `drawer_stow` policy out of its block-grasp stalls. Start from the pre-decay 19.5k SFT checkpoint. Tooling:
`src/robot_learning/humanoid_robot_learning/recap/README.md` (RECAP PR stack #647–#650, #664, #665).

**Result:** RECAP gave one clear gain, and it came from scripted corrections.

| Policy                               | Held-out stall restarts | Seeds 8000–8099 |
|--------------------------------------|-------------------------|-----------------|
| 19.5k checkpoint                     | 18% (18/100)            | 78% (78/100)    |
| Round 2, smoothed rollouts, filtered | 53% (53/100)            | 90% (90/100)    |

- **Stall restarts, 53 vs 18:** McNemar p = 1e-8 (38 escaped only by round 2, 3 only by 19.5k).
- **Seeds, 90 vs 78:** p = 0.023.
- **Every round 2 variant reached 45–53/100 stalls.**
- **What didn't help:** rollouts on their own (round 1) made stalls worse, and neither second loop (round 3 and the
  smoothed-rollouts round 3) improved on round 2.

## Training recipe

Every fine-tune, all rounds and the control:

| | |
|---|---|
| Base policy | pi0.5 SFT on 200 scripted demos, checkpoint 019500, before its LR decay. 24.5k is the decayed end of that run |
| Init | 19.5k with a fresh optimizer (the r3-no-jerk and smoothed-rollouts round 3 runs start from a round 2 checkpoint) |
| Trained | Gemma 2B and the action expert; SigLIP frozen (`--policy.train_expert_only=false --policy.freeze_vision_encoder=true`) |
| Actions | relative to the chunk's start state (`--policy.use_relative_actions=true`), normalised with the 200 demos' stats |
| Precision | pure bf16 weights and optimizer state, AdamW with stochastic rounding (see Training optimizations) |
| Batch / LR | batch 32, peak 2.5e-5, 200 warmup steps |
| Schedule | WSD: constant after warmup, then decay over the last ~20% to 2.5e-6 (`--wsd_decay_start`). The checkpoint where decay starts is kept so a later run can branch from it |
| Steps | 1.08 passes over the round's data: control and round 1 7,500, round 2 12,600, round 3 18,800, smoothed-rollouts round 3 16,300 |
| Prompt | advantage tag `" Advantage: positive/negative"`, dropped on 30% of frames; evals use `--advantage positive` |

Re-warming a decayed pi0.5 to 2.5e-5 matches openpi's own fine-tunes of the decayed base. Ibrahim et al. 2024
([arXiv 2403.08763](https://arxiv.org/abs/2403.08763)) find that re-warm, re-decay and replay match retraining. An
earlier collapse when re-warming came from Pioneer-1 at 1e-4, not from this recipe.

## Training optimizations

Per run: peak GPU memory 20.6 GB at batch 32, steady state 1.95 s/step (16 samples/s), single GPU.

- **Pure-bf16 weights and AdamW state** (`--policy.dtype=bfloat16`).
  *Why:* about 3.2B parameters train (Gemma 2.5B + action expert 0.7B). fp32 master weights plus fp32 Adam state
  take 12 bytes per trained parameter (~38 GB) before gradients and activations; bf16 weights and state take 6
  (~19 GB). That halving is what lets the full model train on one GPU, and keeps a resume's optimizer state (13 GB)
  small enough to load.
- **Stochastic rounding in AdamW** (`--bf16_stochastic_round=true`, torchao's `_AdamW`;
  `humanoid_robot_learning/optimizers.py`, not in a PR yet).
  *Why:* with bf16 weights, round-to-nearest drops any update smaller than half the gap to the next bf16 value (2⁻⁸
  of the weight). At lr 2.5e-5 a typical Gemma weight (|w| ≈ 0.02, gap 1.2e-4) never moves. Stochastic rounding
  rounds up or down with probability proportional to the distance, so small updates add up correctly on average, at
  no extra memory (Zamirai et al. 2020, [arXiv 2010.06192](https://arxiv.org/abs/2010.06192)). Measured below.
- **Gradient checkpointing** (`--policy.gradient_checkpointing=true`).
  *Why:* with Gemma trained, the activations stored for the backward pass at batch 32 compete with the weights and
  optimizer state for GPU memory. Checkpointing recomputes them in the backward pass instead, trading about one extra
  forward pass for that memory.
- **`torch.compile`** (`--policy.compile_model=true`; a 30-step compiled smoke test first, eager fallback).
  *Why:* fuses kernels and removes Python overhead per step. It costs about 3–4 min of compiling at the start and
  after each resume. The eager speed was never measured, so the speedup is unknown.
- **Dataset copied to local disk; 6 loader workers, prefetch 4, pyav decoding.**
  *Why:* decoding the camera videos from network storage was the bottleneck. With a local copy, loading takes
  0.002 s of the 1.95 s step, so the GPU never waits for data.
- **Time budget and resume** (stop with SIGINT at 650 min; a follow-up run resumes from `last`).
  *Why:* each run has a 12 h wall-clock limit, and longer runs need more (the base SFT's 24,500 steps take ~13 h).
  Stopping cleanly saves a checkpoint instead of losing the work, and resuming with the same schedule keeps the decay
  at the planned step (a smoke test checks the schedule survives a resume).
- **Checkpoint pruning:** keep the newest 2, the step where decay starts, and weights only (no optimizer state) at
  multiples of `KEEP_EVERY`.
  *Why:* a checkpoint with optimizer state is 18 GB, so keeping every save (every 1,500 steps) would take hundreds
  of GB. The newest two are enough to resume, the pre-decay checkpoint is where later rounds branch from, and weights
  alone are enough to evaluate.

**Weight updates, round-to-nearest vs stochastic rounding** (`weight_change.py`: share of weights that changed between
two checkpoints):

| Run                   | Rounding   | Steps (LR)                       | Gemma changed | Expert changed |
|-----------------------|------------|----------------------------------|---------------|----------------|
| Probe SFT             | nearest    | 2k → 6k (2.1e-5 → 2.8e-6)        | **6.8%**      | 20.7%          |
| Base SFT              | stochastic | 6k → 18k (2.5e-5)                | **82.3%**     | 60.7%          |
| Round 2               | stochastic | 12k → 12.6k (final decay ≤ 4e-6) | **60.0%**     | —              |
| Round 3 smoothed      | stochastic | 12k → 16.3k (decay)              | **74.1%**     | —              |

The intervals differ, so these are not a controlled comparison. But with nearest rounding, 93% of Gemma's weights
stayed exactly unchanged over 4,000 steps. With stochastic rounding, 60% changed in 600 steps even at the end of the
decay. There was no success-rate ablation of the two.

Cheaper recipes tried first, then dropped: training only the action expert, with Gemma frozen in FP8 (`t1b`) or bf16
(`t0`). They ran at 0.6–0.75 s/step at batch 32, but the action loss never reaches Gemma. SigLIP in FP8 gives NaN loss.

## Evaluation

| | |
|---|---|
| Held-out stall eval | 50 stall states (`drawer1_stalls50_24k5.npz`: 24.5k failures 12 s into the block pick, layouts from 8000–8099 / 9000–9299), 2 restarts each = 100 episodes: `--seed 7000 --episodes 100 --max_s 25 --start_states <npz>` |
| Normal eval | seeds 8000–8099, `--max_s 40` |
| Pairing | restart i uses stall state i mod 50 and seed 7000 + i, so every branch sees the same 100 (state, seed) pairs. McNemar tests are paired, exact two-sided |
| Noise | eval is not deterministic: rerunning 19.5k on 8000–8099 flipped 21/87 outcomes. Pre-registered bar: RECAP helps only if it beats both 19.5k and the control by ≥ 10/100 stall restarts |
| "Filtered" | the policy's commands pass through the real arm's `joint_command` low-pass (α = 0.4 at 50 Hz) in sim. That option is not in the PR stack |
| Data never trained on | the held-out stalls and seeds 8000–8099 / 9000–9330. Training rollouts use fresh seeds 10000+ |

## RL rollout and correction schedule

| Round                | Rollout policy (seeds)         | Rollout success | New corrections | Frames  | Trained from     |
|----------------------|--------------------------------|-----------------|-----------------|---------|------------------|
| Control              | —                              | —               | —               | demos   | 19.5k            |
| 1                    | 19.5k (10000–10199)            | 153/200         | —               | —       | 19.5k            |
| 2                    | round 1's rollouts             | 153/200         | **608**         | 371,527 | 19.5k            |
| 2, smoothed rollouts | round 1's rollouts             | 153/200         | (round 2's)     | 371,527 | 19.5k            |
| 3                    | round 2 (10200–10399)          | 174/200         | **289**         | 557,320 | 19.5k            |
| 3, no jerk penalty   | round 3's data, relabelled     | —               | —               | 557,320 | round 2          |
| 3, smoothed rollouts | round 2 smoothed (10400–10599) | 190/200         | —               | 484,185 | round 2 smoothed |

Round 2's corrections come from round 1's 47 failed rollouts, round 3's from the round 2 policy's 26 failures. Round 3
and later rollouts ran with the arm low-pass ("filtered"); round 3's frames include round 2's data, and the smoothed
round 3's rollout arm commands are smoothed.

- **Corrections:**
  - `synthetic_teleop.py --resume_from <rollouts> --resume_stall 10 --resume_every 2`: the scripted expert takes over
    each failed rollout every 2 s, from 10 s after its stall began, one take per start.
  - It stops once the stuck step is done. Every take succeeded.
  - Corrections are source `correction` and always labelled positive.
- **Labels:**
  - Value: distributional, 201 bins, trained on all rollouts of the round.
  - Advantage: N = 50 steps.
  - ε: the 30th percentile over successful episodes.
  - `--stall_negative 14` (#664): a failed rollout's frames 14 s after its last task-step progress are negative.
  - Each round's data step checks label quality: TP ≥ 70% (frames of successful episodes positive) and TN ≥ 70%
    (failed rollouts' frames negative). Round 2: TP 83.7% / TN 82.0%. Round 3: 89.5% / 78.5%. Smoothed-rollouts
    round 3: 80.4% / 79.2%.
- **Correction trimming:** corrections are cut 8 frames after their step completes. With the original plan, 125 of 608
  takes ran on after their step. A plan fix (check `in_drawer` before grasping again) cut "gave up" takes from 11.8%
  to 4.8% but not to zero, and 20% of takes still run more than 1 s past their step. So the trim is still needed, and
  the fix is not in the stack.
- **Smoothed rollouts** (`label.py --smooth_rollouts 15`, #665): zero-lag Savitzky–Golay smoothing, centred, 15 frames,
  cubic. It applies to the rollouts' 7 arm commands in the training copy, after labelling. Rollout command jerk drops
  from 0.078 to 0.0066 rad/frame³ (demos 0.0076).

## Results (N = 100 each, paired)

| Policy                                   | Steps  | Held-out stalls | Seeds 8000–8099 | Command jerk (median ‖Δ³a‖, rad/frame³) |
|------------------------------------------|--------|-----------------|-----------------|-----------------------------------------|
| 19.5k                                    | —      | 18              | 78              | 0.078                                   |
| Control: demos only                      | 7,500  | 12              | 90              | 0.077                                   |
| Round 1: + rollouts                      | 7,500  | 9               | 71              | 0.137                                   |
| Round 2: + 608 corrections               | 12,600 | 45              | 86              | 0.151                                   |
| Round 2, CFG β = 2                       | —      | 51              | 81              | —                                       |
| Round 2, filtered                        | —      | 47              | 91              | 0.15 (seeds) / 0.168 (stalls)           |
| **Round 2, smoothed rollouts, filtered** | 12,600 | **53**          | **90**          | **0.102 / 0.109**                       |
| Round 3, smoothed rollouts, filtered     | 16,300 | 51              | 87              | —                                       |

For reference, the demos' command jerk is 0.0076. The 24.5k decayed SFT scores 87 on seeds (352/400 on 8000–8099 +
9000–9299).

Paired McNemar against 19.5k and against the demos-only control. Each cell is gained / lost (outcomes this policy passed
and the reference failed / the reverse), then the exact two-sided p.

| Policy                         | Stalls vs 19.5k  | Seeds vs 19.5k    | Stalls vs control | Seeds vs control |
|--------------------------------|------------------|-------------------|-------------------|------------------|
| Control                        | 6 / 12, 0.24     | 20 / 8, 0.036     | —                 | —                |
| Round 1                        | 3 / 12, 0.035    | 15 / 22, 0.32     | 2 / 5, 0.45       | 4 / 23, 0.0003   |
| Round 2                        | 38 / 11, 0.00014 | 18 / 10, 0.18     | 40 / 7, 1e-6      | 8 / 12, 0.50     |
| Round 2, CFG β = 2             | 40 / 7, 1e-6     | 16 / 13, 0.71     | 42 / 3, 9e-10     | 8 / 17, 0.11     |
| Round 2, filtered              | 36 / 7, 9e-6     | 21 / 8, 0.024     | 40 / 5, 8e-8      | 10 / 9, 1.0      |
| **Round 2, smoothed rollouts** | **38 / 3, 1e-8** | **18 / 6, 0.023** | 46 / 5, 2e-9      | 8 / 8, 1.0       |
| Round 3, smoothed rollouts     | 39 / 6, 5e-7     | 16 / 7, 0.093     | 40 / 1, 4e-11     | 8 / 11, 0.65     |

Between RECAP variants nothing is significant: round 2 smoothed rollouts vs round 2 filtered 18 / 12 stalls (p = 0.36),
CFG β = 2 vs round 2 22 / 16 (p = 0.42), round 3 smoothed rollouts vs round 2 smoothed rollouts 16 / 18 (p = 0.86).

## What we learned

- **Rollouts alone made stalls worse (round 1, 18 → 9):**
  - RECAP can't invent behaviour that isn't in the data. Only 4 of 153 successful rollouts were still picking at 14 s.
  - The retries that let 19.5k escape some stalls were labelled negative, so asking for "positive" suppressed them.
  - The value also can't see the cause: stall vs success AUC is 0.60 at the start of the pick and 0.95 only after 10 s.
- **Stuck frames need a rule:** once the value knows a rollout is doomed, A ≈ 0 whatever the arm does.
  - Stuck frames then land either side of ε by noise: 59% positive in round 1, true negatives to false positives
    0.69 : 1.
  - `--stall_negative 14` raised that to 4.6 : 1. It is not in π\*0.6, and there is no policy-level ablation of it.
- **Corrections are what worked (round 2):** scripted takeovers from the policy's own stalls put the missing recovery
  behaviour in the data. Stalls went 18 → 45 (vs control 12).
- **RECAP doubles jerk, because the policy imitates its own rollouts:** round 2's command jerk was 0.15 vs 0.078.
  - The fine-tune recipe (control 0.077) and the corrections (0.009) don't cause it.
  - A jerk penalty in the return barely changed the labels (7.2% flipped), and round 3 with it was worse.
  - Smoothing the rollouts' action targets (#665) cut the policy's jerk by about 1/3 at equal success.
- **Second loops didn't add:**
  - Round 3 (new rollouts + 289 corrections, from 19.5k) fell to 31 stalls and 58 seeds.
  - Continuing round 2 on round 3's data without the jerk penalty collapsed seeds (22/50 at step 9,000).
  - The smoothed-rollouts round 3 (new rollouts, no new corrections, from round 2 smoothed rollouts) stayed level:
    51 / 87.
- **Didn't help, left out of the stack:**
  - CFG on the advantage tag (β = 2: 51 vs 45 stalls, p = 0.42; seeds 81 vs 86).
  - The jerk penalty.
  - Inference-time chunk smoothing (never evaluated).
  - The arm low-pass in sim: 47 vs 45, p = 0.86, but it cuts executed joint jerk by 36%. Not in the stack for now,
    but every "filtered" eval above uses it.

## Caveats and next steps

- **Tags vs corrections not isolated:** a "demos + corrections, no tags" (filtered BC) branch would show whether
  advantage conditioning adds anything over imitating the corrections. On the cube task, RECAP equalled filtered BC.
- Corrections come from 47 stall layouts. Fresh rollouts on more seeds would add stall diversity.
- 47 of the 100 held-out stall restarts are still not escaped by the best policy.
- `--stall_negative` and stochastic rounding have mechanism-level evidence only (label quality, weight updates), not a
  success-rate ablation.
- Not yet run on the real arm.
