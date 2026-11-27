# ACP paper notes (arXiv 2610.31608, ETH Zurich)

Contact-conditioned tracker plus contact planner, three training stages, Isaac Lab, PPO. Notes below are what matters for the
Pioneer get-up work. Section and table names are the paper's (supplementary).

## Training time (the question that prompted these notes)

| Stage | What | Wall time | Hardware | Parallel envs |
|---|---|---|---|---|
| 1 | Contact-conditioned tracking of reference motions | ~1 day | 3x RTX 4090 | 12,000 per GPU |
| 2 | Contact planner added, contact inputs and rewards annealed to predicted contacts | ~1 day 21 h | 2x RTX 4090 | 2,400 per GPU (4,800 total) |
| 3 | Goal-reaching fine-tuning on terrains (dual critic) | ~2 days 6 h | 4x RTX 4090 | 2,100 per GPU (8,400 total) |

About 4 days 19 h of wall time, roughly 22 GPU-days. The paper reports no iteration counts. We run 2,048 envs on one shared 8 GB
RTX 3070, so we have roughly 1/18 of the Stage 1 batch (288k transitions per GPU x 3 vs ours 49k), and our stages differ (see below).

## Pipeline

- Stage 1: tracker follows retargeted reference motion; actor sees contact targets (27-dim = 9 bodies x 3) and a goal command
  but no reference kinematics. Reference kinematics only go to the critic (privileged).
- Stage 2: contact input chosen per env per step between reference and planner-predicted contacts, with linear annealing
  `eta(u)`: 0 until `u_xi`, ramps over `N_ann`, then 1. Reward: reference-contact terms x (1 - eta_rew), planner-contact term x eta_rew.
  Reward transition starts later than the observation transition.
- Stage 3: predicted contacts throughout, reference-contact terms off, planner-contact weight 1.5. Goal-reaching envs added
  with their own critic (lr 1e-3 fixed, 500 warmup iterations excluded from actor loss).
- Contact planner: supervised on rollout data from the tracker, hindsight-labelled contacts (vertical force > 1 N, min segment
  0.2 s, lookahead 1.5 s). Terrain-conditioned; not needed for our flat-floor task.
- Get-up motion data: LAFAN1, retargeted and contact-labelled (Table S1). Terrains include getting up from face-up and face-down.

## Networks

- Actor/critics: MLP 512, 256, 128, ELU. Contact-conditioned tracker input 468 = 375 proprio history (5 steps) + 63 height + 27 contact
  targets + 3 goal. Outputs 23 joints. Reference-following critic 353 inputs, goal-reaching critic 298.

## PPO (Table S6)

- 24 steps/env/iteration, 5 epochs, 8 minibatches/epoch, clip 0.2, value coeff 1.0, max grad norm 1.0, gamma 0.99, lambda 0.95.
- LR 1e-4 initial, KL-adaptive. Target KL 0.02 / 0.01 / 0.01 (stages 1/2/3). Entropy coeff 0.006 / 0.005 / 0.002.
- Advantages normalised per rollout (separately per regime with the dual critic).

## Curricula

- Stage 1 start phase: init 0.9; completion threshold 0.99; after an episode reaches phase 0.99 the init phase goes **down** by
  0.05, otherwise **up** by 0.05; clipped to [0, 0.99]. (Compare with our segment curriculum.)
- Stage 2: uniform sampled start phases.
- Stage 3 terrain curriculum: 10 levels, success-EMA weight 0.2, promote at EMA > 0.5 and horizontal error < 0.5 m, demote at
  1.0 m; vertical goal tolerance 0.1 m; max goal-reaching episode 15 s.
- Goal command: d_xy / max(|d_xy|, r) in body yaw frame, r = 0.3 m (reference following) or 0.5 m (goal reaching); relative heading wrapped
  to [-pi, pi). Reference target sampled uniformly 0.5-1.5 s ahead, capped at clip end.

## Termination / success

- Reference-following success: reaching at least 90% of the clip duration. Goal-reaching: within 0.5 m horizontally and 0.1 m vertically of goal.

## Rewards (Table 3) — see also `getup_env_cfg.py`

Task terms (weights stage 1 / 2 / 3): track_base_pos 3.0, track_base_vel 1.0, track_joint_pos 2.5, track_joint_vel 0.5,
track_contact_label 5.0 -> 5.0(1-eta) -> off, track_contact_pos_base 2.0 -> 2.0(1-eta) -> off, track_contact_pos_global 1.0 -> 1.0(1-eta) -> off,
track_planned_contact 0 -> 1.5 eta -> 1.5. Stage 3 only: move2goal 40, standatgoal 20.
Regularisation: action_rate -0.1, action_rate_2nd -0.05, joint_torque -1e-5, torque_limits -1e-3, dof_pos_limits -10 (cap 30, soft limits),
dof_vel_limits -1 (0.9 of max), contact_acc -0.01 (cap 1e4). Stage 3 style: flat_orientation -10, stumbling -10, slippage -10, ang_vel_xy -0.1.

## What differs in our setup

- Ours runs on flat floor with no planner. Stage 2 is information degradation instead, not planner annealing.
- Scale: 2,048 envs on one shared 3070, vs 12,000 x 3 GPUs in Stage 1.
- Head-contact penalty is ours, not the paper's. standatgoal has no heading term in ours. Our contact groups are 10, the paper's 9.
- Stage 3 in ours has no `track_planned_contact` counterpart.
- Paper's Stage 1 start-phase curriculum is a single scalar moved by 0.05 per episode; ours is per segment.

Source: https://arxiv.org/pdf/2610.31608 (training time: "Training" paragraph; settings: Tables S2-S6).
