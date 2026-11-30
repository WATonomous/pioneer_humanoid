# Fall recovery: notes

Part 1 is what we built and what we learned training it (summarised; the full log is in the branch history as
`TRAINING_NOTES.md`). Part 2 is the ACP paper (arXiv 2610.31608) as far as it matters here.

# Part 1: our implementation

## Robot (`pioneer_humanoid/getup*.py`)

Whole-body Pioneer, 29 DoF (fingers fixed as a fist), hips widened (Hip_F -35..140, Hip_A -30..60, Hip_R +-90 deg),
elbow -125..0 (the asset URDF's +90 bends it backwards), joint speed unlimited, the walking tasks' PD gains.

Torque limits per motor group (Nm), from measured use (`tools/fall_recovery/measure_torque.py`: the 99.9th percentile
of the applied torque over 512 envs x 30 s of falls, plus ~25%). "p99.9 used" is the final policy at these limits; it
hits a limit < 0.1% of the time. Six groups need more than the URDF allows:

| group | URDF | sim | p99.9 used |
|---|---|---|---|
| hip_knee | 222 | 200 | 153 |
| hip_abd | 120 | 130 | 106 |
| hip_rot | 60 | 120 | 96 |
| ankle | 60 | 80 | 64 |
| waist | 60 | 100 | 92 |
| neck | 5 | 8 | 6 |
| shoulder | 53 | 60 | 48 |
| upper_arm (incl. elbow) | 22 | 44 | 44 (at the cap) |
| wrist | 2 | 15 | 11 |

Before training, static holds of key get-up poses showed the wrists saturating at the URDF torque in every
hand-supported pose (push-ups, all fours, sitting on the hands: 2.4-5.7x the URDF needed), hence 15 Nm.

## Data (`tools/retarget/`)

Six LAFAN1 `fallAndGetUp` takes (CC BY-NC-ND, kept out of git) retargeted with GMR, with an IK floor limit so the
Pioneer's collision boxes stay above the floor; 50 Hz, contact labels for 10 body groups (the paper's 9 plus the torso).
Cut into 84 individual get-ups (`cut_getups.py`): from landing to standing, plus 1 s of the final pose held still.
Training on fixed 10 s windows of the long takes instead (every window a run, stumble or fall) plateaued: cut first.

## Stage 1: tracking (`Isaac-Getup-Track-PioneerHumanoid-v0`)

The paper's stage 1: actor gets proprioception, the reference's contact targets (1.5 s lookahead) and a goal; critic
gets the reference. Paper rewards, Table S2 randomisation (incl. 0-20 ms actuation delay, odometry delay and drift),
actions 0.25 x offsets around a standing pose, per-segment start-phase curriculum. 4096 envs on an 8 GB RTX 3070.

~34k iterations (resumed across data and settings changes). Ended near a plateau: 30% of episodes lose tracking; from
each get-up's first frame, 35 of 84 always succeed and 45 never do (hard, fast or long ones, concentrated in two of the
five actors). Good enough as a prior.

## Stage 2: skipped

The paper's stage 2 replaces reference contacts with a learned planner's. Our substitute (gradually hiding the
reference) destabilised the tracker on restart and its gate couldn't open with half the get-ups unsolved from the start.
Removed.

## Stage 3: random falls (`Isaac-Getup-Recover-PioneerHumanoid-v0`)

75% of episodes start from 3,946 simulated falls (`make_fall_pool.py`: pushed, limp, random motor strength; settled),
easy / medium / hard classes unlocking at 60% success; rewarded with the paper's move2goal / standatgoal, style terms,
reference-contact rewards off. 25% keep tracking the reference with the stage-1 inputs.

What it took:
- **Contact targets from a retrieval planner.** With zero targets the tracker's skill barely transferred (hard falls
  stalled at ~30%). Instead: the reference frame nearest the robot's state (joint angles, gravity in the base frame,
  base height) over all 32,622 frames, its contact targets relative to its own base; re-matched every 5 steps, following
  the matched clip unless another frame is >20% closer. Proprioception only, nothing learned.
- **No jerking.** The first stage-3 runs went violently jerky (action rate 8x, limb impacts 4x the tracker's): the task
  reward (~450 per episode vs ~25 tracking) made the regularisation ~1% of the return, and the critic met the new scale
  while the actor was already updating. Fixed with the paper's critic warmup (`train.py --critic_warmup 500`, actor
  frozen), regularisation x5, a noise cap (`--max_noise_std 0.35`) and the paper's stage-3 PPO settings.

Result (warm-started from stage 1; then 1,500 iterations at the measured torque limits above): 100% / 99.97% / 100%
success on easy / medium / hard in training. Deterministic recordings: 15 of 15 takes end standing, 0.0-2.8 s after the
start. Hit by a 10 kg ball at 9 m/s (`knockdown.py`), it gets up again every time, in ~1-2 s. The retrieved
frames grow less close during training (mean feature distance 1.1 -> 1.9): the policy gets up from states the library
only roughly matches.

Untested: an ablation of the retrieval planner alone (several changes landed together); falls unlike the fall pool;
anything but flat ground; hardware.

## Tools (`tools/fall_recovery/`)

`train_getup.sh` (train / play in the Isaac container), `train_summary.py` (log table), `replay_getups.py` (the cut
get-ups, ten at once), `eval_getups.py` (a tracker's success per get-up), `knockdown.py` (the
recovery policy hit by a ball, in a window or as a four-camera video), `make_fall_pool.py`, `measure_torque.py`.

# Part 2: the ACP paper

Contact-conditioned tracker plus contact planner, three training stages, Isaac Lab, PPO. Notes below are what matters for the
Pioneer get-up work. Section and table names are the paper's (supplementary).

## Training time

| Stage | What | Wall time | Hardware | Parallel envs |
|---|---|---|---|---|
| 1 | Contact-conditioned tracking of reference motions | ~1 day | 3x RTX 4090 | 12,000 per GPU |
| 2 | Contact planner added, contact inputs and rewards annealed to predicted contacts | ~1 day 21 h | 2x RTX 4090 | 2,400 per GPU (4,800 total) |
| 3 | Goal-reaching fine-tuning on terrains (dual critic) | ~2 days 6 h | 4x RTX 4090 | 2,100 per GPU (8,400 total) |

About 4 days 19 h of wall time, roughly 22 GPU-days. The paper reports no iteration counts. We run 4,096 envs on one shared 8 GB
RTX 3070: roughly 1/9 of the Stage 1 batch (288k transitions per GPU x 3 vs ours 98k), and our stages differ (see below).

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

- Flat floor, no learned planner, no stage 2; stage 3 gets contact targets from a retrieval planner (Part 1).
- Scale: 4,096 envs on one shared 3070, vs 12,000 x 3 GPUs in Stage 1.
- Head-contact penalty is ours, not the paper's. standatgoal has no heading term in ours. Our contact groups are 10, the paper's 9.
- Stage 3 in ours has no `track_planned_contact` counterpart.
- Paper's Stage 1 start-phase curriculum is a single scalar moved by 0.05 per episode; ours is per segment.

Source: https://arxiv.org/pdf/2610.31608 (training time: "Training" paragraph; settings: Tables S2-S6).
