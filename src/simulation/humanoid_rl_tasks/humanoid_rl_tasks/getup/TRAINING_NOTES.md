# Fall recovery: training notes

Get-up from arbitrary falls on flat ground, in sim, after the ACP paper (arXiv 2610.31608, contact-conditioned tracking).
The paper trains stage 1 for ~1 day on 3x RTX 4090 (36k envs); we ran 4,096 envs on one 8 GB RTX 3070.

## Robot

Whole-body Pioneer, 29 DoF (fingers fixed), hips widened (Hip_F -35..140, Hip_A -30..60, Hip_R +-90 deg), elbow -125..0
(the asset URDF's +90 bends it backwards), joint speed unlimited. Torque limits per group (`getup_urdf.SIM_MOTOR_GROUPS`), set from
`measure_torque.py` (99.9th percentile of the applied torque over 512 envs x 30 s of falls, plus ~25%):

| group | URDF (Nm) | needed (Nm) | sim limit (Nm) |
|---|---|---|---|
| hip_knee | 222 | 153 | 200 |
| hip_abd | 120 | 106 | 120 |
| hip_rot | 120 | 96 | 120 |
| ankle | 72 | 64 | 72 |
| waist | 60 | 92 | 100 |
| neck | 5 | 6 | 8 |
| shoulder | 53 | 48 | 60 |
| upper_arm | 22 | 44 (hits the limit) | 44 |
| wrist | 2 | 11 | 15 |

The policy was trained with hip_abd 130 and ankle 80 Nm; both were then capped at the finalized motors' peaks (AK80-64
120, AK60-39 V3.0 72), above what the policy needs.

## Data

Six LAFAN1 `fallAndGetUp` takes (CC BY-NC-ND, not in git), retargeted with GMR plus an IK floor limit, 50 Hz, contact
labels for 10 body groups, cut into 84 get-ups (landing to standing, then 1 s held still). Training on fixed 10 s windows
of the long takes (runs, stumbles and falls included) plateaued early.

## Stage 1: tracking

Actor: proprioception, the reference's contact targets (1.5 s ahead) and a goal; critic: the reference too. The paper's
rewards, domain randomisation (incl. actuation delay and odometry noise) and PPO, a per-segment start-phase curriculum.
~34k iterations. From each get-up's first frame, 35 of 84 always succeed and 45 never do (fast or long ones). Good enough
as a prior.

## Stage 2: skipped

The paper's stage 2 swaps reference contacts for a learned planner's. Our substitute (gradually hiding the reference)
destabilised the tracker, so stage 3 starts directly from stage 1.

## Stage 3: random falls

75% of episodes start from 3,946 simulated falls (easy / medium / hard, unlocked in turn), rewarded for rising and
standing (the paper's move2goal / standatgoal); 25% keep tracking.

- **Retrieval planner for contact targets.** With no contact targets, hard falls stalled at ~30%. Instead each robot
  gets the contact targets of the nearest reference frame (joint angles, gravity in the base frame, base height),
  re-matched every 5 steps. Proprioception only, nothing learned.
- **Smoothness.** The task reward (~450 per episode vs ~25 for tracking) drowned the regularisation and the policy
  went jerky. Fixed with a critic warmup (actor frozen for 500 iterations), regularisation x5, a noise cap of 0.35 and
  the paper's stage-3 PPO settings.

Result at the torque limits above: 100% / 99.97% / 100% success on easy / medium / hard; all 15 recorded takes end
standing within 2.8 s; hit by balls (`knockdown.py`) it gets up every time, ~1.5 s after landing.

## Open

- No ablation of the retrieval planner alone.
- Untested: falls unlike the fall pool, non-flat ground, hardware (goes through the real-hardware-safety process).
