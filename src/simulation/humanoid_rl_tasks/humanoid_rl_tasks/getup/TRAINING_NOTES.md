# Get-up tracking (ACP stage 1): training notes

Running log: what was tried, the numbers, what it means. Newest at the bottom.

## Setup (as of probe1)

- **Data**: 6 LAFAN1 `fallAndGetUp*` clips (15.6 min), retargeted with GMR (`tools/retarget/gmr_pioneer.py`: Pioneer
  model from `pioneer_humanoid.getup_urdf`, G1 LAFAN1 IK config remapped, floor limit in the IK), post-processed to
  50 Hz with contacts (`tools/retarget/postprocess.py`). Cut into 177 segments of 10 s (stride 5 s).
- **Robot**: whole-body Pioneer, 29 DoF (fingers a fixed fist), hips unlocked (Hip_F -35..140 deg), elbow -125..0,
  2x URDF torque, wrists 15 Nm, joint speeds unlimited, training PD gains (`pioneer_humanoid.getup.TRAIN_GAINS`).
- **Task**: `Isaac-Getup-Track-PioneerHumanoid-v0`. Actor 508 (5-step proprio history 465, 10 contact targets 30 +
  flags 10, goal 3); critic 250 (privileged reference). Actions: absolute joint targets, 0.5 rad/unit around zero.
  Rewards: paper Table 3 stage 1. Terminations: segment end (time-out), root > 0.75 m or > 1.2 rad off the reference.
  Curriculum: backward state initialization per segment (0.9 start, +-0.05).
- **PPO**: paper Table S6 stage 1 (lr 1e-4 adaptive KL 0.02, entropy 0.006, 24 steps, 5 epochs, 8 minibatches).
- **Baseline (no policy)**: stiff PD chasing the reference joints (`tools/fall_recovery/replay_motion.py --physics`):
  joints within 2 deg, but the body leaves the reference within 1-2 s of every fall or rise (root error 1-3 m).

## probe1: 2048 envs, 1500 iterations (fresh)

Hypothesis: the contact-conditioned tracker learns at all (init phase falls from 0.9, episodes lengthen, tracking-lost
share drops, root error drops).

| it | reward | ep len | init phase | lost | seg end | joint err (rad) | noise |
|---|---|---|---|---|---|---|---|
| 0 | -3.6 | 17 | 0.91 | 19% | 3% | 0.52 | 1.00 |
| 240 | 2.3 | 46 | 0.83 | 59% | 42% | 0.42 | 0.51 |
| 435 | 3.9 | 63 | 0.74 | 56% | 45% | 0.39 | 0.46 |

Learning: reward / episode length climbing, the per-segment curriculum started moving back (0.83 -> 0.74) around
it 400. Joint error still large (it never sees the reference joints; the body follows first). Checkpoints went to the
main checkout's outputs/rl/pioneer_getup_track/2026-11-26_22-17-34*/ (the container's HUMANOID_ROOT; train_getup.sh
now sets it to the worktree).

## After stage 1: getting to arbitrary falls (decided, not built)

Goal: stand up from any fallen state on flat ground, from proprioception. Stage 1's tracker needs the reference (contact
targets, goal) and only starts on reference states. Dropping the targets per episode with a ramped probability is NOT a
bridge: a target-free episode is the full from-scratch problem however often it's sampled (the ramp changes how often,
not how hard). The paper's per-step planner/reference switch works for them because both inputs carry information.
Plan instead:
1. zero-target evaluation of a stage-1 checkpoint: how often it still gets up with the targets zeroed (sizes the gap).
2. distill (DAgger) a target-free student from the stage-1 teacher on reference episodes: per-step supervision, no
   exploration gap. Add a "reference present" input bit wherever targets can be absent.
3. RL fine-tune from a pool of simulated falls (pushes / limp / random actions, settled), with a start curriculum easy ->
   hard (kneeling / sitting -> flat / side / tangled), the paper's get-up reward (upward progress, then stand-at-goal),
   no early termination on falls, some reference-tracking envs kept.
No planner (flat floor only: proprioception determines the contact plan; the planner matters on terrain).

**Update: degrade the information instead (built, first choice; distillation is the fallback).** The least code
(environment only, no runner changes; the paper's stage 2 needs a custom runner, replay buffer, hindsight labels).
`Isaac-Getup-Degrade-PioneerHumanoid-v0` = stage 1 + `MotionCommandCfg.degrade`: a ladder of information levels
(contact-target horizon 1.5 -> 1.0 -> 0.5 -> 0.2 -> 0 s = current contacts only; goal lookahead shrinking with it, then
zero = "stay here"; then current contacts dropped 50%, then 100% = proprioception only). Each target-free-ish step is
easier than the last, not just rarer; the end of the horizon ladder (current contacts) is nearly redundant with
proprioception, so the final drop is small. Gate: the mean per-segment start phase (stage 1's curriculum holds success
near 50% by design, so success rate says nothing; how early episodes can start does), advance at <= 0.3; a too-hard
level pushes the start phases back up by itself. 20% of episodes at a random lower level. Same observation layout as
stage 1 (no extra "reference present" bit, so it resumes from a stage-1 checkpoint). Smoke-tested (gate forced open):
walks all 8 levels, trains.
