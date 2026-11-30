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
- **Baseline (no policy)**: stiff PD chasing the reference joints (`replay_motion.py --physics`, since removed):
  joints within 2 deg, but the body leaves the reference within 1-2 s of every fall or rise (root error 1-3 m).

## Phase 0: is the robot strong enough? (before any training)

One-off checks, run once; the scripts are not kept (they're in this branch's history: `phase0_feasibility.py`,
`joint_sweep.py`, `run_phase0.sh`, before the PR cleanup).

- **Static holds**: 13 key get-up poses (crouch, prone on forearms, knee / full push-up, all fours, kneeling, half
  kneel, lunge, deep squats, long sit, sitting on the hands) dropped onto the floor and held by stiff PD, peak torque
  reported as a multiple of the URDF limit, at 1x / 2x / 10x torque, with the URDF hips and with them unlocked.
  - At the URDF torque (1x) the **wrists saturate in every hand-supported pose** (push-ups, all fours, long sit,
    sitting on the hands fail). Everything else held.
  - Uncapped (10x), hand-supported poses need the wrists at **2.4-5.7x** the URDF limit (worst: sitting with the hands
    behind, a lunge on one hand, all fours with a foot forward). Apart from the wrists the worst demand is ~2x (ankle
    pitch in a half kneel, shoulder in a lunge); most joints stay under 0.5x.
  - Hence the settings: 2x URDF torque everywhere, **wrists 15 Nm**.
- **Open-loop get-up sequences** (keyframes played without feedback) failed in every condition. Not evidence of
  infeasibility: nothing balances them.
- **Joint sweep** (fixed base, every joint through its range): every limit made it through the URDF import as edited
  (hips unlocked: Hip_F -35..140, Hip_A -30..60, Hip_R +-90). It showed the elbow at -125..+90 (the asset URDF's +90 is a
  mistake: it bends the wrong way); `pioneer_humanoid.getup_urdf` sets it to -125..0. The asset URDF itself is unchanged.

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
walks all 8 levels, trains. (Never used in the end, see "Stage 2: skipped"; removed from the code before the PR, it's in the branch history.)

## probe1 -> probe3: matching the paper

probe1 plateaued at a mean start phase ~0.72 (it 600-838, ~55% tracking lost). probe2 (looser tracking-lost
termination, 1.0 m / 1.6 rad) never ran (a `--resume` argument error) and was superseded. Before probe3 everything was
matched to the paper's formulas and settings (commit "match the ACP paper's formulas and settings"): contact_acc,
dof_vel_limits, stumbling, per-env action_rate_2nd history, slippage contact time, full move2goal / standatgoal,
actions 0.25 x offsets around a standing default pose, soft limits 0.9, full Table S2 randomisation in every stage
(incl. 0-20 ms actuation delay, joint zero bias, odometry delay / drift), goal lookahead 0.5-1.5 s. The action scale and
default pose changed, so probe3 trained from scratch. probe3 (2048 envs, 3000 it): start phase 0.91 -> 0.66, 8% of
segments learned from the start, 53% tracking lost at the end; still slowly improving.

## The data was the problem: 10 s windows -> individual get-ups

The 177 segments were fixed 10 s windows of six 100-170 s takes, cut with no regard for where a get-up starts or ends:
every one held a run, a stumble or a fall at 2-4 m/s (the hardest part to track, and not what we want).
`tools/retarget/cut_getups.py` cuts each get-up out instead: from 0.3 s after the actor has landed and slowed down, to
0.5-1.5 s after the base is back above 0.78 m (earlier if the actor walks off), then 1 s of the last pose held still
(zero velocities: the reference says "stand here"). 84 get-ups, 3.6-12 s (mean 7.8 s, 651 s in all) in
`outputs/fall_recovery/motions/lafan1_getups` (the default motion dir now). One segment per get-up (segment_s 12.5,
episodes 13 s). `tools/fall_recovery/replay_getups.py` shows ten at once with start / end markers.

## probe4-7: stage 1 on the get-ups (resumed from probe3)

4096 envs (~6 GB of the shared 8 GB, ~22k steps/s), checkpoints every 500. probe5/6 were restarts (save interval);
probe7 doubled the PPO epochs 5 -> 10 at it 13000 (the update is ~7% of an iteration; no harm, no clear gain).

| it | reward | ep len | tracking lost | joint err | segments from the start | stuck at the end |
|---|---|---|---|---|---|---|
| 3090 (probe4) | 3.3 | 70 | 55% | 0.35 | - | - |
| 5171 | 8.3 | 106 | 49% | 0.32 | 21% | 15% |
| 12421 (probe6) | 19.8 | 176 | 38% | 0.33 | 37% | 9% |
| 21796 (probe7) | 24.3 | 209 | 32% | 0.27 | 47% | 7% |
| 34083 | 24.3 | 197 | 30% | 0.26 | 48% | 4% |

Near a plateau from ~20k (+1 reward per 3000 it). `tools/fall_recovery/eval_getups.py` on probe7 `model_34000.pt`, every
get-up from its first frame, 5 episodes each, no noise: 44.8% mean success, all-or-nothing per get-up: 35 always, 45
never. The failures are concentrated in some takes (subject 4: 11 of 14, subject 5: 15 of 25; subject 3 2 of 8) and in
the long get-ups (16 lose tracking in the first quarter): hard, fast or long motions, not shown to be broken retargets.
Judged good enough as a prior for stage 3.

## Stage 2 (information degradation): skipped

Resumed from probe7 34000 (stage2): reward fell 24 -> ~9 within 250 it while the noise rose 0.28 -> 0.41 (optimizer
restart; lr not logged), and the level gate (mean start phase <= 0.3) can't open while half the get-ups can't be done
from their start (the mean sits ~0.5). Went straight to stage 3 instead. The Degrade task and its information levels were later removed.

## Stage 3: getting up from arbitrary falls

`Isaac-Getup-Recover-PioneerHumanoid-v0`: 75% fall episodes (fall pool `make_fall_pool.py`, 3946 settled states, plus
low reference frames; easy / medium / hard classes unlocking at 60% success), 25% tracking episodes at the stage-1
information level (so they stay a solvable, familiar part of the mix). Fall episodes: no reference, the paper's
goal-reaching goal (where it fell), move2goal 40, standatgoal 20, style terms, reference-contact terms off.

**stage3 / 3b / 3c: zero contact targets in fall episodes -> a jerky policy.** 3b (from probe7 34000) reached easy 98%,
medium 87%, hard ~30% by it 38.8k, but the videos showed violent jerking. Logged: action_rate 8x, action_rate_2nd ~8x,
contact_acc 4x, torque 3x the tracker's, noise 0.28 -> 0.6. Causes: (1) the task reward (~450 / episode vs ~25 tracking)
made the paper's regularisation weights ~1% of the return; (2) the critic met a new reward scale (value loss 20-30) while
the actor was already being updated (the paper's warmup, which freezes the actor 500 it for its new critic, was missing);
(3) zero contact targets are far outside what the tracker was trained on. Those checkpoints are dropped.

**stage3d (the fix): warm-started from probe7 34000.**
- Fall episodes get contact targets from a *retrieval planner* (`RecoverCommand._retrieve`): the reference frame
  nearest the robot's state (joint angles, gravity in the base frame x2, base height x2) over all 32622 frames, and that
  frame's contact targets relative to its own base; re-retrieved every 5 steps per env, following the clip unless a
  frame is >20% closer. Proprioception only (deployable); nothing of the reference's time or place reaches the policy.
  Not the paper's (learned, terrain-conditioned) planner.
- Critic warmup (`train.py --critic_warmup 500`, critic lr 1e-3, actor frozen), noise cap (`--max_noise_std 0.35`).
- Stage-3 regularisation x5 (action_rate -0.5, action_rate_2nd -0.25, contact_acc -0.05, joint_torque -5e-5) and the
  paper's stage-3 PPO (5 epochs, KL 0.01, entropy 0.002: `GetupRecoverPPORunnerCfg`).

| it | reward | noise | value loss | easy | medium | hard |
|---|---|---|---|---|---|---|
| 8 | 42 | 0.28 | 23 | 23% | - | - |
| 3000 | 431 | 0.23 | 3.6 | | | |
| 5860 | 500 | 0.19 | 2.9 | 100% | 100% | 100% |

`record_recover.py` on `model_5500.pt` (deterministic, no observation noise, four cameras): 15 of 15 takes stood and
stayed up (face up 1.3-1.4 s, face down 1.5-1.6 s, side 1.4-3.4 s, medium 1.5-2.4 s). `knockdown_viewer.py`: shoved at
2.5-3.5 m/s after every 2 s standing, it got up again every time (~1.5-4 s after landing). retrieve_dist grew 1.1 -> 1.9
(the robot's states drift from the reference frames); not hurting yet.

## Torque limits from measured use

`measure_torque.py` on stage3d `model_5500.pt` (512 envs x 30 s of falls, deterministic): each group's applied torque
stays far under the old caps except for impact spikes (99.9th percentile: hip/knee 157 of 444 Nm, hip_abd 109 of 240,
hip_rot 101 of 120, ankle 63 of 120, waist 86 of 120, neck 6 of 10, shoulder 50 of 106; upper_arm 44 of 44 and wrist 12
of 15). New caps (getup_urdf.GROUPS) = p99.9 + ~25%: hip/knee 200, hip_abd 130, hip_rot 120, ankle 80, waist 100,
neck 8, shoulder 60, upper_arm 44, wrist 15. Hip/knee, hip_abd and shoulder are now at or under the URDF.

stage3_lowtorque: warm-started from stage3d 5500 at the new caps (critic warmup 100, noise cap 0.35), 1500 it: easy
100%, medium 99.97%, hard 100%, reward ~510 (as before), action_rate / contact_acc unchanged. Re-measured: every group
under its cap 99.9% of the time, at the cap < 0.1%. Recorded (`model_1500.pt`, deterministic): 15 of 15 takes end
standing (0.82-0.84 m), standing after 0.0-2.8 s; two dip below 0.7 m once after first reaching it.

## Open

- Real-hardware transfer: not started (goes through the real-hardware-safety process). The sim robot still has
  unlimited joint speed, 15 Nm wrists and some groups above their URDF torque (see above).
- The viewer runs ~0.4x real time with one robot (Isaac Lab per-step overhead on the shared desktop).
- Clean the failing get-ups, or a learned planner, if stage 3 needs better contact targets.
