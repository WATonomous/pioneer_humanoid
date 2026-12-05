# Fall recovery: training notes

Get-up from arbitrary falls on flat ground, in sim, after the ACP paper (arXiv 2610.31608, contact-conditioned tracking).
The paper trains stage 1 for ~1 day on 3x RTX 4090 (36k envs); we ran 4,096 envs on one 8 GB RTX 3070.

## Robot

Whole-body Pioneer, 29 DoF (fingers fixed), hips widened (Hip_F -35..140, Hip_A -30..60, Hip_R +-90 deg), elbow -125..0
(the asset URDF's +90 bends it backwards). Motors from CubeMars' product pages (`getup_urdf.MOTORS`), no-load speeds at
41 V, each with a straight torque-speed line:

| group | motor | peak (Nm) | no-load (rad/s) |
|---|---|---|---|
| hip pitch, knee | AKH70-48 | 222 | 3.1 |
| hip abduction and yaw, waist | AK80-64 | 120 | 5.4 |
| ankle | AK60-39 | 72 | 8.8 |
| shoulder pitch and roll | AK10-9 | 53 | 29 |
| upper-arm yaw, elbow, forearm roll | AK80-9 | 22 | 48 |
| wrist (assumed) | AK45-10 | 7 | 16 |
| neck (none chosen) | - | 5 | 6 |

## Data

Six LAFAN1 `fallAndGetUp` takes (CC BY-NC-ND, not in git), retargeted with GMR plus an IK floor limit, 50 Hz, contact
labels for 10 body groups, cut into 84 get-ups (landing to standing, then 1 s held still). Training on fixed 10 s windows
of the long takes (runs, stumbles and falls included) plateaued early.

### Regenerating the motion clips and fall pool

Both are needed to run or train get-up and are not in git. From the repo root; `gmr` is the python of an environment with
[GMR](https://github.com/YanjieZe/GMR) installed (used at commit 25f56db), `M=outputs/fall_recovery/motions`:

```
python -I tools/retarget/fetch_lafan1.py $M/bvh fallAndGetUp            # download the takes
gmr tools/retarget/gmr_pioneer.py $M/bvh $M/lafan1_getup -j 6           # retarget (CPU)
gmr tools/retarget/postprocess.py $M/lafan1_getup $M/lafan1_getup_ref   # floor, 50 Hz, contacts
gmr tools/retarget/cut_getups.py                                        # the 84 get-ups, in $M/lafan1_getups
isaaclab.sh -p tools/fall_recovery/make_fall_pool.py --headless --device cpu --num_envs 256 --rounds 20
```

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

## Real motors and safety margins

The runs above had looser torque limits and no speed limit. The real motors came in by fine-tuning stage 3:

- the policy only gets 80% of peak torque and 85% of no-load speed, with penalties above 60% and 70%;
- randomised motor strength (0.85-1), battery voltage (36-49 V), joint friction, gains, masses, and pushes;
- `neutral_arms` (-3): without it one arm ended folded behind the back;
- `feet_stance` (-40): sideways foot gap kept in 0.18-0.28 m. Unpenalised it was 0.63 m; penalising only a wide gap
  overshot to touching or crossed feet.

Final policy (`models/pioneer_humanoid_getup/model_8398.pt`), `eval_recover.py --torque_scale 0.8 --speed_scale 0.85`, 1536 falls with
randomisation and pushes:

- got up 99.7% (easy 100, medium 99.4, hard 99.8), median 2.6 s;
- standing: foot gap mean 0.23 m (p10-p90 0.18-0.28), none crossed; every arm joint within 20 deg of neutral;
- 99th percentile of use, share of the motor's full rating: torque at most 68%; speed 99% at hip pitch / knee (the
  thinnest margin, with falls back-driving the joints past it at times), at most 71% elsewhere.

## Open

- No ablation of the retrieval planner alone.
- Self-collision is off. The URDF's knee range (to -140 deg) is wider than the documented -65.
- Untested: falls unlike the fall pool, non-flat ground, hardware (goes through the real-hardware-safety process).
