# Pioneer humanoid: walking

![Whole-body humanoid walking at 0.5 m/s](walk.gif)

Velocity-commanded walking on flat ground for two robots, with the same policy observations and actions:

- leg-only humanoid (`assets/pioneer_leg_only_humanoid`): 12 leg joints, 32.2 kg;
- whole-body humanoid (`assets/pioneer_whole_body_humanoid`): arms, hands and head, 44.7 kg; the policy drives the 12
  leg joints, the shoulders and elbows swing on the gait clock (`arm_swing.py`) with the fists closed, and the rest of
  the upper body is held rigid.

Masses are the URDFs' estimates. Robot configs: `pioneer_humanoid/leg_only.py` and `whole_body.py` (each URDF re-rooted at the hips with
+X forward; the assets' root is at the soles, -Y forward).

| Task | Robot |
|---|---|
| `Isaac-Locomotion-Flat-PioneerLegOnly-v0` | leg-only humanoid |
| `Isaac-Locomotion-Flat-PioneerWholeBody-v0` | whole-body humanoid, scripted arm swing, fists closed |

Each has a `-Play-v0` variant. In the `simulation_isaac` container, from `$HUMANOID_ROOT`:

```bash
rl-train --task=Isaac-Locomotion-Flat-PioneerLegOnly-v0 --headless          # ~1 h for 3000 iterations
rl-play --task=Isaac-Locomotion-Flat-PioneerLegOnly-Play-v0 --num_envs 1 --video --checkpoint <run>/model_<n>.pt
# PLAY_COMMAND="vx,vy,wz" (default "0.5,0,0") or PLAY_COMMAND=random (a new command every 3 s)
```

Trained policies (in `models/`):

```bash
rl-play --task=Isaac-Locomotion-Flat-PioneerLegOnly-Play-v0 --num_envs 1 --video --checkpoint models/pioneer_leg_only_flat/model_2999.pt
rl-play --task=Isaac-Locomotion-Flat-PioneerWholeBody-Play-v0 --num_envs 1 --video --checkpoint models/pioneer_whole_body_flat/model_2299.pt
```

A whole-body run can start from a leg-only checkpoint (same observations and actions): `--resume True --load_run <run> --checkpoint <ckpt>`.

## Rewards

The reward is the weighted sum of these terms, every 20 ms step (`flat_env_cfg.py`; gait terms in `gait.py`).

| Category | Term | Weight | What |
|---|---|---|---|
| Task | `track_lin_vel_xy_exp` | 1.0 | exp(-error² / 0.25) of the commanded x-y velocity (yaw frame) |
| | `track_ang_vel_z_exp` | 0.5 | exp(-error² / 0.25) of the commanded yaw rate |
| | `alive` | 0.15 | per step not fallen |
| Gait | `contact` | 0.18 | feet (0-2) whose ground contact matches the clock: stance for the first 55% of each leg's 1 s cycle, legs half a cycle apart |
| | `feet_swing_height` | -20 | squared error of each airborne sole from 10 cm |
| | `contact_no_vel` | -0.2 | squared velocity of planted feet (slip) |
| | `stance_knee` | -1.0 | squared distance of a stance knee from -0.15 rad (near-straight supporting leg) |
| | `feet_flat` | -2.0 | squared tilt of planted feet (land on the sole, not its edge) |
| | `feet_too_close` | -40 | squared amount the feet come closer than 0.2 m sideways or cross |
| Posture | `base_height` | -10 | squared error of base height from 0.835 m |
| | `flat_orientation_l2` | -1.0 | squared base tilt |
| | `hip_pos` | -1.0 | squared hip roll and yaw angles |
| Smoothness | `lin_vel_z_l2` | -2.0 | squared base vertical velocity |
| | `ang_vel_xy_l2` | -0.05 | squared base roll and pitch rates |
| | `dof_vel` | -1e-3 | squared joint velocities |
| | `dof_acc_l2` | -2.5e-7 | squared hip and knee accelerations |
| | `dof_torques_l2` | -2e-6 | squared hip and knee torques |
| | `action_rate_l2` | -0.02 | squared change of the action |
| Limits | `dof_pos_limits` | -5.0 | joint angles beyond 90% of their range |
| | `termination_penalty` | -200 | episode ends by a fall (base touches the ground) |

Randomised for transfer: friction 0.3-1.2, base mass -1 to +3 kg, base centre of mass ±3 cm, motor stiffness and damping
×0.7-1.3, joint armature ×0.8-1.25 (whole-body ×0.5-2), pushes up to 0.8 m/s every 5-10 s, start pose ±0.1 rad.
PPO trains every batch also on its left-right mirror image (`symmetry.py`), for an even gait.

## Sim2sim in MuJoCo

![Whole-body humanoid walking at 0.5 m/s in MuJoCo](sim2sim.gif)

`sim2sim_mujoco.py` runs a checkpoint on the same robot in MuJoCo: same URDF, gains, torque limits, observation and arm
swing, no Isaac Lab needed (Python with `mujoco`, `torch`, `numpy`; `imageio` for `--video`). From the repo root:

```bash
python src/simulation/humanoid_rl_tasks/humanoid_rl_tasks/locomotion/config/pioneer/sim2sim_mujoco.py \
    models/pioneer_whole_body_flat/model_2299.pt --whole_body --vx 0.5 --video walk.mp4
# leg-only: models/pioneer_leg_only_flat/model_2999.pt without --whole_body
# --vy, --wz: other commands; --seed N: a perturbed start; --push 0.5: a random shove every 3 s
```

It prints the distance and mean speed, or the time of a fall. Both trained policies, 10 s each (mean forward speed):

| Command | leg-only | whole-body |
|---|---|---|
| 0.3 m/s | 0.29 | 0.29 |
| 0.5 m/s | 0.45 | 0.47 |
| 0.8 m/s | 0.71 | 0.76 |
| 0.3 m/s + turn 0.6 rad/s | 0.30 | 0.29 |
| sideways 0.3 m/s | 0.09 lateral | 0.20 lateral |

No falls, also with `--seed 0..4 --push 0.5` for 20 s at 0.5 m/s.

The leg-only robot has its motors' real rotor inertia, friction and top speed (`pioneer_humanoid/leg_motors.py`, from the
datasheets and the CAD's ankle pushrods), in Isaac Lab and here. Its policies in `models/` were trained before that, with
armature 0.01 and no friction: they still walk on flat ground in MuJoCo (sideways at half the speed), but have not been re-run
in Isaac Lab and should be retrained before the real robot. The whole-body robot keeps the old values until its policies are
retrained. Not modelled: the pushrods' shorter ankle range (about 27 deg toes down; the URDF allows 50).

## Running (recipe, not a registered task)

The whole-body flat task runs with these changes, fine-tuned ~2000 iterations from the walking policy:

| Setting | Walk | Run |
|---|---|---|
| `gait.py` `PERIOD` / `STANCE` / `SWING_HEIGHT` | 1.0 s / 0.55 / 0.10 m | 0.6 s / 0.35 / 0.12 m (both feet off the ground between steps) |
| commands `lin_vel_x` / `lin_vel_y` / `rel_standing_envs` | 0-1.0 / +-0.5 / default | 0.6-1.8 / +-0.3 / 0 |
| `arm_swing` amplitude / full_speed / elbow_bend | 0.35 / 0.8 / 0.3 | 0.6 / 1.6 / 1.2 |
| `track_lin_vel_xy_exp` weight | 1.0 | 1.5 |
| `stance_knee` weight | -1.0 | -0.3 |
| `base_height` target | 0.835 m | 0.80 m |

Result in Isaac Lab: 1.20 / 1.48 / 1.78 m/s at 1.2 / 1.5 / 1.8 m/s commands, no falls; hip and knee at their 3.67 rad/s
limit 40-47% of the time, so check the real motors before trying it on the robot. Trained with the 65 deg knee range.

## Uneven ground

`rough_env_cfg.py`, the flat recipe on generated terrain with a terrain curriculum, tracking weighted up (1.5, std 0.35)
and the swing height measured from the lower foot instead of z = 0:

| Task | Terrain | Observation | Trained policy |
|---|---|---|---|
| `Isaac-Locomotion-RoughBlind-PioneerLegOnly-v0` | mild: bumps, 2-8 cm boxes, gentle slopes, 3-8 cm steps | the flat task's (blind) | `models/pioneer_leg_only_rough_blind/model_3999.pt` |
| `Isaac-Locomotion-RoughPerceptive-PioneerLegOnly-v0` | Isaac Lab's rough course: stairs up to 23 cm | + 1.6 x 1.0 m height scan (187 rays) | `models/pioneer_leg_only_rough_perceptive/model_3500.pt` |

The blind policy needs no terrain sensor, so it runs on the robot as it is, and `sim2sim_mujoco.py` runs it unchanged
(flat MuJoCo: 0.23 / 0.47 / 0.76 m/s at 0.3 / 0.5 / 0.8, no falls in 5 pushed 20 s runs).

Stairs, 1000 robots per policy, 0.5 m/s for 20 s, started in a stair pit (up) or on a pyramid (down); share past the
last step:

| Step height | blind: up | blind: down | perceptive: up | perceptive: down |
|---|---|---|---|---|
| 4-7 cm | 100% | 100% | | |
| 8-10 cm | | | 11% | 100% |
| 10-20 cm | | | 0% | 98-100% |

The perceptive policy walks down stairs but does not climb above ~10 cm. Both were trained with a 65 deg knee range;
the numbers above are with the current URDF (140 deg).

`Isaac-Locomotion-RoughFoothold-PioneerLegOnly-v0` (`foothold_env_cfg.py`, `foothold.py`, `foot_pred/`) is the
perceptive task with foothold-conditioned perception: instead of the whole height map the policy sees a 7 x 7 height
patch (5 cm cells) around each of the two footholds a small predictor expects next; the predictor is refit every 500
iterations. Trained policy: `models/pioneer_leg_only_rough_foothold/model_3999.pt` (with its foot predictor
`foot_model_3505.pt`, started from the blind policy). Same stair test: 8-9% up at 8-13 cm, 0-1% above, 96-100% down.

Height scan vs foothold from the same start (the blind policy), 5000 iterations each on a stair-heavy course (45% stair
pits, not included here), same stair test, best checkpoint of each, share out of the pit:

| Step height | height scan | foothold |
|---|---|---|
| 8-10 cm | 28% | 51% |
| 10-13 cm | 9% | 38% |
| 13-15 cm | 3% | 19% |

Foothold climbs better. Climbing steps above ~10 cm still needs work.

![Whole-body humanoid with foothold perception on the demo course, 4x speed; dots: the height patches it sees](foothold.gif)

`Isaac-Locomotion-RoughFoothold-PioneerWholeBody-v0` is the foothold task on the whole-body humanoid with the flat
task's arm swing; the policy still sees and drives only the 12 leg joints. Trained policy:
`models/pioneer_whole_body_rough_foothold/model_4500.pt`, fine-tuned 500 iterations from the leg-only foothold policy
(same foot predictor). Stair test: 16% up at 8-10 cm, 3% at 10-13 cm, 0% above, 98-100% down.
`Isaac-Locomotion-RoughFoothold-PioneerWholeBody-Demo-v0` walks one robot through one tile of each obstacle in a row
(`DEMO_DIFFICULTY`, default 0.1 = 7 cm stairs; `DEMO_SPEED`, default 0.5 m/s); at the defaults it crosses all six (42 m)
without falling.
In the foothold Play and Demo tasks, `SHOW_FOOTHOLDS=1` draws the height patches the policy sees and its predicted
footholds.

## Policy interface (for deployment)

### Rough-specialist preset

`Isaac-Locomotion-RoughSpecialist-PioneerWholeBody-v0` (and `-Play-v0`) is a
separate, unassisted non-stair training preset in `rough_specialist_env_cfg.py`.
It preserves the reference full-body robot, rewards, 152-input actor / 845-input
critic, twelve leg actions, scripted arm swing and foothold predictor interface.
The published `RoughFoothold` tasks are unchanged.

The terrain mix is 20% flat, 30% random rough, 25% boxes and 12.5% each uphill/
downhill slopes, starting at curriculum level zero. Generator parameters are
1–5 cm rough-height samples, 2–8 cm box offsets and slope grade 0–0.20
(approximately 11.3° nominal maximum); these are not validated terrain limits.
The PPO experiment is `pioneer_whole_body_rough_specialist`, with a default
1,500-update probe budget. Pioneer Generalist v1 is supplied for playback and fine-tuning.

Predictor outputs default to a unique per-config directory under that experiment.
For a warm start, explicitly set both the PPO checkpoint and `env.load_run_dir`
to the matching predictor source. Keep `env.log_dir` unique per run. PLAY freezes
predictor training and loads the matching predictor beside the selected checkpoint.
A fresh predictor still follows the existing 500-update bootstrap/refit schedule.

Inside the provided Isaac Docker container, from the repository root:

```bash
# Fresh training; this does not resume the published policy/predictor.
rl-train --task=Isaac-Locomotion-RoughSpecialist-PioneerWholeBody-v0 \
  --headless --num_envs 1024 --max_iterations 1500 --run_name rough_probe

# Play the bundled Pioneer Generalist v1 checkpoint and its frozen predictor.
rl-play --task=Isaac-Locomotion-RoughSpecialist-PioneerWholeBody-Play-v0 \
  --checkpoint models/pioneer_generalist_v1/model_pioneer_generalist_v1.pt \
  --num_envs 1 --real-time
```

Windowed playback requires a working Isaac graphics/display setup; successful
headless training does not establish WSL GUI support.

For a newly trained checkpoint, find its predictor directory in the **top-level
`log_dir`** of that run's `params/env.yaml` (not the scene's `log_dir`). Copy the
chosen matching `foot_model_N.pt` beside the PPO checkpoint, then supply that
checkpoint's path to `rl-play --checkpoint`. Keep only the intended predictor
in that directory: the loader selects the highest numbered foot model, and PPO
and predictor iteration numbers need not match. Confirm the expected `[FPM]
loading ...` path in the console; a missing predictor can fall back to bootstrap
footholds. Do not assume that seeing the robot walk proves the predictor loaded.
Pair files using the chosen checkpoint's training/load record, not merely the
newest predictor. Warm starts without refitting may still use `load_run_dir`;
fresh checkpoints before the first refit have no learned predictor yet.

Local validation used a 200-update weight warm-start with a frozen matched
predictor, followed by 500 playback steps. It verified setup/optimization health,
not convergence or improved gait; it was not the fresh-training command above.

#### Simulation reference: Pioneer Generalist v1

Pioneer Generalist v1 is the evaluated checkpoint called `guarded240` in the
benchmark logs. It uses a guarded actor update after 240 updates of downhill
practice and runs as one policy with the frozen `foot_model_3505.pt`, without
heading feedback. Both files are in `models/pioneer_generalist_v1/`. The checkpoint
contains the evaluated model weights and a fresh Adam optimizer, so it can start
a new fine-tuning run at iteration zero. It does not resume an earlier optimizer
history, and the fresh-training command above does not reproduce these weights.

In the team Isaac container, the policy had no falls in 480 matched first attempts
across flat, bumps, boxes, uphill and downhill. Compared with the earlier `6046`
checkpoint, it completed more straight rough routes (44/128 vs. 32/128) and more
clean downhill turns (44/64 vs. 27/64), but fewer clean box turns (22/64 vs. 28/64).
These are 30-second trials at a 0.5 m/s forward command. A separate 60-second
test at 14% uphill grade found 0/32 on-route completions despite no falls. This is
a simulation reference, not a claim of stair capability or hardware readiness.

#### Fine-tune Pioneer Generalist v1

From the repository root in the Isaac container, seed the experiment's run
directory and point the new run at the bundled predictor. The two overrides keep
that predictor active and frozen while PPO updates the policy.

```bash
seed_dir="$PWD/outputs/rl/pioneer_whole_body_rough_specialist/0000_pioneer_generalist_v1"
mkdir -p "$seed_dir"
cp models/pioneer_generalist_v1/model_pioneer_generalist_v1.pt "$seed_dir/"

rl-train --task=Isaac-Locomotion-RoughSpecialist-PioneerWholeBody-v0 \
  --headless --num_envs 1024 --max_iterations 200 --run_name generalist_v1_tune \
  --resume True --load_run '^0000_pioneer_generalist_v1$' \
  --checkpoint '^model_pioneer_generalist_v1[.]pt$' \
  env.load_run_dir="$PWD/models/pioneer_generalist_v1" \
  ++env.observations.policy.foothold_scan.params.train_fpm=false \
  ++env.observations.critic.foothold_scan.params.train_fpm=false
```

To play a new checkpoint later, copy `foot_model_3505.pt` beside it so playback
uses the same predictor.

### Flat/blind reference interface

The following 50-input layout applies to the flat/blind policies. Foothold
policies add 102 predicted-location/patch inputs to the actor (152 total), and
their critic also receives the full scan (845 total). The leg action mapping is
the same.

50 Hz. Observation (50): base linear velocity of the base's centre of mass and angular velocity, both in the base frame
(3 + 3), projected gravity (3), command vx, vy, wz (3), joint positions minus default (12), joint velocities (12), last
action (12), gait clock sin, cos of 2π·(t mod 1 s) (2). Action (12): joint target = default + 0.25 · action. Joint order:
`Hip_F_L Hip_F_R Hip_A_L Hip_A_R Hip_R_L Hip_R_R Knee_L Knee_R Ankle_P_L Ankle_P_R Ankle_R_L Ankle_R_R`. Default pose:
Hip_F 0.25, Knee -0.5, Ankle_P -0.25 rad, the rest 0. PD gains: Hip_F/Knee 200, Hip_A/Hip_R 150, ankles 40; damping 5
(ankles 2).

## Notes

- Sideways walking is slow (~0.2 m/s for 0.3): the hip can swing a leg only 10° inward.
- `gait.py` zeroes non-finite rewards (a rare PhysX glitch otherwise turned training into NaNs at a random iteration) and
  `physics_blowup` resets such robots.
