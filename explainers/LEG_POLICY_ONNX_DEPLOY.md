# Deploying an existing walking policy to the right leg (issue #626)

How to take a walking policy that is **already trained** and checked into `models/`, turn it into
`policy.onnx`, and run it live on right-leg motors through `joint_command`. No training.

The policy is `models/pioneer_leg_only_flat/model_2999.pt` (task `Isaac-Locomotion-Flat-PioneerLegOnly-v0`).
Each section is one step. Do them in order; don't skip a step because the previous one "looked fine".

---

## Why this checkpoint and not `pioneer_humanoid_flat/model_3900.pt`

| | `pioneer_leg_only_flat/model_2999.pt` | `pioneer_humanoid_flat/model_3900.pt` |
|---|---|---|
| Trained | Nov 2026, on today's leg URDF | Jul 2026, on the old "Wato Humanoid V1" model |
| Training config still in the repo, unchanged | yes (only a URDF comment and an unused reward changed since) | no: that robot config is gone, and its successor changed the ankle defaults |
| Can `play.py` export it today with the right numbers | yes | no: today's config would give the wrong default pose |
| Inputs | 50 (the 48 below + a 2-number gait clock) | 48 |
| What it does with a still body | small actions (about ±1.5) | saturates (actions up to ±9) |

So `model_3900.pt` would need its July config reconstructed by hand, which is exactly the kind of
silent mistake ONNX + `policy_meta.yaml` is meant to avoid.

---

## Step 1: Export `policy.onnx` and `policy_meta.yaml`

**Question:** what exactly does the network take in, and what does each output mean in degrees?

**Why it matters:** the `.onnx` holds only the network. The per-joint action scale, the default pose
and the joint order live in the training config. `play.py` reads them from the running sim and
writes them to `policy_meta.yaml`, so nothing is typed in by hand.

**Needs:** a machine with an NVIDIA GPU and the `simulation_isaac` container
(`docker/simulation/isaac_lab/README.md`; `ACTIVE_MODULES="simulation_isaac"` in `watod-config.local.sh`).

1. Copy the checkpoint into `outputs/` (gitignored). `play.py` writes `exported/` next to the
   checkpoint, and that must not land in `models/`:
   ```bash
   mkdir -p outputs/policy/leg_only_flat
   cp models/pioneer_leg_only_flat/model_2999.pt outputs/policy/leg_only_flat/
   ```
2. Export (inside the container, `./watod -t simulation_isaac`). `PLAY_MAX_STEPS=1` exits right after
   the export instead of playing forever:
   ```bash
   PLAY_MAX_STEPS=1 rl-play --task=Isaac-Locomotion-Flat-PioneerLegOnly-Play-v0 --num_envs 1 --headless \
       --checkpoint outputs/policy/leg_only_flat/model_2999.pt
   ```
   Look for `[INFO] policy meta -> .../exported/policy_meta.yaml` in the output. A `[WARN] no policy_meta.yaml`
   line means the export failed: stop and send me the message.
3. Check the files:
   ```bash
   ls outputs/policy/leg_only_flat/exported/        # policy.onnx  policy.pt  policy_meta.yaml
   cat outputs/policy/leg_only_flat/exported/policy_meta.yaml
   ```
4. If the robot PC is a different machine, copy the whole `exported/` folder to the same path there
   (`outputs/policy/leg_only_flat/exported/` in the repo). In the `joint_command` container it is
   `/outputs/policy/leg_only_flat/exported/`.

**Record:**

| Field in `policy_meta.yaml` | Expected | Yours |
|---|---|---|
| `observation` names, in order | base_lin_vel 3, base_ang_vel 3, projected_gravity 3, velocity_commands 3, joint_pos 12, joint_vel 12, actions 12, gait_clock 2 | |
| `joint_names` | Hip_F_L, Hip_F_R, Hip_A_L, Hip_A_R, Hip_R_L, Hip_R_R, Knee_L, Knee_R, Ankle_P_L, Ankle_P_R, Ankle_R_L, Ankle_R_R | |
| `action_scale` | 0.25 for every joint | |
| `default_joint_pos` (rad) | Hip_F 0.25, Knee -0.5, Ankle_P -0.25, the rest 0 | |
| `stiffness` / `damping` | Hip_F, Knee 200 / 5; Hip_A, Hip_R 150 / 5; ankles 40 / 2 | |

**Reading it:**

| You see | Meaning |
|---|---|
| All rows match | Go on. |
| `joint_names` in another order | Don't go on. The deploy reads the order from this file, but a different order means the config changed since training. |
| Different scale or default pose | The config changed since the checkpoint was trained. Don't deploy; ask. |

---

## Step 2: Rebuild the `joint_command` image (adds onnxruntime)

**Question:** can the robot PC run the network?

1. On the robot PC:
   ```bash
   ./watod build joint_command && ./watod up -d
   ./watod -t joint_command
   python3 -c "import onnxruntime, numpy; print(onnxruntime.__version__, numpy.__version__)"
   ```
2. Expect an onnxruntime version and numpy `1.26.x`. `ModuleNotFoundError` means the container is still
   the old image: recreate it (`./watod down` then `./watod up -d`).

---

## Step 3: Self-test (no ROS, no motors)

**Question:** does the exported file load, is the observation built in the right order, and is it fast
enough for 50 Hz?

In the `joint_command` container:
```bash
python3 /opt/humanoid_scripts/policy_deploy.py \
    --onnx /outputs/policy/leg_only_flat/exported/policy.onnx --self-test
```

**Record:**

| Check | Expected | Yours |
|---|---|---|
| `vx 0.0` and `vx 0.3` lines | `OK` | |
| `inference over 1000 obs` | `OK`, 99% well under 2 ms | |
| row 48 `clock_sin`, row 49 `clock_cos` | +0.000, +1.000 | |
| Last line | `self-test passed` | |

**Reading it:** any `MISMATCH`, `TOO SLOW` or a refusal about `policy_meta.yaml`: stop, send me the output.

---

## Step 4: Get the config ready

**Question:** will `joint_command` let the policy's default pose through, and does it drive only the
joints under test?

The policy wants every joint to start at its **default pose** and then moves it by at most **±box**
(5 deg by default). The script refuses to start unless `default ± box` stays at least 2 deg inside the
joint's limits in `leg_calibration.yaml`.

| Joint (`--joints` name) | URDF | Motor | Default | Needs limits that include (box 5) | Today's limits | OK? |
|---|---|---|---|---|---|---|
| `hip.roll` | Hip_A_R | 52 | 0 deg | [-7, +7] | [-10.4, +10.2] | yes |
| `hip.yaw` | Hip_R_R | 58 | 0 deg | [-7, +7] | [-19.4, +35.3] | yes |
| `knee.pitch` | Knee_R | 59 | -28.6 deg | [-35.6, -21.6] | [-22.1, +29.8] | **no** |
| `ankle.roll` | Ankle_R_R | 56 | 0 deg | [-7, +7] | [-26.0, +38.8] | yes |

**The knee:** the URDF knee runs from -140 deg (fully bent) to 0 (straight), bending negative. A real
range of [-22, +30] means the knee is not calibrated in the URDF frame. Recalibrate it so that 0 is
straight and bending is negative, then confirm in a viewer that it turns the same way as on screen.
Don't widen the limits or shrink the box to squeeze the default in.

In `leg_actuators.yaml` (right leg):
1. `active: true` on exactly the joints you'll pass to `--joints`, and nothing else on either leg.
2. For the first live run, gains at about 10% of sim with Kd about 1 (issue step 2):

   | Joint | Sim Kp / Kd | First live `mit_kp` / `mit_kd` |
   |---|---|---|
   | hip.roll, hip.yaw | 150 / 5 | 15 / 1 |
   | knee.pitch | 200 / 5 | 20 / 1 |
   | ankle.roll | 40 / 2 | 4 / 1 |

3. Restart `joint_command` after every yaml edit. Its startup log has one line per limb,
   `MIT joints: motor ids [...]`. Check that it lists only the motors you mean to test. Any arm or
   left-leg ids it lists will be commanded too.

---

## Step 5: Bench step 1, observe only (no torque)

**Question:** with the motor unpowered or free, do the observation and the policy's targets change
sensibly when you turn the shaft by hand?

**Why:** the issue asks for "Kp = 0, Kd = 0", but `joint_command` refuses to start an MIT joint with
zero gains. `--observe` publishes nothing at all: no LegPose and no MotorCmd, so the joint stays free.

**Limit:** it needs feedback without anything commanding the drive. The knee (59) and ankle roll (56)
are AK V3 drives and report on their own. The hips (52, 58) are AK V2 drives, which only answer
commands, so `--observe` refuses them with "no feedback". The hips get their first check in step 6.

1. `can_node` running (`./watod -t interfacing`, see `src/interfacing/ARM_BRINGUP.md`). `joint_command`
   need not run.
2. One joint at a time:
   ```bash
   python3 /opt/humanoid_scripts/policy_deploy.py --onnx /outputs/policy/leg_only_flat/exported/policy.onnx \
       --side right --joints knee.pitch --observe --seconds 30
   ```
   Every 0.5 s it prints `meas` (measured, deg) and `wanted` (the policy's target, deg). Turn the shaft
   slowly one way, then the other.
3. Repeat with `--joints ankle.roll`.
4. The run folder (`/outputs/policy/<time>_policy-right-...-observe/`) holds `policy.csv`.

**Record:**

| Joint | Turned toward | `meas` went | `q_rel_<URDF>` in policy.csv went | `qd_` sign while turning | `wanted` changed? |
|---|---|---|---|---|---|
| knee.pitch | bend | | | | |
| knee.pitch | straighten | | | | |
| ankle.roll | | | | | |

**Reading it:**

| You see | Meaning |
|---|---|
| Bending the knee makes `meas` and `q_rel_Knee_R` more negative | Sign is right (URDF: bend = negative). |
| Bending makes them more positive | Direction is flipped: fix `direction` in `leg_calibration.yaml`, then redo. **Never run live with a flipped sign.** |
| `qd_` has the same sign as the motion and goes back to about 0 when you stop | Velocity is fine. `fbvel_` is the drive's raw number (ERPM on these drives), only compare its sign. |
| `wanted` frozen while `meas` changes | The policy isn't reading the joint: send me policy.csv. |

---

## Step 6: Dry run, then live, one joint at a time (low gains)

**Question:** does the motor follow the policy's targets smoothly at 50 Hz?

The script's phases: **seed** (2 s holding where the joint is) → **approach** (cosine ramp, at most
10 deg/s, to the default pose) → **hold** 2 s → **policy** (`--seconds`, eased in and out) → **hold** →
**retreat** to where it started. Ctrl-C once returns it to the default and then the start; Ctrl-C twice
stops streaming. It also stops itself if the joint is more than 8 deg from `joint_command`'s setpoint.

Before every powered run:
- [ ] Hardware E-stop on the 48 V leg supply within reach.
- [ ] Leg clamped, foot clear, cables slack, nothing in reach.
- [ ] `joint_command` restarted after the last yaml edit.

1. **Preflight** (publishes nothing):
   ```bash
   P="python3 /opt/humanoid_scripts/policy_deploy.py --onnx /outputs/policy/leg_only_flat/exported/policy.onnx --side right"
   $P --joints knee.pitch --box 5 --check
   ```
   Expect a table (origin, default, sent range, limits) and `preflight passed`. Every `REFUSED:` line
   says what to fix.
2. **Dry run** (knee and ankle roll only, for the same reason as step 5): set
   `motor_cmd_topic: "/dry_run/motorCMD"` in `joint_command.yaml`, restart `joint_command`, then:
   ```bash
   $P --joints knee.pitch --box 5 --seconds 20 --motor-cmd-topic /dry_run/motorCMD
   ```
   Nothing moves. Check the printed phases and the timing table. Put `motor_cmd_topic` back to
   `/interfacing/motorCMD` and restart `joint_command`.
3. **Live, one joint, small box:**
   ```bash
   $P --joints knee.pitch --vx 0 --box 3 --seconds 20
   ```
4. Then `--box 5`, then `--vx 0.3`. Then each other joint on its own (`hip.roll`, `hip.yaw`,
   `ankle.roll`; change `active` to match each time). Then all four together:
   ```bash
   $P --joints hip.roll,hip.yaw,knee.pitch,ankle.roll --vx 0.3 --box 5 --seconds 20
   ```

**What to expect:** the gait clock has a 1 s period, so the policy rocks each joint back and forth about
once a second, inside the box. It won't look like walking: the policy thinks it's a whole robot standing
still. That's expected; this test checks the pipeline, not the gait.

**Record (one row per run):**

| Run | Joints | Kp/Kd | box | vx | Outcome | tick_dt 99% (ms) | infer 99% (ms) | feedback_age median (ms) | joint_command_delay median (ms) | Run folder |
|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | |

**Reading it:**

| You see | Meaning |
|---|---|
| `outcome` completed, `tick_dt` about 20 ms, `infer` under 2 ms | Pipeline works at 50 Hz. |
| `joint_command_delay` up to about 20 ms | Normal: `joint_command` has its own 50 Hz timer (the issue says to measure this). |
| `stopping: ... tracking error` | The motor can't follow at these gains: likely normal at 10% Kp. Raise Kp a step and retry. |
| `seed check: ... commanded X vs measured Y` | `joint_command` isn't holding where the joint is: check calibration and that it was restarted. |
| `FEEDBACK LOST` | It holds the last pose. Support the leg, Ctrl-C, check CAN. |
| Joint jumps instead of moving smoothly | Ctrl-C, E-stop if needed, send me telemetry.csv + policy.csv. |

**Done when (issue #626):** a live run completes with the motor following smoothly. Attach that run
folder: `policy.csv` has the observation, action, `wanted_` (target), `sent_`, `meas_` (measured),
`fb_age_ms_` and `jc_delay_prev_ms_` (time from feedback to command) per tick; `telemetry.csv` has
`joint_command`'s setpoint against the measured position.

---

## Step 7: Toward the sim gains (issue step 3)

Raise `mit_kp` / `mit_kd` in steps toward the sim values in step 4's table (Hip 150 / 5, Knee 200 / 5,
ankles 40 / 2), one joint at a time, repeating step 6 at each step. Each change needs its reason in a
yaml comment, and only bench data justifies it (`real-hardware-safety`). Today's yaml has Kp 40 / Kd 3.4
on all four joints.

---

## Glossary

- **Observation:** the 50 numbers the policy reads every 20 ms. Here: body velocities (0, the body is
  still), gravity direction (straight down), velocity command (`--vx/--vy/--wz`), joint angles minus the
  default pose, joint velocities, the previous raw action, and the gait clock (sin, cos of a 1 s cycle).
  Joints without a motor read 0, i.e. "at the default".
- **Action:** 12 raw numbers out of the network, one per leg joint.
- **Target:** `default + 0.25 × action` (radians). An action of 1 is 0.25 rad, about **14 deg**.
- **Box:** what is actually sent stays within default ± box deg, whatever the policy asks.
- **`wanted_` vs `sent_`:** what the policy asked for vs what was sent after the box and the ease.
- **Ease:** for the first and last `--ease` seconds the policy's offset is faded in and out.
- **`policy_meta.yaml`:** the numbers the `.onnx` doesn't hold, read from the sim by `play.py`.
