# Policy deployment design: trained policy → real arm and legs

**Status:** draft for review, 2027-01-01. The arm runner (A0) and the software half of its rehearsal (A1) are written. Nothing has run on hardware.
Facts are from `origin/main` at `1e5fcb06` (2026-12-26) and the open PRs. Links assume that version of `main`.

**Goal:** run a policy trained in sim on the real robot, through `joint_command`, with the same steps every time.

**Not covered:** training new policies, running arms and legs together, walking on uneven ground.

## 1. Summary

- Training, export and motor control exist. Nothing on `main` connects a policy to the motors.
- Build **one shared deployment core and two small runners**: an arm runner (LeRobot, 25 Hz) and a leg runner (ONNX, 50 Hz).
  They differ in inputs, rate and what "stop safely" means, so one generic runner would be a bad fit.
- Both publish only `ArmPose` / `LegPose`. `joint_command` stays the only path to the motors.
- Start from the two drafts: [#440](https://github.com/WATonomous/pioneer_humanoid/pull/440) (arm) and
  [#661](https://github.com/WATonomous/pioneer_humanoid/pull/661) (legs).
- The arm runner is in `src/robot_learning/humanoid_robot_learning/deploy/` ([how to use it](../src/robot_learning/humanoid_robot_learning/deploy/README.md)).
- **Neither limb is ready for a live policy today.** The 8-DoF arm is uncalibrated with every joint inactive. The legs are
  partly calibrated, with no IMU connected. The runners can be built and tested in software meanwhile.
- Connecting the policy is the smaller half. The larger half is that **the real robot does not yet behave like the sim** (section 3).

## 2. What exists today

| Piece | Arm (8-DoF) | Legs |
|---|---|---|
| Policy | LeRobot checkpoints, 25 fps, 8 values per arm | `models/pioneer_leg_only_flat/model_2999.pt`, 50 Hz, 50 inputs, 12 actions |
| Draft runner | #440: old 6-DoF arm, one topic, conflicts with `main` | #661: one leg's knee and ankle, other inputs constant, conflicts with `main` |
| Run on hardware? | No (PR says so) | PR and #335 say yes, in the air. The logs on the branch are all marked `sim` |
| Command topic | `/arm/<side>/joint_targets` | `/leg/<side>/joint_targets` |
| Calibration | Every `direction` and `zero_offset` is null | Left: knee only. Right: knee and both ankle joints. No hips |
| Active joints | None | Right knee and ankle (marked as bench settings) |
| Gripper | No config block, so it is not driven | n/a |
| Sensors | Wrist camera node works; `ego` has no real topic | No IMU on `main`; board firmware is in [#366](https://github.com/WATonomous/pioneer_humanoid/pull/366) |

## 3. Sim and real gaps that block a live policy

These matter more than the runner code: a correct runner would still fail because of them.

### Arm

| # | Gap | Evidence | Plan |
|---|---|---|---|
| A1 | **Much softer motors.** Shoulder kp/kd is 2270/180 in sim and 100/1.5 on the arm. The drives accept at most 500/5 | `arm_8dof_params.py`, `arm_actuators.yaml` | Gravity feed-forward after weighing the links, then simulate the real gains (stage A1) |
| A2 | **Sag.** At the modelled worst load (11.6 N·m), kp 100 sags about 6.6°, against about 0.3° in sim. That leaves about 3° before the 10° tracking fault | Same files | Same as A1 |
| A3 | **Speed.** Sim allows 6 rad/s (344°/s); the arm is capped at 90°/s, plus a smoothing filter | Same files | Put the cap and filter in the sim check |
| A4 | **The new wrist camera isn't calibrated.** The sim renders the new OV3660 module (110° diagonal, 97.6° wide, [#460](https://github.com/WATonomous/pioneer_humanoid/pull/460)); the real node still uses the old webcam's calibration (47.75° wide) | `wrist_cam_pinhole_640x480.yaml`, `WRIST_DIAG_FOV_DEG` in `arm_8dof_params.py` | Calibrate the OV3660, set the real pinhole from it, and correct the sim if it isn't 110°. The runner refuses to go live while the two differ |
| A5 | **No real `ego` camera**, and its sim lens is an estimate | dataset schema | Add a D455 node, or train a wrist-only policy |
| A6 | **Real recordings copy the command into the state**, hiding sag and lag | `state_topic: null` | Share the runner's measured-state reader with `humanoid-record` before collecting real demos |
| A7 | **The watchdog stops ordinary downward motion.** `joint_command` reports a runaway when a joint moves away from its setpoint faster than 20°/s and is speeding up. A sagging joint is always below its setpoint, so any downward move counts. In rehearsal 8°/s passed and 10°/s limped the arm (one run each) | `checkMitRunaway` in `joint_command_core.cpp`; `rehearse.py --max-speed 15` | The runner defaults to 5°/s. Going faster needs A1's feed-forward or stiffer gains, tested on the bench. Teleop is exposed to this too |
| A8 | **The elbow's and shoulder pitch's limits are wider than the whole humanoid allows.** In command angles the v2 CAD stops the elbow at 122° (configured: 130°) and the shoulder pitch at −82° (configured: −90°) | `pioneer_v2_arms.command_limits`, `arm_calibration.yaml` | Measure both on the real arm when calibrating |

### Legs

| # | Gap | Evidence | Plan |
|---|---|---|---|
| L1 | **Policy input the robot can't measure:** base linear velocity | current flat policy | Retrain with [#660](https://github.com/WATonomous/pioneer_humanoid/pull/660) (47 inputs) |
| L2 | **No IMU** for angular velocity and gravity | nothing on `main` | Land #366, add a ROS topic, measure mounting tilt and delay |
| L3 | **Lag and speed cap.** The leg filter adds roughly 110 ms and speed is capped at 30°/s | `leg_actuators.yaml` | 200 Hz leg loop, lighter filter, cap raised with bench data (#335 tasks 7–10) |
| L4 | **Ankle rods not modelled.** Two motors move pitch and roll together | #335 task 2 | Convert in `joint_command`, not in the runner, so calibration tools agree |
| L5 | **Gains differ.** Knee is 40/3.4 (right), sim is 200/5 | `leg_actuators.yaml`, `leg_only.py` | Choose real gains on the bench, then train with those |
| L6 | **The left knee's limits exclude the walking pose.** They are 10.3° to 38.6°; the policy stands at −28.6° | `leg_calibration.yaml` | Recalibrate; check its sign and zero. Right-knee limits are fine |
| L7 | **The left knee's gains are listed twice** (110/1.65, then 10/3.4) | `leg_actuators.yaml` | Keep one pair before activating it |
| L8 | **A stopped policy is ignored for 10 s.** `joint_command` keeps driving to the last pose | `command_timeout_sec` | Separate, much shorter timeout for legs |

## 4. Design

```mermaid
flowchart LR
    B["Policy bundle<br/>weights + deploy.yaml"] --> R
    FB["/interfacing/motorFeedback"] --> S["Robot state<br/>joint angles in the URDF frame"]
    CAM["Cameras (arm)"] --> R
    IMU["IMU (legs)"] --> R
    S --> R["Runner<br/>arm 25 Hz / legs 50 Hz"]
    R --> G["Safety gate"]
    G -->|"ArmPose / LegPose"| JC["joint_command<br/>clamp, speed limit, watchdog"]
    JC --> CAN["can_node → motors"]
    CAN --> FB
    R --> LOG["Run log"]
    G --> LOG
```

### 4.1 Where it lives

The arm's parts are in `robot_learning/deploy/` (`arm_state.py`, `real_arm.py`, `rehearse.py`), next to #440's original place. The shared
parts move to a new package, `src/deployment/`, when the leg runner needs them:

| Part | Job | Starts from |
|---|---|---|
| `bundle` | Load and check a policy bundle | new |
| `robot_state` | Motor feedback → joint angles and speeds, with age | `arm_feedback.py` in #440, `joint_config.py` |
| `gate` | Start checks, per-step checks, stop behaviour | both drafts |
| `run_log` | One folder per run | `telemetry.py`, #661's `policy.csv` |
| `arm_runner` | Cameras + state → LeRobot policy → `ArmPose` | #440 |
| `leg_runner` | IMU + state + command → ONNX → `LegPose` | #661 |

The legs don't use LeRobot, so they shouldn't depend on `robot_learning`.

- **Arm** runs in the `simulation_mj` container, which already has ROS, LeRobot and the real-arm teleop.
- **Legs** run in the `joint_command` container, which needs `onnxruntime` added.

### 4.2 Policy bundle

Most silent deployment failures are a mismatch in order, scale or units. So the runner never hardcodes these. It reads them
from `deploy.yaml`, saved next to the weights at export, and **refuses to start** on any mismatch.

| Field | Arm | Legs |
|---|---|---|
| Rate | 25 Hz | 50 Hz |
| Inputs, in order | 7 joints (rad), gripper 0–1, images | IMU, command, joints, speeds, last action, gait clock |
| Joint order | dataset schema order | `Hip_F_L, Hip_F_R, Hip_A_L, …` (left and right alternate) |
| Action meaning | absolute target (rad), gripper 0–1 | `default + 0.25 × action` (rad) |
| Default pose | home pose | hip pitch 0.25, knee −0.5, ankle pitch −0.25 rad |
| Gains trained with | yes | yes |
| Camera sizes and lens | yes | n/a |
| Source | git commit, task, checkpoint hash | same |

Joint mapping for legs: `Hip_F` = hip pitch, `Hip_A` = hip roll, `Hip_R` = hip yaw. `LegPose` carries one leg in degrees, so the
12 interleaved actions are split by side and converted.

### 4.3 Robot state

- Position: `zero_offset + motor / direction`, the same calibration file `joint_command` uses. Never a second copy.
- Speed: computed from positions and filtered, as #661 does. The `velocity` field's units vary by drive type (ERPM or rad/s), so
  don't feed it to a policy directly.
- Every value carries its age. Old data stops the run; it is never silently reused.

### 4.4 Run sequence

| Phase | Arm | Legs | Moves on when |
|---|---|---|---|
| 1. Check | Calibrated, inside limits, fresh data, no other publisher, bundle matches | Same, plus IMU upright and active joints match the request | All pass |
| 2. Confirm | Operator types `live`, hand on the E-stop | Same | Typed. Nothing is published before this |
| 3. Seed | Publish the measured pose | Same | `joint_command`'s setpoint matches it |
| 4. Approach | Slow ramp to the start pose | Slow ramp to the standing pose (≤ 10°/s) | Pose reached |
| 5. Run | Policy, limited to a box around the start pose at first | Same, eased in and out | Time is up, stop, or fault |
| 6. Stop | Hold the measured pose | See 4.5 | Operator ends it |

**Dry run is the default.** It does everything except create the publisher, and logs what it would have sent.

### 4.5 Stopping

| Event | Arm | Legs, hanging | Legs, on the ground |
|---|---|---|---|
| Operator stop | Hold measured pose | Ramp to standing pose, then back | Zero velocity command, stand, lower onto the rope |
| Old or missing data | Hold, then end | Freeze at the last sent pose | Damp; the rope takes the weight |
| Bad output (NaN, wrong size) | Hold, then end | Freeze | Damp |
| Target too far from measured | Hold, then end | Ramp to standing pose | Damp |
| Tilt too large | n/a | n/a | Damp |
| Runner crashes | `joint_command` timeout | Short leg timeout (L8) | Short leg timeout |
| Motor fault | `joint_command` halts every limb | Same | Same; the robot will drop, so the rope is required |

The hardware E-stop on the 48 V supply must be in reach for every powered run. None of the above replaces it.

### 4.6 Changes needed in `joint_command`

1. Separate leg settings for loop rate and stale timeout. Starting proposal: 200 Hz and 0.2 s; confirm on the bench.
2. Ankle rod conversion, in both directions (commands and feedback).
3. Nothing for the arm. Its existing limits stay as they are.

The runner must not loosen or bypass any existing limit.

### 4.7 Run log

Each run saves the bundle info, config copies, git commit, and per step: inputs, raw action, **wanted** (policy), **sent**
(after the gate), **setpoint** (after `joint_command`), **measured**, and timing. Comparing neighbours shows which link lost
the motion. This idea is from #661 and works for both limbs.

## 5. Rehearsal before hardware

Run the **real** runner and the **real** `joint_command` against a simulated robot: MuJoCo reads `MotorCmd` and publishes
`MotorFeedback`, using the gains from the actuator configs. Nothing in the chain knows it isn't the real robot.

For the arm this is `rehearse.py`, on the whole humanoid (`assets/pioneer_v2_humanoid`, [#676](https://github.com/WATonomous/pioneer_humanoid/pull/676)). That model's
arms have another zero and four flipped signs, converted by `pioneer_humanoid.pioneer_v2_arms`. With
`--scene` the same humanoid stands at a task scene's table, with its wrist camera and new gripper.

First answer, from scripted demos played back blind: **at the shipped gains task-speed motion faults within a second; with gravity
feed-forward a peg insertion was solved**, and drawer_stow still faulted
([results](../src/robot_learning/humanoid_robot_learning/deploy/README.md#rehearse-without-the-robot)). So feed-forward comes before a
live task policy. A trained policy, which can correct itself, still has to be rehearsed: there is no 8-DoF checkpoint yet.

This catches order, unit and timing mistakes (not a wrong calibration sign: simulated motors share the calibration), and answers the biggest open question cheaply: **does the policy still
work with the real gains, speed limits and lag?** If it fails here, fix that before any bench time.

## 6. Stages

Each stage needs the one before it. Every powered stage follows the `real-hardware-safety` process.

### Arm

| Stage | Work | Done when | Hardware |
|---|---|---|---|
| A0 | Shared core, arm runner ported from #440 to 8-DoF and per-side topics | Unit tests pass; dry run on recorded feedback | No |
| A1 | Rehearsal with real gains and limits; calibrate the new wrist camera (A4) | Success rate known, compared with plain sim | No |
| A2 | Calibrate one arm; check every joint in the viewer; teleop it | Teleop works on all 7 joints and the gripper | Yes |
| A3 | Dry run on the real arm | Printed angles match the viewer; targets look sensible | Powered, no commands from the runner |
| A4 | Live, **one joint**, small box, slow | Follows with no faults; log reviewed | Yes |
| A5 | Live, whole arm, no object | 10 clean runs | Yes |
| A6 | Live, the task | Success rate over at least 20 attempts | Yes |

### Legs

| Stage | Work | Done when | Hardware |
|---|---|---|---|
| L0 | Leg runner from #661, all 12 joints, 47 inputs, bundle export | Output matches `sim2sim_mujoco.py` for the same inputs | No |
| L1 | Rehearsal with real gains, lag and speed cap | Walks at 0.3 m/s in MuJoCo through the real `joint_command` | No |
| L2 | One bench motor ([#626](https://github.com/WATonomous/pioneer_humanoid/issues/626)) | Follows at 50 Hz with no jumps; delay measured | Yes |
| L3 | Calibrate all 12 joints; ankle conversion; 200 Hz loop; IMU | #335 tasks 1–10 done | Yes |
| L4 | Hanging: one joint, one leg, then both | Matches sim within about 2° on a test motion | Yes |
| L5 | Retrain with measured values | Passes sim2sim at minimum and maximum delay | No |
| L6 | On the ground with a rope: stand, then step in place, then 0.3 m/s | Each held for 30 s before the next | Yes |

**Order:** A0 and A1 first. They build the shared core and need no hardware. L0 and L1 follow on the same core while the
arm is calibrated and the #335 leg work continues.

## 7. Tests

- **Mapping:** policy order → message → motor ID → feedback → policy order returns the same values, for both sides.
- **Golden run:** saved inputs give the same actions as the training framework.
- **Gate:** one test per row of 4.5.
- **Dry run creates no publisher.**
- **Bundle:** wrong order, size, gains or lens is refused.
- CI runs all of these. Rehearsal is run by hand before each hardware stage.

## 8. Decisions needed

| # | Question | Recommendation |
|---|---|---|
| 1 | Arm or legs first? | **Arm.** No falling risk, and A0–A1 need no hardware |
| 2 | Close the arm gain gap on the robot or in training? | **Both, in that order:** feed-forward on the arm, then train with what remains. Don't chase sim's 2270, which the drives can't do |
| 3 | First arm policy: wrist camera only, or `ego` too? | **Add `ego`** if a D455 can be mounted. Wrist-only is a fallback and needs its own policy |
| 4 | Which arm? | The one calibrated first. Topics and config are per side, but the 8-DoF policies so far are mostly left-arm |
| 5 | Which computer runs the policies? | Unknown, needs an owner. Measure inference time on it before A3 and L2 |
| 6 | Build on #440 and #661, or start again? | **Build on them, with their authors.** Ask before porting; both may have newer local work |

## 9. Can start now, without hardware

1. Ask the #440 and #661 authors about current state, and for the real-leg logs and video.
2. Agree decisions 1–3.
3. Calibrate the OV3660 wrist camera (A4). Needs the camera, not the arm.
4. Rest of A1: train a policy on the v2 arm (`synthetic_teleop.py --robot v2`, once its plans suit the new gripper; needs a GPU) and run it in `rehearse.py --scene`.
5. Retrain the flat walking policy on #660 (needs a GPU).
