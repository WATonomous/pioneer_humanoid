# Pick and place on one real arm with a wrist camera: record demos, train ACT

This guide takes you from a powered-off arm to a folder of recorded **pick-and-place** demonstrations, then
to an ACT policy trained on an NVIDIA GPU. Each step says **why** it exists before it says what to type.

The setup it assumes:

| | |
|---|---|
| **Arm** | the right arm on the bench (CAN ids 30, 12, 32, 33, 104, 35, 36, gripper 22; `right:` in the configs) |
| **Joints used** | all 7, plus the gripper |
| **Teleop** | the leader arm |
| **Policy inputs** | **one RGB wrist camera + the joint angles**. No scene camera, no depth |
| **Lightbox** | none; you control the light by hand (section 1.6) |
| **Computers** | a laptop with no NVIDIA GPU for recording; a machine with an NVIDIA GPU for training, afterwards |
| **Task** | pick up a small object placed anywhere in a marked area, and put it in a bowl that is always in the same spot |

**Will this setup work?** Yes, for this first version of the task, under these conditions:

1. **The camera sees the whole pick area from the start pose.** The policy has no memory and no other camera,
   so it can't go looking for an object that's out of view (section 1.6).
2. **The bowl stays in one spot.** Then the joint angles alone can carry the object there, even while the held
   object blocks the camera (section 1.5).
3. **The grasp is the same every time:** the same approach, a full close, the same wait before lifting
   (section 1.5).
4. **The light and the camera settings never change** between recording and running (sections 1.6 and 1.7).

A trained policy still needs a **runner script** to move the real arm. None exists yet (section 7).

Other versions: no camera at all, [REAL_ARM_JOINT_ONLY_ACT.md](REAL_ARM_JOINT_ONLY_ACT.md). A fixed RealSense and a
poke task, [archive/](archive/REAL_ARM_TELEOP_DATA_COLLECTION_REALSENSE.md).

> **Hardware E-stop within reach for every step where the motors are powered.** If the laptop hangs,
> only the E-stop stops the arm. Software stops don't replace it.

**Read [section 2, "Where things stand today"](#2-where-things-stand-today) before you plan a session.**

---

## 0. The idea in one minute

We want a **policy**: a neural network that looks at the camera and the arm's joint angles and decides where
each joint and the gripper should go next. We train it by **imitation learning**: a person does the task many
times, we record each attempt, and the network learns to copy what the person did in each situation.

Each recorded attempt is a **demonstration** (a **demo**, or **take**). A demo is a list of **frames**,
25 per second. Each frame answers two questions:

| | Question | In the dataset |
|---|---|---|
| **Observation** | What did the robot sense at this moment? | `observation.state` (7 joint angles + gripper), `observation.images.wrist_right` (wrist camera image) |
| **Action** | What did the person tell the robot to do at this moment? | `action` (7 target joint angles + gripper closure) |

Training learns the mapping *observation → action*. It can only learn what is in the data: noisy,
inconsistent or wrong data gives a noisy, inconsistent or wrong policy. **Data quality matters more than
anything else in this guide.**

**Why the camera:** the object is somewhere different every take. The joint angles say where the *arm* is;
only the camera says where the *object* is.

**Why the joint angles too:** the camera moves with the hand, so the image only says where the object is
*relative to the hand*. The joint angles say where the hand is. Together they say where the object is. They
also carry the parts of the task the camera can't see: once the object is in the gripper it blocks much of
the view, and the bowl's position comes from the joint angles of every demo that put the object there. The
network learns to combine them; you don't program it.

A take has these **phases**, and the policy has to learn each one:

```
start pose ─► approach above object ─► descend ─► close gripper ─► wait ─► lift ─► carry to bowl ─► lower ─► open ─► retreat ─► done pose
 (sees the      (camera: where          (camera: is it               (fingers     (joint angles: the bowl            (clearly different
  pick area)     is the object?)         between the fingers?)        settle)      is always in the same place)       from the start pose)
```

### How a person controls the arm: leader–follower teleop

**Teleoperation** (**teleop**) means a person controls the robot remotely. We use a **leader arm**: a small
copy of the real arm built from hobby servos (STS3215) with their **torque off**. The motors don't push,
so you move the leader by hand. Each servo still measures its own angle with an encoder. A script reads
those angles and sends them to the real arm (the **follower**) as targets. Joint for joint, with no
inverse kinematics: leader shoulder pitch at +20° means real shoulder pitch should go to +20°. The leader's
gripper sets the real gripper: closing the leader's claw closes the real one.

```
 your hand              laptop: simulation_mj container        laptop: interfacing containers              arm
 ─────────              ───────────────────────────────        ──────────────────────────────              ───
 move leader ─USB─► leader script reads 8 encoders ─ArmPose─► joint_command: clamp, rate-limit, ─MotorCmd─► can_node ─CAN─► motors
                    (step 11)                       /arm/right/  squeeze limit, watchdog        /interfacing/            │
                                                    joint_targets                               motorCMD                 │
                                     │                                   ▲                                               │
                                     │                                   └── MotorFeedback /interfacing/motorFeedback ◄──┘
                                     ▼
                     recorder (humanoid-record) ◄── wrist camera node (wrist_camera_node.py): /wrist_cam/image_rect
                     listens to the same ArmPose,
                     writes frames at 25 fps
```

The recorder is a separate process. It only **listens**: it never publishes, so it can't move the
arm. Stopping or crashing it doesn't affect the arm.

---

## 1. Concepts you need, from first principles

### 1.1 What a joint angle means: zero, direction and calibration

A motor's encoder reports *some* angle, but that number means nothing until we decide two things:

- **Zero**: which physical pose counts as 0°. Here, every joint reads 0° when the arm **hangs straight
  down under gravity**, with the gripper open. That is also the zero in the robot model (URDF) and in the
  simulator.
- **Direction**: which way counts as positive. The motor might be mounted so its positive rotation is
  the model's negative. `direction: -1` flips it.

The real arm's command angle is `zero_offset + motor_reading / direction`. `zero_offset` and `direction`
live in [arm_calibration.yaml](../src/interfacing/joint_command/config/arm_calibration.yaml).
`calibrate_actuators.py` writes them while you hold the arm hanging.

**Why you recalibrate after every power-on:** the AK80-9 motors (elbow pitch, elbow yaw, shoulder yaw)
use a single-turn encoder that doesn't reliably keep its zero through a power cycle. A stale zero means
the arm thinks it is somewhere it isn't. A command for "0°" then drives it to the wrong place, at full
torque. That has stripped mounting screws on this arm before.

The leader has its own calibration (`calibrate_leader.py` → `leader_arm_8dof.json`), with the same hanging pose
as zero. Leader and follower agree only when **both** are zeroed in the same pose with the same
directions.

### 1.2 The safety layers between your hand and the motor

The leader script never talks to the motors. It publishes an `ArmPose` (target angles in degrees, gripper
closure 0..1) and `joint_command` turns it into motor commands. On the way, `joint_command`:

| Layer | What it does | Why |
|---|---|---|
| **Clamp** | cuts each target to the joint's calibrated `lower_limit` / `upper_limit` | the arm never tries to go through itself or a hard stop |
| **Rate limit** (`velocity_max`) | each joint moves at most so many degrees per second (90°/s unless a joint sets its own) | a fast flick of the leader doesn't become a violent jump |
| **Seeding** | starts from the measured pose, not from 0 | no jump at startup |
| **Squeeze limit** (gripper only) | while closing, the gripper's target never gets more than 5° ahead of the fingers | a fixed, limited squeeze on whatever it grasps (section 1.5) |
| **MIT watchdog** | faults if torque, tracking error or feedback age goes out of bounds | catches a stuck or runaway joint. A fault on **any** joint stops **every** limb |
| **Command timeout** | 10 s with no new `ArmPose` → it stops holding (kp = 0) and the arm sinks | the arm doesn't hold the last pose forever if the teleop dies |

**Consequence for data:** the arm *follows* the leader but lags behind it, and it never goes past a
limit even if the leader does. This matters for section 1.4.

**It doesn't know about the table.** Nothing stops the fingers from pushing into the table. If they do, the
joint can't reach its target, the tracking error passes 10° (15° on elbow pitch) and the watchdog halts the
whole arm. With an object in the gripper, it falls.

### 1.3 Active joints, and what to do with the leader's wrist

Each joint in [arm_actuators.yaml](../src/interfacing/joint_command/config/arm_actuators.yaml) has
`active: true|false`. An inactive joint gets no command at all: it's unpowered and hangs. `joint_command`
only reads this file when it starts. For this task **everything is active**: the wrist holds the camera
still, and the gripper grasps.

**Tape the leader's wrist** (pitch and yaw) for your first campaign. A fixed wrist means a top-down grasp from
the same angle every take, which is the easiest thing to learn. It also means the gripper can only grasp the
object one way round, so use an object that looks the same from every side (section 3), or always place it
square to the tape. Grasping objects at different angles needs the wrist to turn: a later, harder version.

**Leave the leader's gripper free**: you use it on every take.

A taped leader joint still jitters by an encoder count or two (~0.1°). Before training, LeRobot rescales
each column by its spread, `(value − mean) / std`. A tiny spread blows that jitter up to the size of real
motion. The model can mostly learn to ignore it, so tape tightly and don't worry further. (A column that is
*exactly* constant comes out as 0 and is harmless.)

### 1.4 Action vs state, and what the recorder actually writes

Ideally:

- **action** = what you commanded (the leader's angles and gripper),
- **state** = what the arm actually measured (motor feedback).

**What `humanoid-record` does today** ([record_gripper.py](../src/robot_learning/humanoid_robot_learning/recording/record_gripper.py),
[ros_buffer.py](../src/robot_learning/humanoid_robot_learning/recording/ros_buffer.py)):

| Value | Source today |
|---|---|
| `action[0..6]` (7 arm joints) | the teleop's `ArmPose`, degrees → radians |
| `state[0..6]` | **a copy of the action**: there's no measured-pose topic yet |
| `action[7]` (gripper) | the closure the teleop sent, 0 open … 1 closed |
| `state[7]` (gripper) | with `--gripper_state action`, a copy of `action[7]`. With `feedback`, the measured closure |
| `observation.images.wrist_right` | the newest wrist camera image the recorder has read, 640×480 RGB |

So today the dataset says "the arm was exactly where the leader was". That's close enough when the arm
tracks well. It's wrong when a joint lags, sags or is clamped, and **during contact**:

- **Grasping:** you close the leader fully, so the command says 1.0 (closed). The fingers stop at the object,
  at perhaps 0.4. With `--gripper_state action` the state says 1.0 too, so the joint angles can't tell the
  policy whether it's holding anything. The **image** can: the object sits between the fingers. With
  `feedback`, the state shows 0.4, which says "holding something this wide". That's better information, but
  `feedback` currently makes the recorder exit on one missed reading (section 2).
- **Touching the table or the bowl:** the arm stops, the command doesn't. Approach gently.

### 1.5 How the gripper grasps, and what that means for your demos

**Closure.** The gripper takes a number from 0 (open) to 1 (closed). `joint_command` turns it into a motor
angle: `closure × upper_limit`, where the right gripper's calibrated `upper_limit` is 65.4°. The leader's claw
gives 0 fully open and 1 fully closed (42° of leader travel).

**The squeeze is set by `joint_command`, not by your hand.** When the fingers meet the object, they stop. The
target would keep going, so `joint_command` holds it at most **5° past where the fingers are**
(`mit_squeeze_err` in `arm_actuators.yaml`). The motor then pushes with

> torque = stiffness × how far the target is ahead = `mit_kp` × 5° = 30 N·m/rad × 0.087 rad ≈ **2.6 N·m**

That's the same however far you close the leader past the object. Two consequences:

- **Always close the leader fully.** The grip is the same either way, but the recorded action becomes the
  same clean "1.0, closed" in every take, instead of whatever your hand happened to do.
- **Holding is hard work for the motor.** 2.6 N·m is about the AK45-10's rated (continuous) torque. Holding
  for a few seconds per take is fine; holding for minutes heats it. Script A (step 11) prints every motor's
  temperature and lowers the arm by itself at 70 °C.

**Closing takes time.** The gripper closes no faster than the teleop lets it:

| Teleop (step 11) | Gripper speed | Full close (65.4°) |
|---|---|---|
| A, `leader_teleop_direct.py` | eases toward the leader at 0.35 closure per second (~23°/s) | about 3 s |
| B, `pioneer_leader_arm_teleop.py` | sends the leader's closure as it is; `joint_command` limits it to 90°/s | about 0.7 s, if you close the leader that fast |

With B, close the leader's claw over a second or two: a much faster close once tripped the tracking watchdog
(with an older, softer gripper setting). With either one, **the real fingers close later than your hand**,
so the take needs a **wait**: close, watch until the real fingers have stopped on the object, count one more
second, then lift. Make that wait the same every take. A consistent wait isn't a hesitation: it teaches the
policy that the lift comes after the grip.

**Why the bowl stays in one place.** While the object is in the gripper, it fills the middle of the image, and
the bowl may not be in view at all. ACT has no memory of what it saw earlier. If the bowl moved between takes,
the policy couldn't know where to carry the object. With the bowl fixed, every take ends with the same carry
and place, and the joint angles alone are enough for it. Move the bowl around only in a later version, with
the bowl visible from where the carry starts.

**Why discard failed grasps.** If the object slips out and you grab again, that retry is a second strategy in
the data. Your first 50 takes should show one clean grasp each. (Deliberately recorded recoveries make a policy
more robust, but only once the basic task works.)

### 1.6 The wrist camera: what it sees, and what no lightbox costs you

The camera sits at the palm and looks along the gripper, between the fingers. The closer the hand gets, the
bigger and clearer the object, and at the grasp the camera sees exactly what matters: is the object between
the fingers? It sees little of the room, which also helps.

**Its weak point: it only sees what the hand points at.** ACT looks at the *current* image only. If the object
isn't in the first image, nothing tells it where to go. So every take starts at a pose where the **whole pick
area** is in view, and so does every run later.

How much table the camera sees, looking straight down (the calibrated camera after rectification, 48° × 37°):

| Camera to table | Table area in the image |
|---|---|
| 20 cm | 18 × 13 cm |
| 30 cm | 27 × 20 cm |
| 40 cm | 35 × 27 cm |

A 10 × 10 cm pick area therefore needs about 30 cm, to leave a margin.

**Why RGB only.** The recorder saves 8-bit colour images, and the policy's vision network starts out
pretrained on colour photos.

**What no lightbox costs you.** The policy has only seen the scenes in its demos, so a scene that *looks*
different confuses it even when the task is the same. A lightbox fixes the light for you. Without one:

| Problem | What you do |
|---|---|
| Lighting changes (time of day, windows) | blinds closed, the same lamps on, every session and every run |
| The arm's own shadow falls on the object as the hand comes down | light from two sides, or a large soft lamp. Never one lamp behind the arm |
| The camera re-adjusts brightness and colour as the hand moves | fixed exposure and white balance (section 1.7, step 13) |
| Patterned or shiny table | a plain, matt sheet on the table, in a colour the object stands out from |
| Camera bumped or re-mounted | the view shifts and old takes no longer match. Rigid mount, and compare with a reference photo every session. If it moved, fix it before recording |

Colour augmentation in training (section 5) helps with small lighting changes. It doesn't replace these.

**Never mix these takes with joint-only, scene-camera or poke takes**: the datasets have different columns or
a different task.

### 1.7 Frame rate, exposure and blur

**What the policy sees.** The recorder saves a frame every 40 ms (25 fps), each with the newest image the
camera has sent. A 30 Hz camera gives a new image every 33 ms: every frame gets a fresh one, on average about
17 ms old. A 20 Hz camera gives one every 50 ms: one frame in five repeats the previous image, and images are
on average about 25 ms old.

**Turn time into distance:** error ≈ hand speed × time. 8 ms of extra delay at a slow grasp approach
(3 cm/s) is 0.2 mm. ACT's vision network (ResNet-18) shrinks the image to a 20 × 15 grid, so each grid cell
covers 32 × 32 pixels, and one pixel on the table is about *distance to object ÷ 723* (0.2 mm at 15 cm). A
fraction of a millimetre is invisible to it. **The frame rate itself barely matters.**

**Exposure matters more.** A camera only drops from 30 to 20 fps when it wants to expose each image for longer
than 33 ms, because the light is dim. While the shutter is open the hand keeps moving, so the image smears:

> smear ≈ hand speed × exposure time; for a turning wrist, smear in pixels ≈ 723 × turn speed (rad/s) × exposure (s)

| Motion | 50 ms exposure | 10 ms exposure |
|---|---|---|
| Grasp approach, 3 cm/s, object 15 cm away | 1.5 mm ≈ 7 px | 0.3 mm ≈ 1.5 px |
| Carry, 15 cm/s, object 15 cm away | 7.5 mm ≈ 36 px | 1.5 mm ≈ 7 px |
| Wrist turning 30°/s | 18 px | 3.6 px |

**Consistency matters most.** The policy copes with a fixed amount of delay or blur, because it saw it in
every demo. It struggles when images look different at run time than in training. Auto exposure changes
brightness and blur with the room and the arm's shadow. Changing the settings after recording does the same,
even towards "better" ones.

**So:** add light, set a **fixed short exposure** (about 10–15 ms), lock white balance, and keep the camera at
30 fps (step 13). Choose all of it before the first take, and never change it afterwards.

### 1.8 Takes, sessions and merging

One run of the recorder is a **session**. Each demo you save is its own small LeRobot dataset folder:

```
datasets/pioneer_8dof_right_arm_pick_place/real/
    001/                 session 1
        take_001/        one demo = one LeRobot dataset
        take_002/
    002/                 session 2 (next time you run the recorder)
```

`D` deletes one folder, so a bad take is easy to remove. Before training you **merge** the takes into one
dataset (step 16). Give every task its own folder.

### 1.9 The data format

Each frame has **8 values**: shoulder pitch, roll, yaw, elbow, forearm roll, wrist pitch, wrist yaw (radians)
and the gripper (0 open … 1 closed), plus one 640×480 image. The format is defined in
[pioneer_8dof_dataset_schema.yaml](../src/robot_learning/config/pioneer_8dof_dataset_schema.yaml). Old
`pioneer_v1_*` datasets from the previous 6-joint arm have 7 values and don't fit.

The simulator uses the same 8 values, but don't merge sim and real takes: the simulated wrist camera has a
much wider view (98° × 81°) than the real, rectified one.

### 1.10 Where you need the GPU, and where you don't

| Stage | GPU? | Why |
|---|---|---|
| Recording | no | during a take, the recorder only writes images to disk. When you press `N` the CPU encodes the video, which takes a moment. The arm keeps following the leader meanwhile |
| **Training** | **yes** | every image goes through a vision network (ResNet-18), thousands of times. The GPU can be in another machine: you copy the dataset over (section 5) |
| Running the policy later | helpful | on this laptop's CPU one prediction took 0.6–1.2 s (measured with an untrained ACT of the same size). ACT predicts 4 s of motion at a time, so a CPU can work, but a GPU reacts faster |

---

## 2. Where things stand today

Checked against the code on 2026-12-17 (branch `rightArmACT-jointOnly`). Re-check before each campaign.

| Item | Status | What it means for you |
|---|---|---|
| **Recorder timing** | fixed on 2026-12-17 (commit `5aeb0343`): images are saved about 0.03 s old, not 0.36 s | nothing, if your checkout has it: `_RosSource.maybe_spin()` in `record.py` has a `for _ in range(50)` loop |
| **Which arm the recorder records** | `--arms right` (added 2026-12-17, not committed yet): `/arm/right/joint_targets`, joints named `right_*`, camera `wrist_right`, right gripper | pass `--arms right` (step 15). The default is still the left arm |
| **Gripper state** | `--gripper_state feedback` reads the right gripper (motor 22), but if one reading is late, the recorder **exits** mid-take | use `--gripper_state action` until that's fixed (section 7) |
| **Recorder exits on a missing `ArmPose`** | pressing `S` before the teleop publishes makes it exit | start the teleop first |
| **Frozen camera** | the recorder keeps saving the last image if the camera stops mid-take, with no warning | watch every take's video (step 16) |
| **Gripper squeeze** | about 2.6 N·m (kp 30 × 5°), near the motor's rated torque. The comment next to `mit_squeeze_err` still says ~1.05 N·m, from an older kp of 12 | keep holds short; watch the gripper's temperature (section 1.5) |
| **Gripper closing speed** | script A: about 3 s for a full close | build the wait into every take (section 1.5) |
| **Camera calibration** | the repo's calibration is for the Sonix webcam (USB id `0c45:6366`), the camera on this arm | nothing to do. Another camera: step 2 |
| **Camera settings** | the Sonix came set to slow down in dim light and to 50 Hz mains, so it ran at 19.9 fps | step 13 fixes both, and the exposure |
| **Arm state** | a copy of the action (section 1.4) | lag, sag and contact don't show in the joint angles |
| **Right arm config** | all 7 joints and the gripper are `active: true` | what this guide needs. Just check it (step 9) |
| **Forearm and wrist motors dropping out** | on 2026-12-13, motors 104 and 36 went silent for 0.2–0.5 s while moving and `joint_command` halted the arm. Cause not found | it ends takes, and drops whatever is in the gripper. If it still happens, fix it before a long session |
| **Running a trained policy on the arm** | no runner exists for arm policies | you can collect and train now. Deploying needs a new script (section 7) |

**What was tested for this guide:** the camera-node start command up to opening a camera, the snapshot
script, `--arms right` (with fake right-gripper feedback), recording, merging and two training steps. All of
it ran in the `simulation_mj` image with **fake** joint and camera messages, on a CPU. The camera settings were
read from the real Sonix. **Not tested:** a grasp on the real arm, the real camera in a recording, and training
on a GPU. When something fails, note it in section 6 for the next person.

---

## 3. What you need

| | |
|---|---|
| **Arm** | on the gantry, clamped down, mounting screws tight, brackets uncracked, cables with slack |
| **Power** | battery **below 52 V** (multimeter or the DCHOUSE app; drain it with [the DL24](../src/interfacing/DL24_BATTERY_DRAINER_INSTRUCTIONS.md) if above), hardware E-stop on the supply, within reach |
| **Leader arm** | on USB. Its right board is the calibrated one. Tape or zip ties to lock its wrist |
| **CAN** | CANable adapter on USB (`/dev/canable`, from the udev rule in [ARM_BRINGUP.md](../src/interfacing/ARM_BRINGUP.md) step 0) |
| **Wrist camera** | the Sonix webcam, **rigidly** mounted at the right palm, looking along the gripper. Its USB cable tied along the arm, with a loop of slack at every joint |
| **The object** | see below |
| **The bowl** | wide and shallow, so a release a few centimetres off still lands inside. A colour that differs from the object and the table |
| **Scene** | a plain matt sheet for the table, the lamps you'll always use (two, from two sides), tape to mark the pick area and the bowl's spot |
| **Laptop** | the repo, Docker, `watod`. `watod-config.local.sh` with `ACTIVE_MODULES="interfacing simulation_mj"`. The `perception` module isn't needed |
| **For training, later** | a Linux machine with an NVIDIA GPU, internet access and Python 3.10–3.12 |
| **People** | two is better: one on the leader, one watching the arm with a hand on the E-stop and running the keyboard |
| **For step 8** | a protractor or a phone inclinometer app |

**Choosing the object.** Most of what makes the first campaign easy is the object:

| Property | Why |
|---|---|
| Fits between the open fingers with at least 1–2 cm to spare on each side | the approach doesn't have to be exact |
| At least 3–4 cm tall | the fingers grip it mid-height and stay clear of the table (section 1.2) |
| Looks the same from every side (a cylinder standing up), or always placed square | the taped wrist grasps one way round only (section 1.3) |
| Light (tens of grams) and rigid, with a grippy, matt surface | slips less, holds with less squeeze, no reflections |
| A colour that stands out from the table and the bowl | easier for the camera and the network to find |
| Doesn't roll | it stays where you put it, and where it lands |

Measure the gap between the real fingers when fully open before choosing.

---

## 4. Step by step

Steps 1–7 are bring-up. Step 8 tests the teleop. Steps 9–11 go live. Steps 12–17 are the collection.

### Step 1: Pre-flight (power off)

**Why:** most damage happens in the first second of motion, from something nobody checked.

- [ ] Battery below 52 V
- [ ] Screws, brackets, cables checked
- [ ] Nothing and nobody in the arm's reach
- [ ] E-stop **pressed** (motors unpowered) and within reach

### Step 2: Plug in and power on

1. **Mount the camera first**, motors unpowered. Move each joint by hand through its range and check that the
   camera cable never goes tight or catches. Do it before calibrating (step 5), so the limits you sweep are
   ones the cable survives.
2. Plug in the CAN adapter. If its LED is red, unplug it and plug it in again until it flashes green.
3. Plug in the leader arm and the wrist camera.
4. Find the devices:

   ```bash
   ls -l /dev/canable        # the CAN adapter -> ttyACMx
   ls /dev/ttyACM*           # the leader is the ttyACM that /dev/canable does NOT point to
   ls -l /dev/v4l/by-id/     # cameras: use the wrist camera's "...-video-index0" path
   lsusb                     # 0c45:6366 = the Sonix webcam the repo's calibration is for
   ```

   **`/dev/video0` is probably the laptop's own webcam** (on this one it is; the `Azurewave` entry is also
   built in). Always use the wrist camera's `by-id` path, which stays the same after a replug.

5. Connect the battery, then **release the E-stop** to power the motors.

**If your camera isn't the Sonix one:** the node still runs if the camera delivers 1920×1080, but it corrects
for the wrong lens, so straight edges look bent. The policy can live with that, because it sees the same
distortion in training and when running. Better: calibrate your camera first, following
[the calibration guide](../src/perception/camera_calibration/README.md#calibrating-a-camera). Either way, decide
**before the first take**: changing it later makes old takes unusable.

### Step 3: Start the containers

**Why:** `interfacing` runs `can_node`, the bridge between ROS and the CAN bus. It opens the adapter when
it starts, so the adapter must already be plugged in. `joint_command` is the safety layer from section 1.2.
`simulation_mj` has ROS, LeRobot, OpenCV and the leader's servo library, so it runs the leader script, the
wrist camera node and the recorder. It starts without a GPU on this laptop, because the gitignored
`modules/docker-compose.simulation_mj.local.yaml` removes its GPU reservation.

```bash
# laptop, repo root
./watod build interfacing joint_command       # first time, or after C++ / config changes baked into the image
./watod up -d interfacing joint_command simulation_mj
xhost +local:                                 # once per login: lets containers use your display (viewer, recorder keys)
```

Name the services as above. The camera gets its own step (13).

### Step 4: Check CAN

**Why:** if the motors aren't talking, nothing after this works.

```bash
./watod -t interfacing
source /opt/watonomous/setup.bash
ros2 node list               # expect /can_node
candump can0                 # expect 0000291E 0000290C 00002920 00002921 00002968 00002923 00002924 00002916 (Ctrl+C to stop)
ros2 topic echo /interfacing/motorFeedback common_msgs/msg/MotorFeedback --once
```

`0000291E` is `0x2900 | 30`: the status frame of the motor with CAN id 30 (shoulder pitch). One per motor,
the last one (`00002916`, id 22) is the gripper. Troubleshooting: section 6.

### Step 5: Calibrate the real arm (every power-on)

**Why:** section 1.1. A stale zero is the most dangerous thing in this guide.

Let the arm **hang straight down**, gripper open. The motors buzz during this step, which is normal.

```bash
# still in the interfacing container
ros2 run can calibrate_actuators.py --arm-side right --write-mapping
```

For each joint: confirm the motor id (Enter) → set home → move it to one end, Enter → move it to the other
end, Enter. The two ends become the clamp limits, so sweep the **full range the task needs**, plus a
little, but stop before the camera cable goes tight. Do **every** joint, wrist and gripper included. For the
gripper: open is home, and fully closed is the far end.

### Step 6: Check the calibration in the viewer (nothing moves)

**Why:** the calibration is just numbers until you see the model agree with the arm. This is read-only.

```bash
./watod -t simulation_mj
python3 /workspace/humanoid/src/interfacing/can/scripts/live_arm_mjviser.py --arm-side right
# open http://localhost:8080
```

Move **each joint by hand, one at a time**:

| Joint | Turns the same way on screen? | Stops at the same angle? |
|---|---|---|
| shoulder pitch | | |
| shoulder roll | | |
| shoulder yaw | | |
| elbow pitch | | |
| elbow yaw (forearm roll) | | |
| wrist pitch | | |
| wrist yaw | | |
| gripper (opens and closes with the model's) | | |

Wrong direction: flip that joint's `direction` in `arm_calibration.yaml`, then redo step 5. Wrong angle:
it wasn't hanging when you zeroed it. Redo step 5.

### Step 7: Calibrate the leader (when needed)

**Why:** the leader needs the same zero as the real arm. `leader_arm_8dof.json` describes the
team's one leader unit. Recalibrate only if a servo was remounted, or if step 8 shows a constant offset.

```bash
# simulation_mj container
cd /workspace/humanoid/src/teleop/pioneer_leader_arm_teleop
python3 encoder_test.py                     # do all servos answer? (first time / after rewiring)
python3 calibrate_leader.py --side right --port /dev/ttyACM0    # the leader's ttyACM from step 2
```

Hold the leader hanging straight down, rotation joints on their marks, **claw fully open**, then press Enter.
Tape the leader's wrist later, in step 12, once you know which wrist angle gives a good view.

### Step 8: Measure how accurate the teleop is (dry run, nothing moves)

**Why:** if the leader says 30° when the arm is at 25°, every demo carries that 5° error into the dataset.
The dry run publishes nothing and shows leader and real angles side by side.

```bash
# simulation_mj container, same folder
python3 pioneer_leader_arm_teleop.py --target real --arms right
```

The kinds of error to look for, each with a different cause:

| Error | What it looks like | Likely cause | Fix |
|---|---|---|---|
| **Offset** | the same difference at every angle (e.g. always +4°) | one side wasn't zeroed hanging | recalibrate that side (step 5 or 7) |
| **Sign** | the leader goes up, the real joint goes down | `direction` (real) or `--signs` (leader) flipped | flip it: `calibrate_leader.py --signs=...`, or `direction` + step 5 |
| **Scale** | the difference grows with the angle | wrong gear ratio or units somewhere | report it: a code or config bug |
| **Backlash** | the difference depends on which way you approached the angle | slop in the leader's gears or printed joints | measure it. Above ~2° it's mechanical: tighten, shim |

Procedure, **one joint at a time**, motors powered but not commanded (`joint_command` hasn't started yet,
so the real arm moves freely by hand):

1. Both arms hanging. Write down the difference at 0°.
2. Move **both** to about +30°, checked with a protractor or inclinometer on the real arm. Write down the
   difference.
3. Go to about +60°, then back to +30° **from above**. Write down the difference again (backlash).
4. Repeat on the negative side if the joint goes negative.

| Joint | 0°: diff | +30° (going up): diff | +60°: diff | +30° (coming down): diff | Kind of error |
|---|---|---|---|---|---|
| shoulder pitch | | | | | |
| shoulder roll | | | | | |
| shoulder yaw | | | | | |
| elbow pitch | | | | | |
| elbow yaw | | | | | |
| wrist pitch | | | | | |
| wrist yaw | | | | | |

For the gripper, the screen shows both as a closure (0 open … 1 closed): open both, then close both, and check
they agree within 0.1.

How to read it:

| Result | Verdict |
|---|---|
| Every difference within ±3°, no pattern | good enough for demos |
| 3–10°, constant | recalibrate, then measure again |
| 3–10° that grows with the angle or depends on direction | systematic: bring the table to the team |
| > 10° anywhere | the dry run flags `>10` itself. Don't go live |

### Step 9: Check the active joints

**Why:** section 1.3. Any joint that's off hangs loose: a loose wrist means a swinging camera, a loose gripper
can't grasp.

In `src/interfacing/joint_command/config/arm_actuators.yaml`, under `right:`, all 7 joints and the gripper must say
`active: true`. The shipped file already does. It's read when `joint_command` starts, so no rebuild is needed.

One `joint_command` drives the legs too, and an arm session must not move one. This must print nothing:

```bash
grep -n 'active: true' src/interfacing/joint_command/config/leg_actuators.yaml
```

**First powered session with the camera mounted:** the hand now weighs more and has a cable on it. Set
everything but wrist pitch to `active: false` and do step 11 with small, slow moves. Then do the same for
wrist yaw, then turn everything back on. Support the arm: the inactive joints are limp.

### Step 10: joint_command (the teleop starts it)

**Don't start it yourself.** Both scripts in step 11 start `joint_command`. The gated one refuses to run if it
finds one already up.

Arm supported, workspace clear, hand near the E-stop. If `joint_command` faults later, the arm goes limp or
sinks: support it, then read `/tmp/joint_command.log` in the `joint_command` container.

### Step 11: Go live

There are two leader scripts. Both send the same `ArmPose`, so the recorder works with either.

```bash
# simulation_mj container
cd /workspace/humanoid/src/teleop/pioneer_leader_arm_teleop
python3 leader_teleop_direct.py --arms right                              # A: direct
python3 pioneer_leader_arm_teleop.py --target real --live --arms right    # B: gated
```

| | A: `leader_teleop_direct.py` | B: `pioneer_leader_arm_teleop.py --live` |
|---|---|---|
| **On start** | moves every joint to 0 (arm **hanging straight down**) at 10°/s, then follows the leader at once | asks `start at home? [y/N]`; `y` goes to elbow 90°, forearm forward, at 5°/s. Follows only after the leader is within 25° of the arm on every active joint and you press Enter |
| **Gripper** | eases toward the leader's claw at ~23°/s: about 3 s to close fully | follows the claw, up to 90°/s. Close the claw over a second or two |
| **To stop** | `stop` + Enter: back to hanging, gripper back to how it started (usually open), and holds. `release` + Enter: lets go | Ctrl+C: holds 10 s, then sinks |
| **Motor too hot** | prints temperatures; at 70 °C it lowers the arm to hanging and **opens the gripper** by itself | nothing extra; `joint_command` faults at its own limit |

> **Script A, your table and the object.** It drives each joint straight to 0 on start, on `stop` **and when
> a motor overheats**, and opens the gripper. It doesn't know about the table. If the table is in the way of
> the hanging arm, the hand, with the camera on it, gets pushed into it. Place the table so the arm can hang
> and swing clear of it. If it can't, use B. Put the object down before typing `stop`.

Make **small, slow** moves first, and check each joint follows the right way. Then open and close the claw
once and watch the real gripper follow.

**Leave this running for the whole recording.** The recorder records whatever this script publishes.

### Step 12: Set up the scene and the start pose

**Why:** sections 1.5 and 1.6. The start pose decides what the policy can see, so choose it with the camera
image open (start the camera node from step 13 first, then go back and forth).

1. **Table:** plain sheet on it, nothing else in view. Tape a **pick area** of about 10 × 10 cm. The object
   will always start inside it, and the policy will only work inside it.
2. **Bowl:** about 15–20 cm to the side of the pick area, within the arm's easy reach. Tape around its foot:
   it goes back to exactly this spot every take.
3. **Light:** blinds closed, the lamps you'll use every session, from two sides.
4. **Start pose:** hold the hand about 30 cm above the pick area with the camera looking down at it.
   Adjust until the **whole pick area is in the image, with a margin on every side**.
5. **Tape the leader's wrist** at the angle it has now.
6. **Try one pick and place, slowly, without recording.** The object should stay in view until it is
   between the fingers; the fingers should close around it without touching the table; the arm should reach
   the bowl without stretching to a joint limit. If not, change the wrist angle, the start pose or the bowl's
   spot, and repeat from 4.
7. **Choose the done pose:** for example, the hand raised above the bowl after the release, and pulled back.
   It must look clearly different from the start pose.
8. **Write down the start and done poses** (the teleop screen prints every joint's target) and save a snapshot
   (step 13) as the reference image.

Session log (keep it next to the data, e.g. `datasets/pioneer_8dof_right_arm_pick_place/real/NOTES.md`):

| Field | Value |
|---|---|
| Date, operator | |
| Task description (exact text passed to `--task_description`) | |
| Teleop script (A or B) | |
| Start pose and done pose (joint angles) | |
| Step 8 table attached? | |
| Camera model, calibration used | |
| Reference snapshot | |
| Camera settings (exposure, white balance) | |
| Lighting (lamps on, blinds) | |
| Object (size, weight), bowl, pick area size, bowl spot | |
| Gripper temperature at start / end | |
| Battery voltage at start / end | |

### Step 13: Start the wrist camera and check the image

**Why:** a take with a black, frozen, blurred or wrong camera is useless, and the recorder can't tell.

The camera node runs straight from the repo in `simulation_mj`. You don't need the (large, GPU-oriented)
perception image.

```bash
# simulation_mj container, a new terminal (it stays in the foreground; Ctrl+C stops it)
cd /workspace/humanoid
export PYTHONPATH=$PWD/src/pioneer_humanoid:$PWD/src/perception/camera_calibration:$PYTHONPATH
python3 src/perception/wrist_camera/wrist_camera/wrist_camera_node.py \
  --ros-args -p device:=/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Webcam_Webcam-video-index0
```

That path is the Sonix wrist camera (USB id `0c45:6366`, the one the repo's calibration is for). Use
`-video-index0`, not `-index1`: index1 is a metadata node with no image. If you use a different camera, take
its path from `ls -l /dev/v4l/by-id/`.

It should print `1920x1080 -> 640x480 pinhole`. It publishes `/wrist_cam/image_rect`: your camera's image
with the lens distortion removed, at 640×480.

**Camera settings first** (section 1.7). On the laptop, with the node running (nothing moves):

```bash
sudo pacman -S v4l-utils                                  # once
D=/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Webcam_Webcam-video-index0
v4l2-ctl -d $D --list-ctrls                              # names and ranges differ per camera
# no slowing down in dim light, and 60 Hz mains as in Canada (the Sonix came with both wrong: 19.9 fps)
v4l2-ctl -d $D --set-ctrl=exposure_dynamic_framerate=0 --set-ctrl=power_line_frequency=2
# fixed exposure, in 0.1 ms: start at 120 (12 ms); at most 333 for 30 fps
v4l2-ctl -d $D --set-ctrl=auto_exposure=1 --set-ctrl=exposure_time_absolute=120
# fixed white balance, in kelvin: try 4600 and adjust until white paper looks white
v4l2-ctl -d $D --set-ctrl=white_balance_automatic=0 --set-ctrl=white_balance_temperature=4600
```

Too dark: add light first. Only then lengthen the exposure, and stay at or below 150 (15 ms) if you can.
Write the final values in the session log. **Set them again after every replug**: the camera forgets them.

**Check the rate** in another terminal. Use `camera_info`, which is sent with every image: measuring the
images themselves can read far too low, because the tool is slow with large messages.

```bash
ros2 topic hz /wrist_cam/camera_info     # expect close to 30 Hz
```

About 20 Hz (or 15) means the camera is still exposing too long: check the settings above.

**Look at the image.** This saves one frame that you can open on the laptop:

```bash
cd /workspace/humanoid && mkdir -p outputs
python3 - <<'EOF'
import numpy as np, rclpy
from PIL import Image as Pil
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image
rclpy.init(); node = rclpy.create_node("wrist_snapshot")
ok, m = wait_for_message(Image, node, "/wrist_cam/image_rect", time_to_wait=5)
assert ok, "no image in 5 s: is the camera node running?"
Pil.fromarray(np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)).save("outputs/wrist_view.png")
print("saved outputs/wrist_view.png")
EOF
```

- [ ] It's the wrist camera, not the laptop's webcam
- [ ] At the start pose, the whole pick area is in view with a margin
- [ ] Sharp both at the start pose and with the object between the fingers (the lens focuses by hand: turn it, then tape it)
- [ ] Not too dark, not washed out, no hard shadow on the object as the hand comes down
- [ ] **Not blurred while moving:** take a snapshot during a normal-speed approach. The object's edges should be crisp
- [ ] It matches the reference image from last session

### Step 14: Practice the task (not recording)

**Why:** the policy copies you. Your first attempts are slow, hesitant and different from each other,
and that's exactly what you don't want it to learn. Practise until most of your takes look alike.

First, a **grasp test**: pick up the object, hold it in the air for 10 s, shake gently, put it in the bowl. It
mustn't slip. Note the gripper's temperature (script A prints it) before and after a few practice takes: it
should rise slowly, not climb toward 70 °C.

What makes a demo good:

| Do | Why |
|---|---|
| **One strategy:** same approach (straight down from above the object), same grasp height, same lift, same path to the bowl, same release height | two strategies in the data average into a policy that does neither |
| Start every take from the **start pose** of step 12 with the gripper **open**, and end at the **done pose**, held ~1 s | if a take starts and ends in the same pose, that pose means both "go" and "stay", and the policy may never start, or repeat the task |
| Move **smoothly and steadily**, slower than feels natural, slowest on the way down to the object | the arm lags the leader (section 1.2), and slow motion means less blur (section 1.7) |
| Keep the **object in view** until it is between the fingers | once it leaves the image, the policy is guessing |
| **Close the claw fully**, then wait until the real fingers have stopped, plus one second, before lifting. The same wait every take | the grip doesn't depend on how far you close (section 1.5), and the lift must come after the fingers have closed |
| Fingers never touch the table or press into the bowl | contact makes the recorded state wrong (section 1.4), and pressing can trip the watchdog (section 1.2) |
| Lower the object into the bowl before opening, then open the claw fully | a drop from height bounces out |
| **Move the object** to a new spot in the pick area every take, and cover the whole area over the session, corners included | this is what makes the camera necessary. Same spot every time = a blind policy |
| If a take goes wrong (missed grasp, slip, drop, regrasp), **discard it** | a failed demo teaches failure (section 1.5) |
| No hesitations or random pauses (the grasp wait is the only planned one) | a pause teaches the policy to stop there |

### Step 15: Record

**Why it's a separate process:** it only listens to the `ArmPose` the teleop already publishes, plus the
camera. Start, stop and restart it while the teleop and the camera node keep running.

Start the teleop (step 11) **before** pressing `S`: a take started before any `ArmPose` arrives makes the
recorder exit.

```bash
# simulation_mj container, a new terminal
cd /workspace/humanoid
export PYTHONPATH=/workspace/humanoid/src/robot_learning:$PYTHONPATH   # append: replacing it drops ROS (rclpy)
python3 -m humanoid_robot_learning.recording.record \
  --arms right \
  --dataset_root /workspace/humanoid/datasets/pioneer_8dof_right_arm_pick_place/real \
  --gripper_state action \
  --task_description "put the block in the bowl" \
  --num_episodes 10
```

| Flag | Why |
|---|---|
| `--arms right` | listens to the right arm, names its joints `right_*`, records the `wrist_right` camera |
| `--dataset_root` | this task's own folder (section 1.8) |
| `--gripper_state action` | records the commanded closure as the gripper's state. `feedback` (the measured closure) is better, but exits if one reading is late (section 2) |
| `--task_description` | stored with every frame. **Same text for every take of one task** |
| `--num_episodes` | how many takes to save this session (deleted ones don't count) |

Keys, pressed **in the recorder's own terminal, with that window focused** (one keypress, no Enter):

| Key | Effect |
|---|---|
| `S` | start a take |
| `N` | stop and save the take, then wait for `S` |
| `D` | delete the **last saved** take (again to go further back; ignored while recording) |
| `Esc` | quit. A take still recording is dropped |

One take, in order:

1. Arm at the start pose, gripper open, object at a new spot in the pick area, bowl on its tape marks. Teleop
   and camera node running.
2. `S`, then: approach, descend, close, wait, lift, carry, lower, open, retreat, done pose, hold ~1 s.
3. Went well: `N`, then **wait for `Saved take_...`** before the next `S`. Went badly: `N` to save it, then `D`
   to delete it. There's no "discard while recording" key.
4. Take the object out of the bowl, put it at a new spot, go back to the start pose, repeat.

The log should say `Session folder .../real/001` at the start. The number of frames it prints when saving
should be about 25 × the take's length in seconds. Far fewer means frames were skipped: see section 6.

> **Do the whole loop once with 3 takes** before recording 50: record, check (step 16), copy to the GPU
> machine and train for 200 steps (section 5). It finds a wrong camera, a bad merge or a missing
> package while that costs minutes, not an afternoon.

Take a break when the gripper is warm, not when it's hot: the gripper holds for several seconds every take.

### Step 16: Check and merge the takes

**Why:** catch bad takes before they cost a training run.

Each take's video is at:

```
datasets/pioneer_8dof_right_arm_pick_place/real/001/take_001/videos/observation.images.wrist_right/chunk-000/file-000.mp4
```

Watch every one (on the laptop, e.g. with `mpv` or VLC):

- [ ] the object is in view in the **first** frame, and until it is between the fingers
- [ ] the grasp, the lift and the release are all there, with no slip or drop
- [ ] the picture moves smoothly and **never freezes** (a frozen picture means the camera node died)
- [ ] it isn't blurred on the way down to the object
- [ ] brightness and colours stay the same through the take, and between takes
- [ ] the video is about as long as the take was

Delete the folder of any bad take, then merge the sessions into one dataset:

```bash
# simulation_mj container, PYTHONPATH as in step 15
cd /workspace/humanoid
python3 -m humanoid_robot_learning.recording.merge_takes \
  datasets/pioneer_8dof_right_arm_pick_place/real/001 datasets/pioneer_8dof_right_arm_pick_place/real/002 \
  --output datasets/pioneer_8dof_right_arm_pick_place/real_merged
```

`--output` must not exist yet. Adding `--push_to_hub <hf-user>/<name> --private` also uploads it to Hugging Face.

### Step 17: Shut down (in this order)

1. `Esc` in the recorder, then Ctrl+C the camera node
2. Put the object down, move the arm clear of the table, then stop the **teleop**. Script A: `stop` + Enter,
   wait for `[HOLD]`, then `release` + Enter. Script B: Ctrl+C
3. The arm holds for up to 10 s, then sinks: **support it**
4. Press the **E-stop**
5. `./watod down`

---

## 5. How many demos, and training on the GPU

**How many:** for one object, one bowl spot and one strategy, start with about 50 good takes spread over the
whole pick area. That's the scale ACT was originally shown working at. Train, try it, see where it fails
(which part of the pick area, which phase), then add takes there.

**The policy:** ACT (Action Chunking with Transformers). It takes the current wrist image and joint angles and
predicts the next 100 actions (4 s) for all 7 joints and the gripper. How it works: section 1.1 of the
[joint-only guide](REAL_ARM_JOINT_ONLY_ACT.md#11-what-act-is). With a camera you **don't** need that guide's
"environment state" trick (its step 5).

### 5.1 Set up the GPU machine (once)

Use the **same LeRobot version** as the laptop's container, so the trained policy loads back there. No Docker
or ROS is needed for training.

```bash
# GPU machine
nvidia-smi                                   # the GPU must show up here
python3 --version                            # 3.10, 3.11 or 3.12
python3 -m venv ~/venvs/lerobot && source ~/venvs/lerobot/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install "lerobot @ git+https://github.com/huggingface/lerobot.git@e670ac5daf9b76"
python -c "import torch; print(torch.cuda.is_available())"      # must print True
```

### 5.2 Copy the dataset over

```bash
# laptop, repo root
rsync -a --mkpath datasets/pioneer_8dof_right_arm_pick_place/real_merged/ <user>@<gpu-machine>:~/data/pick_place_wrist/
```

Or push it to Hugging Face in step 16 and download it there.

### 5.3 Train

```bash
# GPU machine, venv active
lerobot-train \
  --dataset.repo_id=humanoid/pick_place_wrist \
  --dataset.root=$HOME/data/pick_place_wrist \
  --dataset.video_backend=pyav \
  --dataset.image_transforms.enable=true \
  --dataset.image_transforms.tfs='{brightness: {type: ColorJitter, kwargs: {brightness: [0.7, 1.3]}}, contrast: {type: ColorJitter, kwargs: {contrast: [0.7, 1.3]}}, saturation: {type: ColorJitter, kwargs: {saturation: [0.7, 1.3]}}, hue: {type: ColorJitter, kwargs: {hue: [-0.03, 0.03]}}}' \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --batch_size=8 \
  --steps=100000 \
  --save_freq=20000 \
  --output_dir=$HOME/runs/act_pick_place_wrist
```

| Flag | Why |
|---|---|
| `--dataset.repo_id` | only a label here: the data comes from `--dataset.root` |
| `--dataset.video_backend=pyav` | reads the videos without a separate ffmpeg install |
| `--dataset.image_transforms...` | randomly changes brightness and colour, to make up a little for having no lightbox. **The list is written out on purpose:** LeRobot's default also shifts and rotates the image, which for this camera means teaching the wrong object position |
| `--policy.device=cuda` | train on the GPU |
| `--batch_size=8` | LeRobot's default. Out of GPU memory: use 4. The ACT authors trained with four cameras on one 11 GB card; you have one camera |
| `--steps` | training updates, **not** passes over the data. 100 000 is LeRobot's default. For the 3-take test run, use `--steps=200 --save_freq=200` |
| `--output_dir` | must not exist yet. A new run needs a new folder |

The first run downloads the pretrained vision network, so it needs internet. The log prints `updt_s` (seconds
per update) and `data_s` (seconds waiting for data): `(updt_s + data_s) × steps` is your training time. If `data_s`
is the larger one, the CPU can't decode videos fast enough: raise `--num_workers` (default 4).

### 5.4 Read the result and bring it back

The loss should fall fast, then flatten. **A low loss only means it copies your demos.** It doesn't show that the
policy picks up an object in a new spot: only runs on the arm show that. When you get there, count successes
over 10–20 tries spread over the pick area, and note where and in which phase it fails.

```bash
# laptop, repo root
rsync -aL --mkpath <user>@<gpu-machine>:~/runs/act_pick_place_wrist/checkpoints/last/pretrained_model/ \
  outputs/train/act_pick_place_wrist/pretrained_model/
```

That folder is the trained policy. The simulator's evaluator can't score it: it drives the left arm, with a
different camera view. Running it on the arm needs a runner script (section 7).

---

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| No frames in `candump` | E-stop pressed, battery off, or adapter LED not green |
| `can0` missing, `can_node` logs `No such device` | the adapter dropped off USB. Replug, then `./watod down && ./watod up -d ...` (it doesn't reconnect by itself) |
| `ros2 node list` fails with `!rclpy.ok()` | `ros2 daemon stop; ros2 daemon start` |
| Teleop B: live gate never passes | read the list it prints: a joint more than 25° off, the gripper more than 0.1 off, no feedback, or outside the calibrated limits |
| Teleop B exits: `already running: joint_command_node` | a `joint_command` from an earlier run is still up. Support the arm, then `./watod -t joint_command` and `pkill -INT -f "ros2 launch joint_command"` |
| Teleop A exits: `... outside [..]. Recalibrate it` | that joint reads outside its calibrated limits. Step 5 |
| Arm suddenly limp or sinking | an MIT fault (it stops every limb). Support the arm, read `/tmp/joint_command.log` in the `joint_command` container, restart the teleop. Feedback timeout on 104, 35 or 36: the known dropout (section 2) |
| Fault while closing the gripper | tracking error on the gripper: closed too fast with script B. Close the claw over a second or two |
| Fault while the fingers are low | they touched the table, or pressed into the bowl. Grasp higher on the object; release above the bowl's floor |
| The object slips out | grasp lower and more centred, or a grippier or lighter object. Don't raise the squeeze without a bench test |
| Gripper getting hot | holds too long, or no breaks. Shorter waits between grasp and release, pause between takes |
| Gripper doesn't follow the claw at all | the gripper isn't `active` (step 9), or not calibrated (step 5) |
| Camera node: `could not open camera` | wrong path, unplugged, or another program has it open. If `ls -l` shows no access for your user: `sudo chmod a+rw /dev/videoN` on the laptop |
| Camera node: `gives 640x480, calibration needs 1920x1080` (or similar) | that camera can't deliver 1920×1080, or it's the laptop's own webcam. Check the path (step 2) |
| `ModuleNotFoundError: wrist_cam` or `pioneer_humanoid` | the `PYTHONPATH` line of step 13 is missing in this terminal |
| Camera rate about 20 Hz (or 15) | it's exposing too long: the step 13 settings, then more light |
| Light bands roll through the image | `power_line_frequency` set to 50 Hz; Canada is 60 Hz (step 13) |
| Image blurred when the hand moves | exposure too long: more light, shorter `exposure_time_absolute` (section 1.7) |
| The image freezes or drops out when the arm moves | the camera cable is being pulled. More slack, better strain relief |
| Recorder exits: `ValueError: Missing state or action` | you pressed `S` before any `ArmPose` arrived (teleop not live yet, or `--arms` doesn't match the arm it drives), or gripper feedback was late with `--gripper_state feedback`. Start the teleop first; use `action` |
| Recorder exits: `cameras [...] have no ROS topic` | the schema you passed with `--schema` lacks that camera's topic. Drop `--schema` to use the shipped one |
| Takes have far fewer frames than 25 per second | the images stopped (camera node died) or the teleop paused |
| Takes start by themselves | the recorder found no keyboard. Run it in a normal interactive terminal |
| Training: `CUDA out of memory` | `--batch_size=4` |
| Training: `torch.cuda.is_available()` is `False` | the NVIDIA driver is missing or too old. `nvidia-smi` must work first |
| Arm stutters while a take saves | CPU overloaded: shorter takes, and close everything else |

---

## 7. Gaps to close

These are code changes, not procedure.

**Done:**

1. **Recorder timing (2026-12-17, commit `5aeb0343`).** `_RosSource.maybe_spin()` in
   [record.py](../src/robot_learning/humanoid_robot_learning/recording/record.py) called `spin_once` once per
   frame, so it read one message per frame while 80 or more arrived every second. It now reads every waiting
   message, up to 50 per frame. Measured with fake messages (30 Hz images, 50 and 100 Hz `ArmPose`):

   | | Image age | Frames with a new image | `ArmPose` age |
   |---|---|---|---|
   | Before | 0.36 s | 34% | 0.14–0.24 s |
   | After | 0.02–0.03 s | 97–98% | 0.01 s |

2. **Recorder arm side (2026-12-17, not committed yet).** `--arms right`.

**Before a big campaign:**

3. **Skip frames instead of exiting.** A frame with no `ArmPose` yet, or late gripper feedback, makes the
   recorder exit (`ValueError: Missing state or action`). The record loop catches that error only around reading
   the data, not around saving the frame. It should skip the frame and warn, as `record_gripper.py`'s comments
   already assume. Then `--gripper_state feedback` becomes usable, and the policy can tell from the joint
   angles whether it is holding something (section 1.4).
4. **Stale-camera check.** The recorder should skip frames, loudly, when the newest image is too old.
5. **Measured arm state.** Publish the measured pose and set `state_topic`, so `observation.state` is what
   the arm did, not what you asked for. Takes recorded before and after this change don't mix.

**Before running a policy on the arm:**

6. **A policy runner.** A script that runs the trained policy and publishes `ArmPose`, gripper included,
   through `joint_command`. It's real-arm code, so it goes through the hardware safety process and a review. The
   [joint-only guide, section 4](REAL_ARM_JOINT_ONLY_ACT.md#4-deploying-what-a-runner-must-do) lists what it
   must do. For this task, also:
   - take images from the **same camera node**, with the same calibration, camera settings and lighting;
   - refuse to start if no image has arrived recently, and stop if images stop;
   - start from the start pose of step 12, gripper open, with the pick area in view;
   - feed the policy its own last command as the joint angles and gripper, since that's what they were in
     training (section 1.4);
   - send the gripper closure as the policy outputs it: the eased closing of script A is already in the
     recorded actions;
   - predict again more often than every 4 s (`n_action_steps` below 100, e.g. 25–50), so it reacts to what the
     camera sees during the approach. On a CPU, compute the next chunk while the current one plays;
   - stop after one take's length, or at the done pose. Never loop.

---

## 8. Glossary

| Term | Meaning |
|---|---|
| **Action** | what was commanded at a frame: the targets the policy will learn to output |
| **ACT** | Action Chunking with Transformers, a standard imitation-learning policy in LeRobot |
| **ArmPose** | the ROS message carrying one arm's target angles (degrees) and gripper closure (0..1) |
| **Augmentation** | randomly changing training images (brightness, contrast…) so the policy copes with small scene changes |
| **Backlash** | slop in gears or joints: the reading depends on which way you approached an angle |
| **Calibration** | the numbers (`zero_offset`, `direction`, limits) that turn an encoder reading into a joint angle |
| **CAN** | the two-wire bus the motors share. `can_node` bridges it to ROS |
| **Closure** | how closed the gripper is: 0 open, 1 fully closed |
| **Demo / take / episode** | one recorded attempt at the task |
| **Encoder** | the sensor in a motor or servo that measures its angle |
| **E-stop** | the hardware switch that cuts motor power |
| **Exposure** | how long the camera collects light for one image. Longer is brighter, but blurs motion |
| **Frame** | one time step of a demo (1/25 s): observation + action |
| **Imitation learning** | training a policy to copy recorded demonstrations |
| **joint_command** | the node between teleop and motors: clamp, rate limit, squeeze limit, watchdog |
| **Leader / follower** | the hand-moved copy arm / the real arm that copies it |
| **LeRobot** | Hugging Face's library and dataset format for robot learning |
| **Normalization** | rescaling each value as `(value − mean) / std` before training |
| **Observation / state** | what the robot sensed at a frame: joint angles, gripper, camera image |
| **Pick area** | the taped rectangle the object starts in. The policy only works inside it |
| **Policy** | the network that maps observations to actions |
| **Rectify** | remove the lens distortion from an image, so straight edges look straight |
| **Schema** | the YAML that defines what a dataset contains: joints, cameras, topics, fps |
| **Session** | one run of the recorder: a numbered folder of takes |
| **Squeeze** | the torque the gripper keeps pushing with once its fingers stop on an object |
| **Teleop** | controlling the robot remotely, here through the leader arm |
| **URDF** | the robot's model file. Its zero is the hanging pose |
| **Watchdog** | the checks that fault and stop the arm when torque, tracking error or feedback goes wrong |
| **Wrist camera** | a camera mounted at the hand. It moves with the arm, unlike a fixed scene ("ego") camera |
