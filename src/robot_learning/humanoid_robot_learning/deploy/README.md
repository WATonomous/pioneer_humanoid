# Policies on the real arm

`real_arm.py` runs a LeRobot checkpoint on one real 8-DoF arm (7 joints + gripper) through `joint_command`. **It has not run on hardware yet**:
the arm isn't calibrated, and until it is, the runner refuses to start. Design and stages: [`docs/DEPLOYMENT_DESIGN.md`](../../../../docs/DEPLOYMENT_DESIGN.md).

## Rehearse without the robot

`rehearse.py` runs the real `real_arm.py --live` and the real `joint_command` node against the whole humanoid (`assets/pioneer_v2_humanoid`) in MuJoCo:

```bash
# ROS sourced, joint_command built (colcon build --packages-up-to joint_command) and sourced, `pip install mujoco`
export PYTHONPATH=src/robot_learning:src/pioneer_humanoid:$PYTHONPATH
python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/rehearsal                          # seed, home, small wave, hold
python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/rehearsal2 --scenario drop-motor   # also: ctrl-c, sudden-release
```

With `--scene` the humanoid stands at a task scene's table, with its wrist camera and an invented gripper config. Its shoulders are 15 cm
higher than the old rig's, so the table is on a 15 cm riser. `--policy` takes a checkpoint trained on this robot, or `expert`: the scene's
scripted demo, played back blind.

```bash
export PYTHONPATH=src/simulation/mujoco_scenes:$PYTHONPATH   # and scipy, for `expert`
python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/rehearsal3 --scene peg_insert --seed 6 --policy expert --gravity-ff \
    --max-s 17 --max-speed 120 --box 0
```

Scripted demos through `joint_command`, v2's left arm, one run each. Each solves its task in plain sim:

| Gains | Scene, seed | Result |
|---|---|---|
| Shipped | peg_insert 6 | Runaway fault within a second |
| Shipped | drawer_stow 5 | Runaway fault within a second |
| `--gravity-ff` | peg_insert 6 | **Solved** |
| `--gravity-ff` | drawer_stow 5 | Runaway fault after 8 s |

- **Seeds are picked:** the demos were written for the old sliding gripper. On v2's turning jaws they solve few layouts even in plain sim (peg_insert
  1 of 44, drawer_stow 2 of 7). The jaws are parallel only when closed, so they hold the 4 cm peg by an edge.
- `joint_command`'s gravity model is still the old arm's. In sim it is at most 0.6 N.m off v2's estimated masses.
- Calibrate the gripper's `lower_limit` a little below 0. At exactly 0, an open gripper reading -0.0 deg is outside its limits, and
  `joint_command` leaves it out for the whole run. The runner now refuses to start then.
- The head RealSense (`ego`) is at an estimated spot on v2's visor (`EGO_POS` in `mujoco_pioneer_v2.py`). Measure the real mount before making
  training data: a policy learns that exact viewpoint.
- Cameras need a GPU: on a CPU, rendering slows the simulation below real time and `joint_command` faults.

No trained policy has been rehearsed yet. Demos to train one: `synthetic_teleop.py --robot v2`; plain-sim score: `sim/evaluate.py --robot v2`.

The motors, calibration and masses in it are made up, so it tests the software, not the arm.

## On the arm

Every powered step: **hardware E-stop on the 48 V supply in reach**, arm clamped down, nothing in its way.

1. Calibrate all 7 joints and the gripper (`src/interfacing/ARM_BRINGUP.md`), again after every power-on. Zero is the arm hanging, elbow straight.
2. In `live_arm_mjviser.py`, move each joint by hand and check that it turns the same way on screen. **Nothing else catches a wrong direction**:
   the arm would follow its commands smoothly, mirrored.
3. Teleop the arm (`pioneer_leader_arm_teleop.py --target real`).
4. Dry run: `python3 -m humanoid_robot_learning.deploy.real_arm --policy <run>/checkpoints/last/pretrained_model`. It publishes nothing;
   compare its measured angles with the viewer.
5. One joint `active: true`, the rest `false`, the arm supported: `--policy wave --live --no-gripper`.
6. The whole arm, then the policy, with the default `--box 5 --max-speed 5`.

Ease the arm down during `[SEED]`; don't let go at once. At today's gains it hangs up to about 5 deg below its setpoint, and a sudden drop can make
`joint_command` report a runaway and limp the arm.

To stop: Ctrl-C holds the arm; support it, then Ctrl-C again. In an emergency use the E-stop, not the keyboard.

Each run saves `outputs/policy_runs/<time>/`: `meta.json` (settings, commit, both config files) and `steps.csv` with each joint's `wanted` (policy), `sent`
(after the box, limits and speed), `setpoint` (after `joint_command`) and `measured` angle.

## Angles

Everything here is in the command frame, `pioneer_bimanual_arm_8dof`'s angles. `pioneer_v2_humanoid` has another zero and four joints with the other
sign: convert with `pioneer_humanoid.pioneer_v2_arms`, never pass its angles on as they are.
