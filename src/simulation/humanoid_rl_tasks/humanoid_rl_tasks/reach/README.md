# Pioneer whole-body reaching

![Four robots reaching; blue: the left hand's target, orange: the right hand's](reach.gif)

The whole-body humanoid with grippers stands in place and puts both hands on two target points at once, while the legs
keep its balance. One policy drives 25 joints: 12 leg, waist yaw and 6 per arm (neck and jaws are fixed). Robot config:
`WHOLE_BODY_GRIPPER_CFG` in `pioneer_humanoid/whole_body.py`. The leg motors are the measured ones (`leg_motors.py`); arm
and waist limits are the URDF's, their gains were chosen for training and are not measured.

In the `simulation_isaac` container, from `$HUMANOID_ROOT`:

```bash
rl-train --task=Isaac-Reach-PioneerWholeBody-v0 --headless          # 3000 iterations, ~1 h on an RTX 4090
rl-play --task=Isaac-Reach-PioneerWholeBody-Play-v0 --num_envs 1 --video --checkpoint models/pioneer_whole_body_reach/model_2999.pt
```

## Targets

Every 4 s each hand gets a new point, uniform in a box in front of the robot: 20-55 cm forward, 10-50 cm out to the
hand's own side, 65-145 cm above the ground. The box is fixed in the world where the robot stood at the start of the
episode, so leaning or stepping does not carry the targets along. The point that has to get there is the one between the
jaws. Position only: the hand's orientation is free.

## Results

`models/pioneer_whole_body_reach/model_2999.pt`, from `eval_policy.py`: 512 robots, one 20 s episode each (5 target
pairs), no sensor noise. "Settled" is the last second before the next target, over the robots that did not fall.

| | no shoves | 0.5 m/s shove, random direction, every 5 s (two seeds) |
|---|---|---|
| stayed up for 20 s | 100% | 93.2%, 93.6% |
| settled hand error, median | 0.4 cm | 0.4 cm |
| settled hand error, 95th percentile | 0.7 cm | 0.9 cm |
| both hands within 3 cm | 100% | 99.5%, 99.6% |
| a foot moved from its start, median / max | 1.3 / 6.7 cm | 5 / 67 cm (it steps to catch itself) |

The training run was interrupted after iteration 2500 and resumed from that checkpoint for the last 500.

## Rewards

| Term | Weight | What |
|---|---|---|
| `hands_coarse` | 1.0 | 1 - tanh(error / 25 cm), mean of both hands: a direction from anywhere |
| `hands_fine` | 1.5 | exp(-(error / 5 cm)²), mean of both hands: precision |
| `fall` | -200 | terminated: base below 0.5 m or tilted over about 45° |
| `feet_in_air` | -0.5 | feet (0-2) off the ground |
| `feet_slide`, `feet_flat` | -0.5, -1.0 | sliding or tilted planted feet |
| `upright` | -1.0 | squared base tilt |
| `hip_deviation`, `waist_deviation` | -0.1 | hip abduction and yaw, waist yaw away from default |
| the rest | | joint limits, base and joint motion, leg torque, action rate (`reach_env_cfg.py`) |

Training shoves each robot every 4-6 s, changing its velocity by up to 0.5 m/s in x and y. An early
300-iteration policy trained without shoves reached about as well, but only 47.5% of its robots stayed up in the shove test.

## Policy interface

50 Hz. Observation (96): base linear and angular velocity (3 + 3), projected gravity (3), each target from the base (left
then right, 6), how far each hand still has to go (left then right, 6), joint positions minus default (25), joint
velocities (25), last action (25); all vectors in the base frame. The network normalises its inputs itself. Action (25):
joint target = default + scale · action, scale 0.25 for legs and waist, 0.5 for arms. Joint order: `Hip_F_L Hip_F_R
waist_yaw Hip_A_L Hip_A_R joint1 joint1L Hip_R_L Hip_R_R joint2 joint2l Knee_L Knee_R joint3 joint3l Ankle_P_L Ankle_P_R
joint4 joint4l Ankle_R_L Ankle_R_R joint5 joint5l joint6 joint6l` (arm joints ending in L or l are the left arm's).

## Limits

- Simulation only, and not checked in a second simulator.
- The arms can pass through the body: self-collision is off.
- The policy sees the robot's true linear velocity plus noise; a real robot has to estimate it.

## Scripts

In `scripts/`; the first three run with `isaaclab.sh -p`.

- `check_robot.py`: does the robot stand on its PD gains alone, in four arm poses?
- `check_env.py`: smoke test of the targets, rewards and 300 random steps.
- `eval_policy.py model.pt [rollout.npz] [--push 0.5]`: the numbers above.
- `render_rollout.py rollout.npz out.mp4`: draws a recorded rollout with MuJoCo (plain Python with `mujoco` and
  `imageio[ffmpeg]`), for machines where Isaac Sim cannot render.
