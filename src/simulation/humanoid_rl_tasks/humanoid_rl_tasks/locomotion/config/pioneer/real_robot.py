"""What the real robot's sensors and motors do that a clean simulation doesn't, for the flat walking tasks (as
pollen-robotics/microduck_rl's walking task does it).

Policy inputs come only from the IMU and the joint encoders, with their errors; the critic, which runs only in training,
sees the true values and also the base's linear velocity, which no sensor measures:

- IMU: readings 0-1 policy steps (0-20 ms) late, and the IMU mounted up to 6 deg off the base frame (one random rotation
  per robot, for both angular velocity and gravity);
- encoders: each joint's zero off by up to +-0.015 rad (constant per robot);
- motors: each command reaches the joint 0-4 physics steps (0-20 ms) late. The whole-body robot's joints also get Coulomb
  friction here; the leg-only robot's already have it, in the physics (pioneer_humanoid/leg_motors.py).

Microduck's sensor values are kept. Its motor delay (3-6 steps) and friction (+-10 %) are measured on its own servos; the
delay and friction here are guesses to replace with measurements of ours (bench step and constant-speed tests).
"""
from __future__ import annotations

import copy
import math
import re
from collections.abc import Sequence

import isaaclab.utils.math as math_utils
import isaaclab_tasks.manager_based.locomotion.velocity.mdp as mdp
import torch
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.managers import ActionTerm, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.utils.modifiers import ModifierBase, ModifierCfg

IMU_DELAY_STEPS = (0, 1)        # policy steps (20 ms)
IMU_MOUNT_MAX_DEG = 6.0
ENCODER_BIAS = (-0.015, 0.015)  # rad
MOTOR_DELAY_STEPS = (0, 4)      # physics steps (5 ms); guess, to measure
# whole-body robot only: N m of Coulomb friction per joint, drawn per robot and episode: up to about 1 % of each joint's peak torque; guess, to measure
COULOMB_FRICTION = {"Hip_F_.*": (0.0, 2.0), "Knee_.*": (0.0, 2.0), "Hip_A_.*": (0.0, 1.2), "Hip_R_.*": (0.0, 0.6),
                    "Ankle_.*": (0.0, 0.6)}


def _imu_mount(env, max_angle_deg: float) -> torch.Tensor:
    """Each robot's IMU mounting error: a rotation of up to max_angle_deg about a random axis, drawn once."""
    quat = getattr(env, "_imu_mount_quat", None)
    if quat is None:
        axis = torch.randn(env.num_envs, 3, device=env.device)
        axis = axis / axis.norm(dim=-1, keepdim=True)
        angle = torch.rand(env.num_envs, device=env.device) * math.radians(max_angle_deg)
        quat = env._imu_mount_quat = math_utils.quat_from_angle_axis(angle, axis)
    return quat


def imu_ang_vel(env, max_angle_deg: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """The base's angular velocity as a gyro mounted slightly off the base frame reads it."""
    return math_utils.quat_apply_inverse(_imu_mount(env, max_angle_deg), env.scene[asset_cfg.name].data.root_ang_vel_b)


def imu_projected_gravity(env, max_angle_deg: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Gravity's direction in the frame of an IMU mounted slightly off the base frame."""
    return math_utils.quat_apply_inverse(_imu_mount(env, max_angle_deg), env.scene[asset_cfg.name].data.projected_gravity_b)


def joint_pos_rel_encoder_bias(env, bias_range: tuple[float, float], asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Joint positions minus default as encoders with a small calibration error read them (one offset per robot and joint)."""
    pos = mdp.joint_pos_rel(env, asset_cfg)
    bias = getattr(env, "_encoder_bias", None)
    if bias is None or bias.shape != pos.shape:
        bias = env._encoder_bias = math_utils.sample_uniform(bias_range[0], bias_range[1], pos.shape, env.device)
    return pos + bias


class ObservationDelay(ModifierBase):
    """Delays an observation by a whole number of policy steps, drawn per robot at each reset from params["lag_steps"]."""

    def __init__(self, cfg: ModifierCfg, data_dim: tuple[int, ...], device: str) -> None:
        super().__init__(cfg, data_dim, device)
        self._lag_steps = cfg.params["lag_steps"]
        self._buffer = DelayBuffer(max(self._lag_steps[1], 1), data_dim[0], device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None):
        n = self._data_dim[0] if env_ids is None else len(env_ids)
        lag = torch.randint(self._lag_steps[0], self._lag_steps[1] + 1, (n,), dtype=torch.int, device=self._device)  # DelayBuffer's dtype
        self._buffer.set_time_lag(lag, env_ids)
        self._buffer.reset(env_ids)

    def __call__(self, data: torch.Tensor, **params) -> torch.Tensor:
        return self._buffer.compute(data)


class RealMotorJointPositionAction(JointPositionAction):
    """Joint position targets that reach the joints delay_steps physics steps late (drawn per robot at each reset), with
    Coulomb friction (N m, drawn per robot, joint and reset from coulomb_friction) applied as a torque against the joint's
    velocity. The PD drive stays PhysX's implicit one; the friction goes in as its feed-forward torque."""

    cfg: RealMotorJointPositionActionCfg

    def __init__(self, cfg: RealMotorJointPositionActionCfg, env) -> None:
        super().__init__(cfg, env)
        self._delay = DelayBuffer(max(cfg.delay_steps[1], 1), self.num_envs, self.device)
        self._friction_range = torch.zeros(self.action_dim, 2, device=self.device)
        for i, name in enumerate(self._joint_names):
            for pattern, bounds in cfg.coulomb_friction.items():
                if re.fullmatch(pattern, name):
                    self._friction_range[i] = torch.tensor(bounds, device=self.device)
                    break
        self._friction = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self.reset()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        n = self.num_envs if env_ids is None else len(env_ids)
        lag = torch.randint(self.cfg.delay_steps[0], self.cfg.delay_steps[1] + 1, (n,), dtype=torch.int, device=self.device)
        self._delay.set_time_lag(lag, env_ids)
        self._delay.reset(env_ids)
        lo, hi = self._friction_range[:, 0], self._friction_range[:, 1]
        self._friction[slice(None) if env_ids is None else env_ids] = lo + torch.rand(n, self.action_dim, device=self.device) * (hi - lo)

    def apply_actions(self):
        # called every physics step: the delay counts physics steps
        self._asset.set_joint_position_target(self._delay.compute(self.processed_actions), joint_ids=self._joint_ids)
        vel = self._asset.data.joint_vel[:, self._joint_ids]
        # smoothed sign of the velocity, so a joint at rest isn't kicked back and forth
        self._asset.set_joint_effort_target(-self._friction * torch.tanh(vel / self.cfg.friction_velocity), joint_ids=self._joint_ids)


@configclass
class RealMotorJointPositionActionCfg(JointPositionActionCfg):
    class_type: type[ActionTerm] = RealMotorJointPositionAction

    delay_steps: tuple[int, int] = (0, 0)
    """Range of the command delay, in physics steps (inclusive)."""
    coulomb_friction: dict[str, tuple[float, float]] = {}
    """Joint name regex -> range of its Coulomb friction (N m). Joints not listed have none."""
    friction_velocity: float = 0.05
    """Joint speed (rad/s) at which the friction reaches about 76 % of its full value (tanh smoothing)."""


def apply(cfg) -> None:
    """Make the policy see what the real robot measures and drive motors like the real ones; the critic sees the truth.

    Call at the end of the task's __post_init__, once the policy's observations and the joint action are final."""
    obs = cfg.observations
    obs.critic = copy.deepcopy(obs.policy)  # rsl_rl gives its critic an env group named "critic" when there is one
    obs.critic.enable_corruption = False
    policy = obs.policy
    policy.base_lin_vel = None
    policy.base_ang_vel.func, policy.base_ang_vel.params = imu_ang_vel, {"max_angle_deg": IMU_MOUNT_MAX_DEG}
    policy.projected_gravity.func, policy.projected_gravity.params = imu_projected_gravity, {"max_angle_deg": IMU_MOUNT_MAX_DEG}
    for term in (policy.base_ang_vel, policy.projected_gravity):
        term.modifiers = [*(term.modifiers or []), ModifierCfg(func=ObservationDelay, params={"lag_steps": IMU_DELAY_STEPS})]
    policy.joint_pos.func = joint_pos_rel_encoder_bias
    policy.joint_pos.params = {**policy.joint_pos.params, "bias_range": ENCODER_BIAS}

    action = cfg.actions.joint_pos
    cfg.actions.joint_pos = RealMotorJointPositionActionCfg(
        asset_name=action.asset_name, joint_names=action.joint_names, scale=action.scale, use_default_offset=action.use_default_offset,
        preserve_order=action.preserve_order, delay_steps=MOTOR_DELAY_STEPS,
    )
