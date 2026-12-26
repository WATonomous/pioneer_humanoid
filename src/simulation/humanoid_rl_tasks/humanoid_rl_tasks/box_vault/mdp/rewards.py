"""Box vault rewards: get to the far side of the box, then stand there.

Positions are relative to the env origin: the robot starts at x = 0 facing +x, the box follows, then the goal.
"""
from __future__ import annotations

import torch

from isaaclab.managers import ManagerTermBase

from .box_terrain import BOX_DEPTH, BOX_DISTANCE, BOX_MAX_HEIGHT
from .terminations import head_contact, head_hit

NEAR_FACE = BOX_DISTANCE
FAR_FACE = BOX_DISTANCE + BOX_DEPTH
GOAL_X = FAR_FACE + 0.8         # m: where to end up
PASSED_X = FAR_FACE + 0.3       # m: the base is past the box from here on
STAND_HEIGHT = 0.84             # m: base height when standing

__all__ = ["NEAR_FACE", "FAR_FACE", "GOAL_X", "PASSED_X", "STAND_HEIGHT",
           "base_position", "passed_box", "goal_progress", "ClimbHeight", "RecoverPastBox",
           "StandPastBox", "upper_posture", "head_touch",
           "motion_measures", "calm_progress", "hard_landing"]


def base_position(env, asset_name: str = "robot") -> torch.Tensor:
    return env.scene[asset_name].data.root_pos_w - env.scene.env_origins


def passed_box(env, asset_name: str = "robot") -> torch.Tensor:
    """Past the box, upright and standing (not lying or crouched on the floor)."""
    pos = base_position(env, asset_name)
    upright = env.scene[asset_name].data.projected_gravity_b[:, 2] < -0.85
    return (pos[:, 0] > PASSED_X) & (pos[:, 2] > 0.65) & upright


def goal_progress(env, max_speed: float = 0.6, asset_name: str = "robot") -> torch.Tensor:
    """Speed towards the goal (negative moving away), capped, and fading out within 0.3 m of it."""
    to_goal = -base_position(env, asset_name)[:, :2]
    to_goal[:, 0] += GOAL_X
    distance = to_goal.norm(dim=1)
    velocity = env.scene[asset_name].data.root_lin_vel_w[:, :2]
    speed = (velocity * to_goal).sum(dim=1) / distance.clamp(min=1.0e-3)
    return speed.clamp(-max_speed, max_speed) * (distance / 0.3).clamp(max=1.0)


def motion_measures(env, torso_cfg, arm_cfg) -> torch.Tensor:
    """(N, 4), all 0 when still: torso spin (rad/s squared), base lean (sine squared), arm joint speeds (squared, summed)
    and the change in the motor commands since the last step (squared, summed)."""
    data = env.scene[torso_cfg.name].data
    spin = data.body_ang_vel_w[:, torso_cfg.body_ids[0]].square().sum(dim=1)
    lean = data.projected_gravity_b[:, :2].square().sum(dim=1)
    arms = data.joint_vel[:, arm_cfg.joint_ids].square().sum(dim=1)
    jerk = (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=1)
    return torch.stack((spin, lean, arms, jerk), dim=1)


def calm_progress(env, scales, torso_cfg, arm_cfg, max_speed: float = 0.4, floor: float = 0.3) -> torch.Tensor:
    """goal_progress, paid in full only when calm: a gain is multiplied by ``floor`` (wild) to 1 (still). Each of the
    motion_measures counts equally, relative to its entry in ``scales``. Moving away from the goal is not discounted."""
    scale = torch.tensor(scales, device=env.device)
    calm = torch.exp(-(motion_measures(env, torso_cfg, arm_cfg) / scale).mean(dim=1))
    progress = goal_progress(env, max_speed)
    return torch.where(progress > 0.0, progress * (floor + (1.0 - floor) * calm), progress)


def hard_landing(env, sensor_cfg, limit: float = 1.2, cap: float = 4.0, asset_name: str = "robot") -> torch.Tensor:
    """How far each foot's ground force exceeds ``limit`` times the robot's weight (in weights, summed over the feet,
    each at most ``cap``). Standing on one foot is 1 weight, so only landing hard or stamping costs."""
    weight = env.scene[asset_name].data.default_mass.sum(dim=1).to(env.device) * 9.81
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids]
    peak = forces.norm(dim=-1).max(dim=1)[0]
    return (peak / weight.unsqueeze(1) - limit).clamp(0.0, cap).sum(dim=1)


class ClimbHeight(ManagerTermBase):
    """Around the box only: pays for each new best in how far the base has risen above standing, as a share of the box's
    height. Over an episode it sums to at most 1 (times the weight), so staying up on the box earns nothing more."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.best = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.best[slice(None) if env_ids is None else env_ids] = 0.0

    def __call__(self, env, box_name: str = "box", asset_name: str = "robot") -> torch.Tensor:
        pos = base_position(env, asset_name)
        box_z = env.scene[box_name].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        box_height = box_z + BOX_MAX_HEIGHT / 2
        near = (pos[:, 0] > NEAR_FACE - 0.4) & (pos[:, 0] < FAR_FACE + 0.2)
        share = ((pos[:, 2] - STAND_HEIGHT) / box_height).clamp(0.0, 1.0) * near
        gain = (share - self.best).clamp(min=0.0)
        self.best += gain
        return gain / env.step_dt       # the reward manager multiplies by step_dt


class _Budgeted(ManagerTermBase):
    """A per-step reward (0 to 1) that pays at most ``max_seconds`` worth per episode, so that getting there sooner earns
    no more than getting there later."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.paid = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        self.paid[slice(None) if env_ids is None else env_ids] = 0.0

    def pay(self, value: torch.Tensor, max_seconds: float) -> torch.Tensor:
        value = torch.minimum(value, (max_seconds - self.paid).clamp(min=0.0) / self._env.step_dt)
        self.paid += value * self._env.step_dt
        return value


class RecoverPastBox(_Budgeted):
    def __call__(self, env, max_seconds: float = 2.0, min_height: float = 0.4, asset_name: str = "robot") -> torch.Tensor:
        return self.pay(_recovery(env, min_height, asset_name), max_seconds)


class StandPastBox(_Budgeted):
    def __call__(self, env, max_seconds: float = 2.0, asset_name: str = "robot") -> torch.Tensor:
        return self.pay(_standing(env, asset_name), max_seconds)


def _recovery(env, min_height: float, asset_name: str) -> torch.Tensor:
    """Past the box: how upright times how high (0 to 1), so there is a slope from a sprawl up to standing."""
    past = base_position(env, asset_name)[:, 0] > PASSED_X
    upright = (-env.scene[asset_name].data.projected_gravity_b[:, 2]).clamp(0.0, 1.0)
    height = ((base_position(env, asset_name)[:, 2] - min_height) / (STAND_HEIGHT - min_height)).clamp(0.0, 1.0)
    return past * upright.square() * height


def _standing(env, asset_name: str) -> torch.Tensor:
    """Past the box and standing: the slower and more level, the higher (0 to 1)."""
    data = env.scene[asset_name].data
    speed = data.root_lin_vel_w[:, :2].square().sum(dim=1)
    tilt = data.projected_gravity_b[:, :2].square().sum(dim=1)
    height = (base_position(env, asset_name)[:, 2] - STAND_HEIGHT).square()
    return passed_box(env, asset_name) * torch.exp(-speed / 0.25 - tilt / 0.1 - height / 0.02)


def upper_posture(env, asset_cfg, past_scale: float = 3.0) -> torch.Tensor:
    """How far the waist, neck and arms are from their resting pose (rad, summed), ``past_scale`` times as much once past
    the box: balancing with the arms on the way over is fine, standing with them raised is not."""
    data = env.scene[asset_cfg.name].data
    error = (data.joint_pos[:, asset_cfg.joint_ids] - data.default_joint_pos[:, asset_cfg.joint_ids]).abs().sum(dim=1)
    return error * torch.where(base_position(env, asset_cfg.name)[:, 0] > PASSED_X, past_scale, 1.0)


def head_touch(env, sensor_cfg, asset_cfg, max_height: float = 1.05) -> torch.Tensor:
    """The head touched by the robot's own arm (contact while too high to be the floor or the box)."""
    return (head_contact(env, sensor_cfg) & ~head_hit(env, sensor_cfg, asset_cfg, max_height)).float()
