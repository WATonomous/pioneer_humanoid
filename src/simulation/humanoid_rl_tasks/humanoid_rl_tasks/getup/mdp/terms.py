"""Observations, rewards and terminations of get-up tracking (ACP stage 1), all reading the MotionCommand.

Rewards are the paper's Table 3 (stage 1) with its kernel widths: sigma_p 0.5 m, sigma_r 1 rad, sigma_v 1 m/s,
sigma_w 3 rad/s, sigma_q 2 rad, sigma_qd 10 rad/s, sigma_c 1 m; chi_mov = 1[|v_ref| > 0.1] gates the position terms
(the reference's position is only tracked while it moves).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .motion_command import MotionCommand


def _cmd(env: ManagerBasedRLEnv, name: str = "motion") -> MotionCommand:
    return env.command_manager.get_term(name)


# ---- observations ---------------------------------------------------------------------------------------------------
def contact_targets(env, command_name: str = "motion"):
    """(n, 3G) the contact targets relative to the base in its yaw frame, zero where invalid"""
    c = _cmd(env, command_name)
    tgt, ok = c.ref_target
    return (c.to_base_yaw(tgt) * ok[..., None]).flatten(1)


def contact_target_flags(env, command_name: str = "motion"):
    return _cmd(env, command_name).ref_target[1].float()


def goal(env, command_name: str = "motion"):
    return _cmd(env, command_name).command


def ref_dof_pos(env, command_name: str = "motion"):
    return _cmd(env, command_name).ref_dof_pos


def ref_dof_vel(env, command_name: str = "motion"):
    return _cmd(env, command_name).ref_dof_vel


def ref_root_vel_b(env, command_name: str = "motion"):
    """the reference root's linear and angular velocity in the robot's base frame (6)"""
    c = _cmd(env, command_name)
    q = c.robot.data.root_quat_w
    return torch.cat([math_utils.quat_apply_inverse(q, c.ref_root_lin_vel), math_utils.quat_apply_inverse(q, c.ref_root_ang_vel)], -1)


def ref_root_pose_error(env, command_name: str = "motion"):
    """the reference root relative to the robot's base (3, base yaw frame) and the reference's gravity in the base frame (3)"""
    c = _cmd(env, command_name)
    rel = c.to_base_yaw(c.ref_root_pos[:, None])[:, 0]
    g_ref_b = math_utils.quat_apply_inverse(c.robot.data.root_quat_w,
                                            math_utils.quat_apply(c.ref_root_quat, c.robot.data.GRAVITY_VEC_W))
    return torch.cat([rel, g_ref_b], -1)


def ref_body_pos(env, command_name: str = "motion"):
    """(n, 3G) the reference group points relative to the base, yaw frame"""
    c = _cmd(env, command_name)
    return c.to_base_yaw(c.ref_body_pos).flatten(1)


def ref_contact(env, command_name: str = "motion"):
    return _cmd(env, command_name).ref_contact.float()


def phase(env, command_name: str = "motion"):
    return _cmd(env, command_name).phase[:, None]


# ---- rewards ----------------------------------------------------------------------------------------------------------
def _moving(c):
    return (c.ref_root_lin_vel.norm(dim=-1) > 0.1).float()


def track_base_pos(env, command_name: str = "motion", sigma_p: float = 0.5, sigma_r: float = 1.0):
    c = _cmd(env, command_name)
    dp = (c.robot.data.root_pos_w - c.ref_root_pos).square().sum(-1)
    dth = math_utils.quat_error_magnitude(c.robot.data.root_quat_w, c.ref_root_quat)
    return torch.exp(-_moving(c) * dp / sigma_p**2 - dth.square() / sigma_r**2)


def track_base_vel(env, command_name: str = "motion", sigma_v: float = 1.0, sigma_w: float = 3.0):
    c = _cmd(env, command_name)
    dv = (c.robot.data.root_lin_vel_w - c.ref_root_lin_vel).square().sum(-1)
    dw = (c.robot.data.root_ang_vel_w - c.ref_root_ang_vel).square().sum(-1)
    return torch.exp(-dv / sigma_v**2 - dw / sigma_w**2)


def track_joint_pos(env, command_name: str = "motion", sigma: float = 2.0):
    c = _cmd(env, command_name)
    return torch.exp(-math_utils.wrap_to_pi(c.robot.data.joint_pos - c.ref_dof_pos).square().sum(-1) / sigma**2)


def track_joint_vel(env, command_name: str = "motion", sigma: float = 10.0):
    c = _cmd(env, command_name)
    return torch.exp(-(c.robot.data.joint_vel - c.ref_dof_vel).square().sum(-1) / sigma**2)


def measured_contact(env, command_name: str, sensor_name: str, threshold: float):
    """(n, G) bool: any link of the group pushes on something with a vertical force above ``threshold`` (N)"""
    c = _cmd(env, command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    if not hasattr(sensor, "_group_ids"):
        sensor._group_ids = [sensor.find_bodies(links, preserve_order=True)[0]
                             for links in c.cfg.contact_groups.values()]
    fz = sensor.data.net_forces_w_history[..., 2].abs().amax(1)              # (n, bodies): max over the history
    return torch.stack([(fz[:, ids] > threshold).any(-1) for ids in sensor._group_ids], -1)


def track_contact_label(env, command_name: str = "motion", sensor_name: str = "contact_forces", threshold: float = 1.0):
    """mean over groups of c_meas * (2 c_ref - 1): +1 for a contact the reference has, -1 for one it doesn't"""
    c = _cmd(env, command_name)
    meas = measured_contact(env, command_name, sensor_name, threshold).float()
    return (meas * (2.0 * c.ref_contact.float() - 1.0)).mean(-1)


def track_contact_pos_base(env, command_name: str = "motion", sigma: float = 1.0):
    """the executed group points vs the reference's, each relative to its own root (yaw frame)"""
    c = _cmd(env, command_name)
    exe = c.to_base_yaw(c.body_pos())
    q_ref = math_utils.yaw_quat(c.ref_root_quat)
    rel = c.ref_body_pos - c.ref_root_pos[:, None]
    G = rel.shape[1]
    ref = math_utils.quat_apply_inverse(q_ref[:, None].expand(-1, G, 4).reshape(-1, 4), rel.reshape(-1, 3)).view(-1, G, 3)
    return torch.exp(-(exe - ref).square().sum(-1).sum(-1) / sigma**2)


def track_contact_pos_global(env, command_name: str = "motion", sigma: float = 1.0):
    c = _cmd(env, command_name)
    return torch.exp(-_moving(c) * (c.body_pos() - c.ref_body_pos).square().sum(-1).sum(-1) / sigma**2)


def action_rate_2nd(env):
    """|a_t - 2 a_{t-1} + a_{t-2}|^2 (keeps a_{t-2} on the env)"""
    am = env.action_manager
    prev2 = getattr(env, "_getup_prev2_action", None)
    if prev2 is None or prev2.shape != am.action.shape:
        prev2 = am.prev_action.clone()
    r = (am.action - 2.0 * am.prev_action + prev2).square().sum(-1)
    env._getup_prev2_action = am.prev_action.clone()
    return r


def dof_pos_limits_capped(env, cap: float = 30.0):
    a = env.scene["robot"]
    q, lim = a.data.joint_pos, a.data.soft_joint_pos_limits
    v = (lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)
    return v.sum(-1).clamp(max=cap)


# ---- terminations -----------------------------------------------------------------------------------------------------
def segment_end(env, command_name: str = "motion"):
    return _cmd(env, command_name).at_end


def tracking_lost(env, command_name: str = "motion", max_pos: float = 0.75, max_rot: float = 1.2):
    c = _cmd(env, command_name)
    dp = (c.robot.data.root_pos_w - c.ref_root_pos).norm(dim=-1)
    dth = math_utils.quat_error_magnitude(c.robot.data.root_quat_w, c.ref_root_quat)
    return (dp > max_pos) | (dth > max_rot)
