"""Observations, rewards, events and terminations for the get-up tasks. Rewards follow the ACP paper's Table 3."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .motion_command import MotionCommand


def _cmd(env: ManagerBasedRLEnv, name: str = "motion") -> MotionCommand:
    return env.command_manager.get_term(name)


def _track(c):
    """1 for tracking episodes, 0 for fall episodes (RecoverCommand)"""
    mode = getattr(c, "mode", None)
    return torch.ones(c.num_envs, device=c.device) if mode is None else (mode == 0).float()


def _fall(c):
    return 1.0 - _track(c)


# ---- observations ---------------------------------------------------------------------------------------------------


def contact_targets(env, command_name: str = "motion"):
    """contact targets in the base yaw frame, zero where invalid"""
    c = _cmd(env, command_name)
    tgt, ok = c.ref_target
    return (c.to_base_yaw(tgt, odom=True) * ok[..., None]).flatten(1)


def contact_target_flags(env, command_name: str = "motion"):
    return _cmd(env, command_name).ref_target[1].float()


def goal(env, command_name: str = "motion"):
    return _cmd(env, command_name).command


def ref_dof_pos(env, command_name: str = "motion"):
    c = _cmd(env, command_name)
    return c.ref_dof_pos * _track(c)[:, None]


def ref_dof_vel(env, command_name: str = "motion"):
    c = _cmd(env, command_name)
    return c.ref_dof_vel * _track(c)[:, None]


def ref_root_vel_b(env, command_name: str = "motion"):
    """reference root linear and angular velocity in the base frame"""
    c = _cmd(env, command_name)
    q = c.robot.data.root_quat_w
    v = torch.cat([math_utils.quat_apply_inverse(q, c.ref_root_lin_vel), math_utils.quat_apply_inverse(q, c.ref_root_ang_vel)], -1)
    return v * _track(c)[:, None]


def ref_root_pose_error(env, command_name: str = "motion"):
    """reference root position (base yaw frame) and gravity (base frame); in fall episodes the height to rise and upright"""
    c = _cmd(env, command_name)
    rel = c.to_base_yaw(c.ref_root_pos[:, None])[:, 0]
    g_ref_b = math_utils.quat_apply_inverse(c.robot.data.root_quat_w,
                                            math_utils.quat_apply(c.ref_root_quat, c.robot.data.GRAVITY_VEC_W))
    out = torch.cat([rel, g_ref_b], -1)
    if hasattr(c, "stand_error"):
        tgt = torch.cat([torch.zeros_like(rel[:, :2]), c.stand_error()[:, None], c.robot.data.GRAVITY_VEC_W], -1)
        out = torch.where((_fall(c) > 0)[:, None], tgt, out)
    return out


def ref_body_pos(env, command_name: str = "motion"):
    """reference contact-group points in the base yaw frame"""
    c = _cmd(env, command_name)
    return c.to_base_yaw(c.ref_body_pos).flatten(1) * _track(c)[:, None]


def ref_contact(env, command_name: str = "motion"):
    c = _cmd(env, command_name)
    return c.ref_contact.float() * _track(c)[:, None]


def phase(env, command_name: str = "motion"):
    """segment phase; -1 in fall episodes"""
    c = _cmd(env, command_name)
    return torch.where(_track(c) > 0, c.phase, -torch.ones_like(c.phase))[:, None]


# ---- rewards ----------------------------------------------------------------------------------------------------------


def _moving(c):
    return (c.ref_root_lin_vel.norm(dim=-1) > 0.1).float()


def track_base_pos(env, command_name: str = "motion", sigma_p: float = 0.5, sigma_r: float = 1.0):
    c = _cmd(env, command_name)
    dp = (c.robot.data.root_pos_w - c.ref_root_pos).square().sum(-1)
    dth = math_utils.quat_error_magnitude(c.robot.data.root_quat_w, c.ref_root_quat)
    return (torch.exp(-_moving(c) * dp / sigma_p**2 - dth.square() / sigma_r**2)) * _track(c)


def track_base_vel(env, command_name: str = "motion", sigma_v: float = 1.0, sigma_w: float = 3.0):
    c = _cmd(env, command_name)
    dv = (c.robot.data.root_lin_vel_w - c.ref_root_lin_vel).square().sum(-1)
    dw = (c.robot.data.root_ang_vel_w - c.ref_root_ang_vel).square().sum(-1)
    return (torch.exp(-dv / sigma_v**2 - dw / sigma_w**2)) * _track(c)


def track_joint_pos(env, command_name: str = "motion", sigma: float = 2.0):
    c = _cmd(env, command_name)
    return (torch.exp(-math_utils.wrap_to_pi(c.robot.data.joint_pos - c.ref_dof_pos).square().sum(-1) / sigma**2)) * _track(c)


def track_joint_vel(env, command_name: str = "motion", sigma: float = 10.0):
    c = _cmd(env, command_name)
    return (torch.exp(-(c.robot.data.joint_vel - c.ref_dof_vel).square().sum(-1) / sigma**2)) * _track(c)


def measured_contact(env, command_name: str, sensor_name: str, threshold: float):
    """per contact group: vertical force above threshold (N) on any of its links"""
    c = _cmd(env, command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    if not hasattr(sensor, "_group_ids"):
        sensor._group_ids = [sensor.find_bodies(links, preserve_order=True)[0]
                             for links in c.cfg.contact_groups.values()]
    fz = sensor.data.net_forces_w_history[..., 2].abs().amax(1)
    return torch.stack([(fz[:, ids] > threshold).any(-1) for ids in sensor._group_ids], -1)


def track_contact_label(env, command_name: str = "motion", sensor_name: str = "contact_forces", threshold: float = 1.0):
    """+1 per group in contact where the reference is, -1 where it isn't; mean over groups"""
    c = _cmd(env, command_name)
    meas = measured_contact(env, command_name, sensor_name, threshold).float()
    return ((meas * (2.0 * c.ref_contact.float() - 1.0)).mean(-1)) * _track(c)


def track_contact_pos_base(env, command_name: str = "motion", sigma: float = 1.0):
    """group points vs the reference's, each relative to its own root"""
    c = _cmd(env, command_name)
    exe = c.to_base_yaw(c.body_pos())
    q_ref = math_utils.yaw_quat(c.ref_root_quat)
    rel = c.ref_body_pos - c.ref_root_pos[:, None]
    G = rel.shape[1]
    ref = math_utils.quat_apply_inverse(q_ref[:, None].expand(-1, G, 4).reshape(-1, 4), rel.reshape(-1, 3)).view(-1, G, 3)
    return (torch.exp(-(exe - ref).square().sum(-1).sum(-1) / sigma**2)) * _track(c)


def track_contact_pos_global(env, command_name: str = "motion", sigma: float = 1.0):
    c = _cmd(env, command_name)
    return (torch.exp(-_moving(c) * (c.body_pos() - c.ref_body_pos).square().sum(-1).sum(-1) / sigma**2)) * _track(c)


class action_rate_2nd(ManagerTermBase):
    """|a_t - 2 a_{t-1} + a_{t-2}|^2, history cleared on reset"""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.a1 = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        self.a2 = torch.zeros_like(self.a1)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.a1[ids] = 0.0
        self.a2[ids] = 0.0

    def __call__(self, env):
        a = env.action_manager.action
        r = (a - 2.0 * self.a1 + self.a2).square().sum(-1)
        self.a2[:] = self.a1
        self.a1[:] = a
        return r


def dof_vel_limits(env, ratio: float = 0.9):
    """sum_j min(1, [|qd_j| - ratio qd_max_j]+)"""
    a = env.scene["robot"]
    # soft_joint_vel_limits: the actuators' velocity_limit, here the motors' no-load speeds
    return ((a.data.joint_vel.abs() - ratio * a.data.soft_joint_vel_limits).clamp(min=0).clamp(max=1.0)).sum(-1)


def torque_margin(env, ratio: float = 0.6):
    """summed share of each motor's peak torque used beyond ``ratio``"""
    a = env.scene["robot"]
    return (a.data.applied_torque.abs() / a.data.joint_effort_limits - ratio).clamp(min=0).sum(-1)


def contact_acc(env, command_name: str = "motion", cap: float = 1.0e4):
    """summed contact-group accelerations, capped"""
    c = _cmd(env, command_name)
    acc = c.robot.data.body_lin_acc_w
    return torch.stack([acc[:, ids].mean(1).norm(dim=-1) for ids in c.group_body_ids], -1).sum(-1).clamp(max=cap)


def dof_pos_limits_capped(env, cap: float = 30.0):
    a = env.scene["robot"]
    q, lim = a.data.joint_pos, a.data.soft_joint_pos_limits
    v = (lim[..., 0] - q).clamp(min=0) + (q - lim[..., 1]).clamp(min=0)
    return v.sum(-1).clamp(max=cap)


# ---- get-up rewards (fall episodes) ----------------------------------------------------------------------------------


def _standing_height(c, tol: float = 0.2):
    return (c.stand_error().abs() < tol).float()


def _goal_xy(c):
    """vector and distance to the goal (where the fall episode started)"""
    v = c.origin_xy - c.robot.data.root_pos_w[:, :2]
    return v, v.norm(dim=-1)


def move2goal(env, command_name: str = "motion", near: float = 0.5, min_speed: float = 0.1, vmax: float = 2.0,
              min_rise: float = 0.1, tol: float = 0.2):
    """far from the goal: moving toward it; near it: rising (or at standing height)"""
    c = _cmd(env, command_name)
    v, d = _goal_xy(c)
    g_xy = (d < near).float()
    vel = c.robot.data.root_lin_vel_w[:, :2]
    toward = (vel * v).sum(-1) / d.clamp(min=1e-6)
    g_v = ((toward > min_speed) & (vel.norm(dim=-1) <= vmax)).float()
    dz = c.stand_error()
    g_z = ((c.robot.data.root_lin_vel_w[:, 2] * torch.sign(dz) > min_rise) | (dz.abs() < tol)).float()
    return ((1 - g_xy) * g_v + g_xy * g_z) * _fall(c)


def standatgoal(env, command_name: str = "motion", sensor_name: str = "contact_forces", tol: float = 0.2,
                near: float = 0.5, threshold: float = 1.0):
    """near the goal at standing height: both feet down, upright, close to the standing pose (no heading term)"""
    c = _cmd(env, command_name)
    meas = measured_contact(env, command_name, sensor_name, threshold)
    groups = list(c.cfg.contact_groups)
    feet = meas[:, [groups.index("l_foot"), groups.index("r_foot")]].float()
    d_foot = 1.0 - feet.mean(-1)
    d_tilt = 1.0 - c.robot.data.projected_gravity_b[:, 2].square()
    d_q = (c.robot.data.joint_pos - c.robot.data.default_joint_pos).abs().mean(-1)
    g_xy = (_goal_xy(c)[1] < near).float()
    return g_xy * _standing_height(c, tol) * torch.exp(-(d_foot + d_tilt + d_q) / 3.0) * _fall(c)


def arm_pose_error(robot):
    """per arm joint (n, 14): |q - neutral|, the neutral pose being the default pose within the soft joint limits"""
    import re
    if not hasattr(robot, "_arm_ids"):
        robot._arm_ids = [i for i, n in enumerate(robot.joint_names) if re.match(r"[lr]_(shoulder|upper_arm|elbow|forearm|wrist)", n)]
    ids = robot._arm_ids
    lim = robot.data.soft_joint_pos_limits[:, ids]
    neutral = robot.data.default_joint_pos[:, ids].clamp(lim[..., 0], lim[..., 1])
    return (robot.data.joint_pos[:, ids] - neutral).abs()


def foot_gap(robot):
    """sideways distance from the right foot to the left (m), in the base yaw frame: negative when the legs are crossed"""
    if not hasattr(robot, "_foot_ids"):
        robot._foot_ids = [robot.body_names.index("l_foot"), robot.body_names.index("r_foot")]
    d = robot.data.body_pos_w[:, robot._foot_ids[0]] - robot.data.body_pos_w[:, robot._foot_ids[1]]
    d = math_utils.quat_apply_inverse(math_utils.yaw_quat(robot.data.root_quat_w), d)
    return d[:, 1]


def feet_stance(env, command_name: str = "motion", min_gap: float = 0.18, max_gap: float = 0.28, tol: float = 0.2):
    """standing: how far (m) the foot gap is outside [min_gap, max_gap]: too close or crossed, as much as too wide"""
    c = _cmd(env, command_name)
    gap = foot_gap(c.robot)
    return ((min_gap - gap).clamp(min=0.0) + (gap - max_gap).clamp(min=0.0)) * _standing_height(c, tol) * _fall(c)


def neutral_arms(env, command_name: str = "motion", tol: float = 0.2):
    """standing: the summed arm joint angles away from the neutral pose (arms hanging at the sides)"""
    c = _cmd(env, command_name)
    return arm_pose_error(c.robot).sum(-1) * _standing_height(c, tol) * _fall(c)


def upright_flat(env, command_name: str = "motion"):
    """tilt while at standing height"""
    c = _cmd(env, command_name)
    return c.robot.data.projected_gravity_b[:, :2].square().sum(-1) * _standing_height(c) * _fall(c)


def upright_ang_vel_xy(env, command_name: str = "motion"):
    c = _cmd(env, command_name)
    return c.robot.data.root_ang_vel_w[:, :2].square().sum(-1) * _standing_height(c) * _fall(c)


def _foot_ids(c, sensor):
    if not hasattr(sensor, "_foot_ids"):
        sensor._foot_ids = sensor.find_bodies(["l_foot", "r_foot"], preserve_order=True)[0]
        c._foot_body_ids = c.robot.find_bodies(["l_foot", "r_foot"], preserve_order=True)[0]
    return sensor._foot_ids


def feet_slip(env, command_name: str = "motion", sensor_name: str = "contact_forces", min_contact_s: float = 0.026,
              speed: float = 0.5):
    """feet sliding while in contact, at standing height"""
    c = _cmd(env, command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    ids = _foot_ids(c, sensor)
    t = sensor.data.current_contact_time[:, ids]
    v = c.robot.data.body_lin_vel_w[:, c._foot_body_ids].norm(dim=-1)
    return ((t > min_contact_s) & (v > speed)).float().sum(-1) * _standing_height(c) * _fall(c)


def stumbling(env, command_name: str = "motion", sensor_name: str = "contact_forces"):
    """feet pushing sideways harder than down, at standing height"""
    c = _cmd(env, command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    f = sensor.data.net_forces_w_history[:, :, _foot_ids(c, sensor)]
    fxy = f[..., :2].norm(dim=-1).amax(1)
    fz = f[..., 2].abs().amax(1)
    return (fxy > 1.1 * fz + 1.0).float().sum(-1) * _standing_height(c) * _fall(c)


def head_contact(env, command_name: str = "motion", sensor_name: str = "contact_forces", threshold: float = 10.0):
    """head or neck in contact"""
    c = _cmd(env, command_name)
    sensor: ContactSensor = env.scene.sensors[sensor_name]
    if not hasattr(sensor, "_head_ids"):
        sensor._head_ids = sensor.find_bodies(["head", "neck_link"])[0]
    f = sensor.data.net_forces_w_history[:, :, sensor._head_ids].norm(dim=-1).amax(1).amax(-1)
    return (f > threshold).float() * _fall(c)


# ---- events --------------------------------------------------------------------------------------------------------


def randomize_joint_zero_bias(env, env_ids, asset_cfg, other_range: tuple = (-0.01, 0.01), ankle_range: tuple = (-0.03, 0.03),
                              ankle_expr: str = "Ankle_.*", action_name: str = "joint_pos"):
    """per-env encoder zero offset: shifts the default pose, so both observations and targets carry it"""
    import re
    a = env.scene[asset_cfg.name]
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    ankle = torch.tensor([bool(re.fullmatch(ankle_expr, n)) for n in a.joint_names], device=env.device)
    lo = torch.where(ankle, ankle_range[0], other_range[0])
    hi = torch.where(ankle, ankle_range[1], other_range[1])
    bias = lo + (hi - lo) * torch.rand(len(ids), len(a.joint_names), device=env.device)
    a.data.default_joint_pos[ids] += bias
    # the action term copied the default pose before startup events ran: shift its offset too
    term = env.action_manager.get_term(action_name) if hasattr(env, "action_manager") else None
    if term is not None and isinstance(getattr(term, "_offset", None), torch.Tensor):
        term._offset[ids] += bias[:, term._joint_ids] if not isinstance(term._joint_ids, slice) else bias


def randomize_motors(env, env_ids, strength_range: tuple = (0.85, 1.0), bus_voltage_range: tuple = (36.0, 49.0),
                     nominal_voltage: float = 41.0, friction: dict | None = None, torque_margin: float = 1.0,
                    speed_margin: float = 1.0):
    """per env: the battery voltage (no-load speeds scale with it, but for the wrists' regulated rail); per env and joint:
    torque strength (peak and stall, only down: a motor can't exceed its peak) and joint friction up to ``friction``'s
    (group -> Nm). torque_margin / speed_margin: the share of the motors' peak torque and no-load speed the policy gets at all
    (a safety margin)"""
    a = env.scene["robot"]
    n, dev = env.num_envs, env.device
    ids = torch.arange(n, device=dev) if env_ids is None else env_ids
    volts = math_utils.sample_uniform(*bus_voltage_range, (len(ids), 1), dev) / nominal_voltage
    for name, act in a.actuators.items():
        shape = (len(ids), act.effort_limit.shape[1])
        if hasattr(act, "stall"):
            s = math_utils.sample_uniform(*strength_range, shape, dev) * torque_margin
            act.effort_limit[ids] *= s
            act.stall[ids] *= s
            if name != "wrist":
                act.velocity_limit[ids] *= volts
            act.velocity_limit[ids] *= speed_margin
        if friction:
            f = torch.rand(shape, device=dev) * friction[name]
            a.write_joint_friction_coefficient_to_sim(f, joint_dynamic_friction_coeff=f, joint_ids=act.joint_indices,
                                                      env_ids=ids)


# ---- terminations -----------------------------------------------------------------------------------------------------


def segment_end(env, command_name: str = "motion"):
    c = _cmd(env, command_name)
    return c.at_end & (_track(c) > 0)


def tracking_lost(env, command_name: str = "motion", max_pos: float = 0.75, max_rot: float = 1.2):
    c = _cmd(env, command_name)
    dp = (c.robot.data.root_pos_w - c.ref_root_pos).norm(dim=-1)
    dth = math_utils.quat_error_magnitude(c.robot.data.root_quat_w, c.ref_root_quat)
    return ((dp > max_pos) | (dth > max_rot)) & (_track(c) > 0)
