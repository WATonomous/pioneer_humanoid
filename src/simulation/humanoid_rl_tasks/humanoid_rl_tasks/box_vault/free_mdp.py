"""Loosening the box climb from its reference: a goal reward, two penalties that keep it calm, and the schedule that
turns the tracking rewards down."""
from __future__ import annotations

import torch

TRACKING = ("track_base_pos", "track_base_vel", "track_joint_pos", "track_joint_vel", "track_contact_label",
            "track_contact_pos_base", "track_contact_pos_global")


def _forces(env, sensor_name: str, key: str, links: list[list[str]]):
    """peak force magnitude (N) per link group over the sensor history, summed over the group's links: (n, groups)"""
    sensor = env.scene.sensors[sensor_name]
    ids = getattr(sensor, key, None)
    if ids is None:
        ids = [sensor.find_bodies(g, preserve_order=True)[0] for g in links]
        setattr(sensor, key, ids)
    peak = sensor.data.net_forces_w_history.norm(dim=-1).amax(1)
    return torch.stack([peak[:, i].sum(-1) for i in ids], -1)


def _over_box(env, command_name: str, sensor_name: str):
    """past the far edge, upright, at the reference's final standing height"""
    c = env.command_manager.get_term(command_name)
    pos = c.robot.data.root_pos_w - env.scene.env_origins
    far = c.box_near + c.box_depth
    end_z = c.lib.root_pos[c.lib.seg_end[c.segment], 2]
    return ((pos[:, 0] > far) & ((pos[:, 2] - end_z).abs() < 0.2)
            & (c.robot.data.projected_gravity_b[:, 2] < -0.85))


def standing_past_box(env, command_name: str = "motion", sensor_name: str = "contact_forces", after: float = 0.85):
    """on the far side on its feet, counted only over the last part of the clip's clock: arriving early earns nothing"""
    c = env.command_manager.get_term(command_name)
    feet = _forces(env, sensor_name, "_feet_ids", [["l_foot", "l_ankle_cross"], ["r_foot", "r_ankle_cross"]])
    on_feet = (feet > 20.0).float().mean(-1)
    return (c.phase > after).float() * _over_box(env, command_name, sensor_name).float() * on_feet


def bad_contact(env, links: list[list[str]], sensor_name: str = "contact_forces", threshold: float = 5.0):
    """number of link groups that shouldn't touch anything (torso/head, hips, forearms) that are touching"""
    return (_forces(env, sensor_name, "_bad_ids", links) > threshold).float().sum(-1)


def hard_contact(env, links: list[list[str]], sensor_name: str = "contact_forces", body_weight: float = 460.0):
    """how far each hand, foot and knee's peak force goes over the robot's weight, in body weights"""
    f = _forces(env, sensor_name, "_hard_ids", links)
    return (f / body_weight - 1.0).clamp(min=0.0).sum(-1).clamp(max=5.0)


def loosen(env, env_ids, stages: list, command_name: str = "motion", sensor_name: str = "contact_forces"):
    """scale the tracking weights by the stage reached ([(env step, scale), ...]); also logs the share of finished
    episodes that ran out the clip standing past the box, which tracking no longer guarantees"""
    if not hasattr(env, "_loosen_base"):
        env._loosen_base = {n: env.reward_manager.get_term_cfg(n).weight for n in TRACKING}
        env._over_box_rate = 0.0
        env._over_box_parts = {}
    scale = [s for step, s in stages if env.common_step_counter >= step][-1]
    for name, weight in env._loosen_base.items():
        cfg = env.reward_manager.get_term_cfg(name)
        cfg.weight = weight * scale
        env.reward_manager.set_term_cfg(name, cfg)
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = ids[env.episode_length_buf[ids] > 0]
    if len(ids):
        ok = env.command_manager.get_term(command_name).at_end & _over_box(env, command_name, sensor_name)
        a = min(len(ids) / env.num_envs, 1.0)
        env._over_box_rate += a * (ok[ids].float().mean().item() - env._over_box_rate)
        # the same, split: episodes run from the clip's start (nothing skipped), and those by box depth
        c = env.command_manager.get_term(command_name)
        whole = c.start_frame[ids] == c.lib.seg_start[c.segment[ids]]
        parts = {"over_box_from_start": whole}
        for d in c.cfg.depths:
            parts[f"from_start_depth_{round(d * 100):03d}"] = whole & ((c.box_depth[ids] - d).abs() < 0.01)
        for name, mask in parts.items():
            if mask.any():
                b = min(mask.sum().item() / env.num_envs * 5.0, 1.0)
                old = env._over_box_parts.get(name, 0.0)
                env._over_box_parts[name] = old + b * (ok[ids][mask].float().mean().item() - old)
    return {"tracking_scale": scale, "over_box": env._over_box_rate, **env._over_box_parts}
