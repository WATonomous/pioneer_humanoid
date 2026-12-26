"""Rewards of the reaching task. Hands and feet are ordered [left, right]."""
import torch
from isaaclab.managers import SceneEntityCfg


def hand_error_tanh(env, command_name: str, scale: float) -> torch.Tensor:
    """0..1, the mean over both hands. Still slopes far from the target, so it gives a direction from anywhere in the box."""
    return (1.0 - torch.tanh(env.command_manager.get_term(command_name).error / scale)).mean(dim=1)


def hand_error_exp(env, command_name: str, std: float) -> torch.Tensor:
    """0..1, the mean over both hands. Only pays close to the target: precision."""
    return torch.exp(-(env.command_manager.get_term(command_name).error / std).square()).mean(dim=1)


def feet_in_air(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Number of feet (0-2) off the ground."""
    force = env.scene.sensors[sensor_cfg.name].data.net_forces_w_history[:, :, sensor_cfg.body_ids].norm(dim=-1)
    return (force.max(dim=1).values < 1.0).float().sum(dim=1)
