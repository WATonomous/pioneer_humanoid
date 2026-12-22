"""The box: its spawn config, its per-env height, and what the policy sees of it.

The box is a kinematic cuboid, BOX_MAX_HEIGHT tall. A lower box is the same cuboid sunk into the ground, so every env
can have its own height and change it at reset without respawning (which a height curriculum will need).
"""
from __future__ import annotations

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils.math import quat_apply_inverse, sample_uniform, yaw_quat

BOX_DEPTH = 0.4         # m, along x (the way the robot faces)
BOX_WIDTH = 1.6         # m, along y: wide, so going around is not the easy answer
BOX_MAX_HEIGHT = 1.2    # m
BOX_DISTANCE = 0.8      # m, from the robot's spawn to the box's near face

__all__ = ["BOX_DEPTH", "BOX_WIDTH", "BOX_MAX_HEIGHT", "BOX_DISTANCE", "box_cfg", "set_box_height", "box_state"]


def box_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(BOX_DEPTH, BOX_WIDTH, BOX_MAX_HEIGHT),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=50.0),      # unused while kinematic
            collision_props=sim_utils.CollisionPropertiesCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.18)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(BOX_DISTANCE + BOX_DEPTH / 2, 0.0, BOX_MAX_HEIGHT / 2)),
    )


def set_box_height(env, env_ids: torch.Tensor, height_range: tuple[float, float], asset_name: str = "box"):
    """Reset event: give each env's box a height (of its top above the ground): the curriculum's
    ``env.box_heights`` if there is one, else drawn from ``height_range``."""
    lo, hi = height_range
    if not 0.0 < lo <= hi <= BOX_MAX_HEIGHT:
        raise ValueError(f"box height range {height_range} must be within (0, {BOX_MAX_HEIGHT}]")
    box = env.scene[asset_name]
    pose = box.data.default_root_state[env_ids, :7].clone()
    pose[:, :3] += env.scene.env_origins[env_ids]
    if hasattr(env, "box_heights"):
        height = env.box_heights[env_ids]
    else:
        height = sample_uniform(lo, hi, (len(env_ids),), device=env.device)
    pose[:, 2] = env.scene.env_origins[env_ids, 2] + height - BOX_MAX_HEIGHT / 2
    box.write_root_pose_to_sim(pose, env_ids=env_ids)


def box_state(env, asset_name: str = "box", robot_name: str = "robot") -> torch.Tensor:
    """(N, 3): the near face's centre relative to the robot's base (x, y in its yaw frame) and the box's height."""
    box = env.scene[asset_name].data
    robot = env.scene[robot_name].data
    face = box.root_pos_w.clone()
    face[:, 0] -= BOX_DEPTH / 2
    offset = quat_apply_inverse(yaw_quat(robot.root_quat_w), face - robot.root_pos_w)
    height = box.root_pos_w[:, 2] + BOX_MAX_HEIGHT / 2 - env.scene.env_origins[:, 2]
    return torch.cat([offset[:, :2], height.unsqueeze(1)], dim=1)
