"""Box climbing tracker: one reference clip per box height, a box that takes its clip's height, and the box as the
policy would see it (from perception: noisy, with a per-episode error)."""
from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.mdp import MotionCommand, MotionCommandCfg


class BoxMotionCommand(MotionCommand):
    """each episode picks a clip (segment = clip = box height) and moves the box to match it"""
    cfg: BoxMotionCommandCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        if len(self.lib.seg_start) != len(cfg.heights):
            raise ValueError(f"{len(self.lib.seg_start)} clips for {len(cfg.heights)} box heights")
        self.heights = torch.tensor(cfg.heights, device=self.device)      # clips sort by name: lowest first
        self.box_height = torch.zeros(n, device=self.device)
        self.box_bias = torch.zeros(n, 3, device=self.device)             # perception error, per episode
        # front-to-back depth per env: the near face stays where it is, the far face moves
        self.box_near = cfg.center[0] - cfg.size[0] / 2
        self.box_depth = torch.full((n,), float(cfg.size[0]), device=self.device)
        if cfg.depths:
            self.box_depth[:] = self._spawned_depths()

    def _spawned_depths(self) -> torch.Tensor:
        """each env's box depth, read off what was actually spawned"""
        from pxr import Usd, UsdGeom

        stage = self._env.scene.stage
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        sizes = [cache.ComputeWorldBound(stage.GetPrimAtPath(f"{path}/Box")).ComputeAlignedRange().GetSize()[0]
                 for path in self._env.scene.env_prim_paths]
        depths = torch.tensor(sizes, dtype=torch.float, device=self.device)
        seen = sorted({round(d, 3) for d in sizes})
        print(f"[BoxMotionCommand] box depths spawned: {seen}")
        if any(min(abs(s - d) for d in self.cfg.depths) > 0.01 for s in seen):
            raise ValueError(f"spawned depths {seen} are not the configured {self.cfg.depths}")
        return depths

    def _start_tracking(self, env_ids):
        super()._start_tracking(env_ids)
        if len(env_ids) == 0:
            return
        k = len(env_ids)
        jitter = math_utils.sample_uniform(-self.cfg.height_jitter, self.cfg.height_jitter, (k,), self.device)
        h = self.heights[self.segment[env_ids]] + jitter
        self.box_height[env_ids] = h
        lim = torch.tensor(self.cfg.bias, device=self.device)
        self.box_bias[env_ids] = (2.0 * torch.rand(k, 3, device=self.device) - 1.0) * lim
        # the box is a fixed-size block sunk into the floor: its height is where its top is
        pose = torch.zeros(k, 7, device=self.device)
        pose[:, :3] = self._env.scene.env_origins[env_ids]
        pose[:, 0] += self.box_near + self.box_depth[env_ids] / 2
        pose[:, 1] += self.cfg.center[1]
        pose[:, 2] += h - self.cfg.block_height / 2
        pose[:, 3] = 1.0
        self._env.scene["box"].write_root_pose_to_sim(pose, env_ids=env_ids)
        self._offset_start(env_ids)

    def _offset_start(self, env_ids):
        """episodes from the clip's start begin somewhere else: shifted and turned from where the reference stands"""
        ids = env_ids[self.frame[env_ids] == self.lib.seg_start[self.segment[env_ids]]]
        ranges = (self.cfg.start_x, self.cfg.start_y, self.cfg.start_yaw)
        if len(ids) == 0 or all(lo == 0.0 and hi == 0.0 for lo, hi in ranges):
            return
        k = len(ids)
        dx, dy, dyaw = (math_utils.sample_uniform(lo, hi, (k,), self.device) for lo, hi in ranges)
        pos = self.robot.data.root_pos_w[ids].clone()
        pos[:, 0] += dx
        pos[:, 1] += dy
        zero = torch.zeros_like(dyaw)
        quat = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zero, zero, dyaw), self.robot.data.root_quat_w[ids])
        self.robot.write_root_pose_to_sim(torch.cat([pos, quat], -1), env_ids=ids)
        self.pose_hist_pos[:, ids] = pos[None]
        self.pose_hist_quat[:, ids] = quat[None]
        self._update_goal()


@configclass
class BoxMotionCommandCfg(MotionCommandCfg):
    class_type: type = BoxMotionCommand
    heights: list = []                  # one per clip
    center: tuple = (0.0, 0.0)          # box centre in the env
    size: tuple = (1.0, 1.0)            # length (along the climb), width
    block_height: float = 1.2
    height_jitter: float = 0.02         # the real box is not quite the reference's
    bias: tuple = (0.03, 0.03, 0.02)    # perception error (m), x y z
    depths: list = []                   # box depths spawned across the envs; empty: the clip's own (size[0])
    start_x: tuple = (0.0, 0.0)         # offsets (m, m, rad) of episodes that start at the clip's start
    start_y: tuple = (0.0, 0.0)
    start_yaw: tuple = (0.0, 0.0)


def box_observation(env, noisy: bool = True, command_name: str = "motion"):
    """the box in the base yaw frame: the middle of its near and far top edges (xyz each), then height, length, width.
    ``noisy``: through odometry, with the episode's perception error (step noise comes from the observation term)."""
    c = env.command_manager.get_term(command_name)
    cy, width = c.cfg.center[1], c.cfg.size[1]
    length = c.box_depth
    edges = torch.zeros(c.num_envs, 2, 3, device=c.device)
    edges[:, 0, 0], edges[:, 1, 0] = c.box_near, c.box_near + length
    edges[:, :, 1] = cy
    edges[:, :, 2] = c.box_height[:, None]
    edges += env.scene.env_origins[:, None]
    bias = c.box_bias if noisy else torch.zeros_like(c.box_bias)
    rel = c.to_base_yaw(edges + bias[:, None], odom=noisy).flatten(1)
    size = torch.stack([c.box_height + bias[:, 2], length,
                        torch.full_like(c.box_height, width)], -1)
    return torch.cat([rel, size], -1)
