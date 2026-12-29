"""Box climbing tracker: one reference clip per box height, a box that takes its clip's height, and the box as the
policy would see it (from perception: noisy, with a per-episode error)."""
from __future__ import annotations

import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass

from humanoid_rl_tasks.getup.mdp import MotionCommand, MotionCommandCfg

from .free_mdp import _over_box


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
        self.stand_a = torch.full((n,), -1.0, device=self.device)         # this episode's start; -1: not from the start
        self.stand_level, self.stand_count, self.stand_over, self.stand_rate = cfg.stand_level, 0, 0, 0.0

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
        self._stand(env_ids)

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


    def _stand(self, env_ids):
        """episodes from the clip's start begin part of the way (``a``) from the clip's pose to standing still in the
        default pose, upright, as a walking policy would hand the robot over. ``a`` goes up to ``stand_level``, which
        the stand_level curriculum raises as attempts from there get over."""
        self.stand_a[env_ids] = -1.0
        if self.cfg.standing_start <= 0.0:
            return
        ids = env_ids[self.frame[env_ids] == self.lib.seg_start[self.segment[env_ids]]]
        ids = ids[torch.rand(len(ids), device=self.device) < self.cfg.standing_start]
        if len(ids) == 0:
            return
        k = len(ids)
        # half at the hardest start reached so far, half anywhere easier, so it keeps what it has
        a = torch.rand(k, device=self.device)
        a = torch.where(torch.rand(k, device=self.device) < self.cfg.stand_frontier, torch.ones_like(a), a) * self.stand_level
        self.stand_a[ids] = a
        a = a[:, None]
        data = self.robot.data
        pos = data.root_pos_w[ids].clone()
        height = self._env.scene.env_origins[ids, 2] + math_utils.sample_uniform(0.80, 0.84, (k,), self.device)
        pos[:, 2] += a[:, 0] * (height - pos[:, 2])
        clip = data.root_quat_w[ids].clone()
        upright = math_utils.yaw_quat(clip)
        upright *= torch.where((upright * clip).sum(-1, keepdim=True) < 0, -1.0, 1.0)
        quat = math_utils.normalize((1.0 - a) * clip + a * upright)
        velocity = (1.0 - a) * data.root_vel_w[ids]
        joints = data.default_joint_pos[ids]
        joints = joints + math_utils.sample_uniform(-0.15, 0.15, joints.shape, self.device)
        joints = (1.0 - a) * data.joint_pos[ids] + a * joints
        speeds = (1.0 - a) * data.joint_vel[ids] + a * math_utils.sample_uniform(-0.3, 0.3, joints.shape, self.device)
        self.robot.write_root_pose_to_sim(torch.cat([pos, quat], -1), env_ids=ids)
        self.robot.write_root_velocity_to_sim(velocity, env_ids=ids)
        self.robot.write_joint_state_to_sim(joints, speeds, env_ids=ids)
        self.pose_hist_pos[:, ids] = pos[None]
        self.pose_hist_quat[:, ids] = quat[None]
        self._update_goal()


def stand_level(env, env_ids, command_name: str = "motion", sensor_name: str = "contact_forces", step: float = 0.05,
                up: float = 0.6, down: float = 0.25, episodes: int = 1000):
    """move the hardest start towards standing when enough attempts from it get over, back when too few do"""
    c = env.command_manager.get_term(command_name)
    ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    ids = ids[(env.episode_length_buf[ids] > 0) & (c.stand_a[ids] >= c.stand_level - 1e-3)]
    if len(ids):
        ok = c.at_end & _over_box(env, command_name, sensor_name)
        c.stand_count += len(ids)
        c.stand_over += int(ok[ids].sum())
    if c.stand_count >= episodes:
        c.stand_rate = c.stand_over / c.stand_count
        if c.stand_rate > up:
            c.stand_level = min(c.stand_level + step, 1.0)
        elif c.stand_rate < down:
            c.stand_level = max(c.stand_level - step, 0.0)
        c.stand_count = c.stand_over = 0
    return {"level": c.stand_level, "over": c.stand_rate}


def arms_at_rest(env, command_name: str = "motion", sensor_name: str = "contact_forces", after: float = 0.88,
                 std: float = 0.8):
    """over the box and on the far side, the arms hang as in the default standing pose. Counted only over the last part
    of the clip's clock, so getting there sooner earns nothing"""
    c = env.command_manager.get_term(command_name)
    arms = c.robot.find_joints([".*_shoulder_.*", ".*_upper_arm_yaw", ".*_elbow", ".*_forearm_roll", ".*_wrist_.*"])[0]
    error = (c.robot.data.joint_pos[:, arms] - c.robot.data.default_joint_pos[:, arms]).square().mean(-1)
    return (c.phase > after).float() * _over_box(env, command_name, sensor_name).float() * torch.exp(-error / std**2)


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
    standing_start: float = 0.0         # share of the episodes from the clip's start that begin towards standing
    stand_level: float = 1.0            # how far towards standing: 0 the clip's pose, 1 standing (see stand_level())
    stand_frontier: float = 0.5         # share of those that start at stand_level; the rest anywhere easier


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
