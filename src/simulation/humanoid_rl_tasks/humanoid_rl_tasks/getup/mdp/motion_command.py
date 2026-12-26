"""The reference motion for get-up tracking (ACP stage 1): clips cut into segments, a backward curriculum per segment,
reference state / contact targets / goal for the observations and rewards.

Clips: tools/retarget/postprocess.py output (50 Hz; root, joints, velocities, per contact group: flag, contact point,
reference point), one get-up per file (tools/retarget/cut_getups.py). A clip longer than segment_s is cut into
segment_s windows (stride stride_s); a segment is what the paper calls a clip.

Curriculum (the paper's Curriculum State Initialization): each segment has a start phase, initially 0.9. An episode
starts there (plus noise); reaching phase 0.99 moves that segment's start 0.05 earlier, failing moves it 0.05 later
(clipped to [0, 0.99]), so the tracker learns to finish a segment before being asked to execute it from the start.

Contact targets (what the tracker is conditioned on, instead of reference joints): per contact group, its contact point
now if it's in contact, else its next contact onset within the horizon (1.5 s), else invalid (zero + flag 0); expressed
relative to the robot's base in its yaw frame, as odometry reports it. Goal: the reference root 0.5-1.5 s ahead (per
episode), direction d / max(|d|, 0.3) in the base yaw frame and relative heading.

The reference is anchored per episode: shifted horizontally so its root starts at the env origin.
"""
from __future__ import annotations

import glob
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _contact_schedule(contact: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """per step and group: steps until the next contact onset (NO_ONSET if none) and that onset's contact point"""
    T, B = contact.shape
    steps = np.full((T, B), NO_ONSET, dtype=np.int64)
    at = np.zeros((T, B, 3), dtype=np.float32)
    for b in range(B):
        onsets = np.where(contact[1:, b] & ~contact[:-1, b])[0] + 1
        j = 0
        for t in range(T):
            while j < len(onsets) and onsets[j] <= t:
                j += 1
            if j < len(onsets):
                steps[t, b], at[t, b] = onsets[j] - t, pos[onsets[j], b]
    return steps, at


NO_ONSET = 1 << 30


def _yaw(q):
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


class MotionLibrary:
    """Every clip in a directory, concatenated, as torch tensors; and its segments."""

    def __init__(self, motion_dir: str, joint_names: list[str], segment_s: float, stride_s: float, device: str):
        files = sorted(glob.glob(os.path.join(motion_dir, "*.npz")))
        if not files:
            raise FileNotFoundError(f"no reference clips (*.npz) in {motion_dir}")
        fields = {k: [] for k in ("root_pos", "root_quat", "root_lin_vel", "root_ang_vel", "dof_pos", "dof_vel",
                                  "body_pos", "contact", "contact_pos", "onset_steps", "onset_pos")}
        seg_start, seg_end, offset = [], [], 0
        self.clip_names = []
        for f in files:
            z = np.load(f)
            fps = float(z["fps"])
            self.fps = fps
            names = list(z["joint_names"])
            idx = [names.index(n) for n in joint_names]
            T = len(z["dof_pos"])
            onset_steps, onset_pos = _contact_schedule(z["contact"], z["contact_pos_w"])
            fields["root_pos"].append(z["root_pos"])
            fields["root_quat"].append(z["root_quat_wxyz"])
            fields["root_lin_vel"].append(z["root_lin_vel_w"])
            fields["root_ang_vel"].append(z["root_ang_vel_w"])
            fields["dof_pos"].append(z["dof_pos"][:, idx])
            fields["dof_vel"].append(z["dof_vel"][:, idx])
            fields["body_pos"].append(z["body_pos_w"])
            fields["contact"].append(z["contact"])
            fields["contact_pos"].append(z["contact_pos_w"])
            fields["onset_steps"].append(onset_steps)
            fields["onset_pos"].append(onset_pos)
            self.group_names = list(z["contact_bodies"])
            seg, stride = int(segment_s * fps), int(stride_s * fps)
            for s in range(0, max(T - seg, 0) + 1, stride):
                seg_start.append(offset + s)
                seg_end.append(offset + min(s + seg, T) - 1)
            self.clip_names.append(os.path.splitext(os.path.basename(f))[0])
            offset += T
        cat = lambda k, dt=torch.float: torch.tensor(np.concatenate(fields[k]), dtype=dt, device=device)  # noqa: E731
        self.root_pos, self.root_quat = cat("root_pos"), cat("root_quat")
        self.root_lin_vel, self.root_ang_vel = cat("root_lin_vel"), cat("root_ang_vel")
        self.dof_pos, self.dof_vel = cat("dof_pos"), cat("dof_vel")
        self.body_pos = cat("body_pos")
        self.contact = cat("contact", torch.bool)
        self.contact_pos, self.onset_pos = cat("contact_pos"), cat("onset_pos")
        self.onset_steps = cat("onset_steps", torch.long)
        self.seg_start = torch.tensor(seg_start, dtype=torch.long, device=device)
        self.seg_end = torch.tensor(seg_end, dtype=torch.long, device=device)
        self.num_frames = offset


class MotionCommand(CommandTerm):
    cfg: MotionCommandCfg

    def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot: Articulation = env.scene[cfg.asset_name]
        self.lib = MotionLibrary(cfg.motion_dir, self.robot.joint_names, cfg.segment_s, cfg.stride_s, self.device)
        n, S, G = self.num_envs, len(self.lib.seg_start), len(self.lib.group_names)
        self.segment = torch.zeros(n, dtype=torch.long, device=self.device)
        self.frame = self.lib.seg_start[self.segment].clone()
        self.start_frame = self.frame.clone()
        self.anchor = torch.zeros(n, 3, device=self.device)        # added to reference positions (xy only)
        self.init_phase = torch.full((S,), cfg.initial_phase, device=self.device)
        # group -> robot body ids (for the executed group reference points: the mean of the group's link origins)
        self.group_body_ids = [self.robot.find_bodies(links, preserve_order=True)[0] for links in cfg.contact_groups.values()]
        if list(cfg.contact_groups) != self.lib.group_names:
            raise ValueError(f"contact groups {list(cfg.contact_groups)} != the clips' {self.lib.group_names}")
        self.horizon_steps = round(cfg.horizon_s * self.lib.fps)
        # per episode: the goal lookahead (steps), odometry delay (policy steps) and drift
        self.goal_steps_env = torch.zeros(n, dtype=torch.long, device=self.device)
        self.odom_delay = torch.zeros(n, dtype=torch.long, device=self.device)
        self.odom_drift = torch.zeros(n, 3, device=self.device)
        hist = cfg.odom_delay_steps[1] + 1
        self.pose_hist_pos = torch.zeros(hist, n, 3, device=self.device)
        self.pose_hist_quat = torch.zeros(hist, n, 4, device=self.device)
        self.pose_hist_quat[..., 0] = 1.0
        self._command = torch.zeros(n, 3, device=self.device)
        self.metrics["init_phase"] = torch.zeros(n, device=self.device)
        # where the segment curriculum stands: segments learned from the start, segments still stuck at the end
        for k in ("segments_from_start", "segments_stuck"):
            self.metrics[k] = torch.zeros(n, device=self.device)
        self.metrics["root_pos_error"] = torch.zeros(n, device=self.device)
        self.metrics["joint_pos_error"] = torch.zeros(n, device=self.device)
        print(f"[MotionCommand] {len(self.lib.clip_names)} clips, {self.lib.num_frames} frames, {S} segments of "
              f"{cfg.segment_s:g} s, {G} contact groups {self.lib.group_names}")

    # ---- reference at the current frame (anchored) --------------------------------------------------------------
    @property
    def command(self) -> torch.Tensor:
        return self._command

    @property
    def ref_root_pos(self):
        return self.lib.root_pos[self.frame] + self.anchor

    @property
    def ref_root_quat(self):
        return self.lib.root_quat[self.frame]

    @property
    def ref_root_lin_vel(self):
        return self.lib.root_lin_vel[self.frame]

    @property
    def ref_root_ang_vel(self):
        return self.lib.root_ang_vel[self.frame]

    @property
    def ref_dof_pos(self):
        return self.lib.dof_pos[self.frame]

    @property
    def ref_dof_vel(self):
        return self.lib.dof_vel[self.frame]

    @property
    def ref_body_pos(self):          # (n, G, 3)
        return self.lib.body_pos[self.frame] + self.anchor[:, None]

    @property
    def ref_contact(self):           # (n, G) bool
        return self.lib.contact[self.frame]

    @property
    def ref_target(self):
        """(n, G, 3) world, (n, G) valid: per group the contact point now if in contact, else its next onset's within
        the horizon"""
        now = self.lib.contact[self.frame]
        soon = self.lib.onset_steps[self.frame] <= self.horizon_steps
        tgt = torch.where(now[..., None], self.lib.contact_pos[self.frame], self.lib.onset_pos[self.frame])
        ok = now | soon
        return tgt + self.anchor[:, None], ok

    @property
    def phase(self):
        s, e = self.lib.seg_start[self.segment], self.lib.seg_end[self.segment]
        return (self.frame - s).float() / (e - s).clamp(min=1).float()

    @property
    def at_end(self):
        return self.frame >= self.lib.seg_end[self.segment]

    def body_pos(self):
        """the robot's executed group reference points (n, G, 3), world"""
        p = self.robot.data.body_pos_w
        return torch.stack([p[:, ids].mean(1) for ids in self.group_body_ids], 1)

    def odom_pose(self):
        """the base pose as odometry would report it: delayed (per episode) and drifted (per episode)"""
        idx = self.odom_delay.clamp(max=self.pose_hist_pos.shape[0] - 1)
        ar = torch.arange(self.num_envs, device=self.device)
        return self.pose_hist_pos[idx, ar] + self.odom_drift, self.pose_hist_quat[idx, ar]

    def to_base_yaw(self, points_w, odom: bool = False):
        """world points (n, ..., 3) -> relative to the robot's base, in its yaw frame (``odom``: the base pose odometry
        reports, for the policy's observations; rewards use the true one)"""
        if odom:
            base_pos, base_quat = self.odom_pose()
        else:
            base_pos, base_quat = self.robot.data.root_pos_w, self.robot.data.root_quat_w
        q = math_utils.yaw_quat(base_quat)
        rel = points_w - base_pos.view(-1, *([1] * (points_w.dim() - 2)), 3)
        shape = rel.shape
        qq = q.view(-1, *([1] * (points_w.dim() - 2)), 4).expand(*shape[:-1], 4)
        return math_utils.quat_apply_inverse(qq.reshape(-1, 4), rel.reshape(-1, 3)).view(shape)

    # ---- CommandTerm ------------------------------------------------------------------------------------------
    def _update_metrics(self):
        self.metrics["init_phase"][:] = self.init_phase[self.segment]
        self.metrics["segments_from_start"][:] = (self.init_phase <= 0.05).float().mean()
        self.metrics["segments_stuck"][:] = (self.init_phase >= self.cfg.max_initial_phase - 0.05).float().mean()
        self.metrics["root_pos_error"][:] = (self.robot.data.root_pos_w - self.ref_root_pos).norm(dim=-1)
        self.metrics["joint_pos_error"][:] = (self.robot.data.joint_pos - self.ref_dof_pos).abs().mean(-1)

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self._segment_curriculum(env_ids)
        self._start_tracking(env_ids)

    def _segment_curriculum(self, env_ids: torch.Tensor):
        """credit the finished tracking episodes' segments (skip envs whose episode never ran: the first reset)"""
        ran = self.frame[env_ids] > self.start_frame[env_ids]
        if ran.any():
            ids = env_ids[ran]
            success = self.phase[ids] >= self.cfg.completion_phase
            delta = torch.where(success, -self.cfg.phase_step, self.cfg.phase_step)
            self.init_phase.index_add_(0, self.segment[ids], delta)
            self.init_phase.clamp_(0.0, self.cfg.max_initial_phase)

    def _new_episode_noise(self, env_ids: torch.Tensor):
        """per episode: the goal lookahead (uniform in goal_lookahead_range), odometry delay and drift (the paper's
        Table S2: 50-100 ms, a 0.05 m disk in xy, +-0.05 m in z)"""
        k = len(env_ids)
        lo, hi = self.cfg.goal_lookahead_range
        self.goal_steps_env[env_ids] = ((lo + (hi - lo) * torch.rand(k, device=self.device)) * self.lib.fps).round().long()
        dlo, dhi = self.cfg.odom_delay_steps
        self.odom_delay[env_ids] = torch.randint(dlo, dhi + 1, (k,), device=self.device)
        r = self.cfg.odom_drift_xy * torch.sqrt(torch.rand(k, device=self.device))
        a = 2 * np.pi * torch.rand(k, device=self.device)
        self.odom_drift[env_ids] = torch.stack(
            [r * torch.cos(a), r * torch.sin(a),
             math_utils.sample_uniform(-self.cfg.odom_drift_z, self.cfg.odom_drift_z, (k,), self.device)], -1)

    def _start_tracking(self, env_ids: torch.Tensor):
        """a new segment per env (uniformly), from its curriculum phase; the robot onto it"""
        if len(env_ids) == 0:
            return
        self._new_episode_noise(env_ids)
        seg = torch.randint(0, len(self.lib.seg_start), (len(env_ids),), device=self.device)
        if self.cfg.segment_per_env:         # evaluation: env i always plays segment i
            seg = env_ids % len(self.lib.seg_start)
        if self.cfg.play_clip >= 0:
            seg = torch.full_like(seg, self.cfg.play_clip)
        s, e = self.lib.seg_start[seg], self.lib.seg_end[seg]
        phase = self.init_phase[seg]
        if self.cfg.random_start:         # anywhere along the clip, some from its start
            phase = torch.rand_like(phase) * phase
            phase[torch.rand_like(phase) < self.cfg.start_fraction] = 0.0
        f = s + (phase * (e - s).float()).long()
        self.segment[env_ids], self.frame[env_ids], self.start_frame[env_ids] = seg, f, f.clone()
        self.anchor[env_ids, :2] = self._env.scene.env_origins[env_ids, :2]
        if not self.cfg.fixed_anchor:
            self.anchor[env_ids, :2] -= self.lib.root_pos[f, :2]
        # the robot onto the reference (with the paper's reset noise)
        root = torch.cat([self.ref_root_pos[env_ids], self.ref_root_quat[env_ids], self.ref_root_lin_vel[env_ids],
                          self.ref_root_ang_vel[env_ids]], -1)
        root[:, 2] += math_utils.sample_uniform(0.0, self.cfg.reset_height_noise, (len(env_ids),), self.device)
        q = self.ref_dof_pos[env_ids] + math_utils.sample_uniform(
            -self.cfg.reset_joint_noise, self.cfg.reset_joint_noise, (len(env_ids), self.ref_dof_pos.shape[1]), self.device)
        lim = self.robot.data.soft_joint_pos_limits[env_ids]
        q = torch.minimum(torch.maximum(q, lim[..., 0]), lim[..., 1])
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, self.ref_dof_vel[env_ids], env_ids=env_ids)
        self.pose_hist_pos[:, env_ids] = root[:, None, :3].transpose(0, 1)
        self.pose_hist_quat[:, env_ids] = root[:, None, 3:7].transpose(0, 1)
        self._update_goal()

    def _update_command(self):
        self.frame = torch.minimum(self.frame + 1, self.lib.seg_end[self.segment])
        self.pose_hist_pos = torch.roll(self.pose_hist_pos, 1, 0)
        self.pose_hist_quat = torch.roll(self.pose_hist_quat, 1, 0)
        self.pose_hist_pos[0] = self.robot.data.root_pos_w
        self.pose_hist_quat[0] = self.robot.data.root_quat_w
        self._update_goal()

    def _update_goal(self):
        """the reference root the episode's goal lookahead ahead: direction d / max(|d|, r) in the base yaw frame (as
        odometry sees it), relative heading"""
        ahead = torch.minimum(self.frame + self.goal_steps_env, self.lib.seg_end[self.segment])
        d = self.to_base_yaw((self.lib.root_pos[ahead] + self.anchor)[:, None], odom=True)[:, 0, :2]
        d = d / d.norm(dim=-1, keepdim=True).clamp(min=self.cfg.goal_radius)
        dpsi = math_utils.wrap_to_pi(_yaw(self.lib.root_quat[ahead]) - _yaw(self.odom_pose()[1]))
        self._command[:] = torch.cat([d, dpsi[:, None]], -1)


@configclass
class MotionCommandCfg(CommandTermCfg):
    class_type: type = MotionCommand
    asset_name: str = "robot"
    motion_dir: str = ""
    contact_groups: dict = {}
    segment_s: float = 12.5               # >= the longest get-up: one segment per get-up file
    stride_s: float = 5.0
    horizon_s: float = 1.5                # contact-target lookahead (the paper's)
    goal_radius: float = 0.3              # the paper's r for reference following
    goal_lookahead_range: tuple = (0.5, 1.5)   # s
    odom_delay_steps: tuple = (3, 5)      # policy steps (50 Hz): the paper's 50-100 ms
    odom_drift_xy: float = 0.05
    odom_drift_z: float = 0.05
    initial_phase: float = 0.9
    segment_per_env: bool = False
    play_clip: int = -1                   # >= 0: every episode plays this segment
    completion_phase: float = 0.99
    random_start: bool = False            # start uniformly in [0, the segment's start phase] instead of at it
    start_fraction: float = 0.2           # with random_start: the share of episodes started at the clip's start
    fixed_anchor: bool = False            # the clip's coordinates are the env's (a scene with obstacles)
    phase_step: float = 0.05
    max_initial_phase: float = 0.99
    reset_joint_noise: float = 0.2
    reset_height_noise: float = 0.05
    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)      # only on reset
