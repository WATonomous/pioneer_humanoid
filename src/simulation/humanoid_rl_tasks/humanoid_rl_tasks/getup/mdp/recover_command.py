"""Stage 3: get up from arbitrary falls. Each episode is either

  track (track_prob)  a reference segment at the information level the config sets (the stage-1 one: full contact targets
                      and goal), tracking rewards, the segment curriculum as before;
  fall                a fallen state, the get-up task reward (stand where you are), no reference:
                        class 0 easy    reference frames with the base at 0.40-0.75 m (crouched, kneeling, half up)
                        class 1 medium  reference frames at 0.20-0.40 m, the fall pool's low_upright / other
                        class 2 hard    reference frames below 0.20 m, the fall pool's face_up / face_down / side
                      classes unlock one at a time: the next once the hardest so far succeeds >= unlock_success
                      (EMA over its episodes). Success: standing (base within stand_tol of stand_height, upright) for
                      stand_hold_s.

Fall episodes give the policy what it gets after a real fall: no reference, and the paper's goal-reaching
goal: where it fell, as odometry sees it (zero heading: no target heading for a get-up in place). Contact targets
come from a retrieval planner (retrieve_contacts): the reference frame whose body state (joint angles, gravity direction in
the base frame, base height) is closest to the robot's now, and that frame's contact targets (relative to its own base).
Nothing learned and nothing of the reference's time or place reaches the policy: only proprioception picks the frame, so a
real robot could do it. (Removing contact targets outright was too big a jump from the tracker.) The critic's reference
slots carry the height still to rise and the upright target instead (see terms.ref_root_pose_error).
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

import isaaclab.utils.math as math_utils
from isaaclab.utils import configclass

from .motion_command import MotionCommand, MotionCommandCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TRACK, FALL = 0, 1
CLASS_NAMES = ("easy", "medium", "hard")
POOL_CLASS = {"low_upright": 1, "other": 1, "face_up": 2, "face_down": 2, "side": 2}


class RecoverCommand(MotionCommand):
    cfg: RecoverCommandCfg

    def __init__(self, cfg: RecoverCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        self.mode = torch.full((n,), TRACK, dtype=torch.long, device=dev)
        self.fall_class = torch.zeros(n, dtype=torch.long, device=dev)
        self.origin_xy = self._env.scene.env_origins[:, :2].clone()
        self.stand_timer = torch.zeros(n, device=dev)
        self.episode_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.succeeded = torch.zeros(n, dtype=torch.bool, device=dev)
        self.class_max = 0
        self.class_success = torch.zeros(len(CLASS_NAMES), device=dev)
        self.class_episodes = torch.zeros(len(CLASS_NAMES), device=dev)
        # start states per class: (root pos (z), root quat, joint pos) from reference frames and the fall pool
        z = self.lib.root_pos[:, 2]
        ref_frames = [torch.nonzero((z >= lo) & (z < hi)).squeeze(-1) for lo, hi in cfg.ref_height_bands]
        pool = np.load(cfg.fall_pool) if cfg.fall_pool else None
        self.starts = []
        self.by_label = {}          # recording: start states by fall-pool label (face_up, face_down, side, ...)
        for c in range(len(CLASS_NAMES)):
            f = ref_frames[c]
            rz = self.lib.root_pos[f, 2:3]
            rq = self.lib.root_quat[f]
            rj = self.lib.dof_pos[f]
            if pool is not None:
                names = list(pool["joint_names"])
                idx = [names.index(j) for j in self.robot.joint_names]
                sel = np.array([POOL_CLASS.get(str(l), -1) == c for l in pool["label"]])
                if sel.any():
                    rz = torch.cat([rz, torch.tensor(pool["root_pos"][sel, 2:3], dtype=torch.float, device=dev)])
                    rq = torch.cat([rq, torch.tensor(pool["root_quat_wxyz"][sel], dtype=torch.float, device=dev)])
                    rj = torch.cat([rj, torch.tensor(pool["joint_pos"][sel][:, idx], dtype=torch.float, device=dev)])
            self.starts.append((rz, rq, rj))
        if pool is not None:
            names = list(pool["joint_names"])
            idx = [names.index(j) for j in self.robot.joint_names]
            for lab in sorted(set(str(l) for l in pool["label"])):
                sel = np.array([str(l) == lab for l in pool["label"]])
                self.by_label[lab] = (torch.tensor(pool["root_pos"][sel, 2:3], dtype=torch.float, device=dev),
                                      torch.tensor(pool["root_quat_wxyz"][sel], dtype=torch.float, device=dev),
                                      torch.tensor(pool["joint_pos"][sel][:, idx], dtype=torch.float, device=dev))
        # retrieval planner: a feature per reference frame (joint angles, gravity in the base frame, base height), the end of
        # the frame's clip, and the retrieved frame per env
        self.lib_feat = self._features(self.lib.dof_pos, self.lib.root_quat, self.lib.root_pos[:, 2])
        fend = torch.zeros(self.lib.num_frames, dtype=torch.long, device=dev)
        for a, b in zip(self.lib.seg_start.tolist(), self.lib.seg_end.tolist()):
            fend[a:b + 1] = b
        self.frame_end = fend
        self.ret_frame = torch.zeros(n, dtype=torch.long, device=dev)
        self.ret_dist = torch.zeros(n, device=dev)
        self.metrics["fall_class_max"] = torch.zeros(n, device=dev)
        for c in CLASS_NAMES:
            self.metrics[f"success_{c}"] = torch.zeros(n, device=dev)
        self.metrics["track_share"] = torch.zeros(n, device=dev)
        self.metrics["retrieve_dist"] = torch.zeros(n, device=dev)
        print("[RecoverCommand] fall starts per class: "
              + ", ".join(f"{c} {len(s[0])}" for c, s in zip(CLASS_NAMES, self.starts)), flush=True)

    def _features(self, q, quat, z):
        """what picks the reference frame: joint angles, gravity in the base frame, base height (all proprioceptive)"""
        g = math_utils.quat_apply_inverse(quat, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(len(quat), 3))
        return torch.cat([q, self.cfg.retrieve_w_gravity * g, self.cfg.retrieve_w_height * z[:, None]], -1)

    def _retrieve(self, ids, feat, fresh: bool = False):
        """nearest reference frame for envs ``ids`` with features ``feat``; unless ``fresh`` (a new episode), keep following
        the current frame's clip (it advances with the robot: +retrieve_every steps) and switch only if a frame is clearly closer"""
        d = torch.cdist(feat, self.lib_feat)
        dmin, jmin = d.min(1)
        if fresh:
            self.ret_frame[ids], self.ret_dist[ids] = jmin, dmin
            return
        cur = self.ret_frame[ids]
        cont = torch.minimum(cur + self.cfg.retrieve_every, self.frame_end[cur])
        dcont = (feat - self.lib_feat[cont]).norm(dim=1)
        switch = dmin < self.cfg.retrieve_switch * dcont
        self.ret_frame[ids] = torch.where(switch, jmin, cont)
        self.ret_dist[ids] = torch.where(switch, dmin, dcont)

    # fall mode: contact targets from the retrieval planner (or none); tracking mode: the reference's own
    @property
    def ref_target(self):
        tgt, ok = super().ref_target
        fall = self.mode == FALL
        if not self.cfg.retrieve_contacts:
            return tgt, ok & ~fall[:, None]
        f = self.ret_frame
        now = self.lib.contact[f]
        soon = self.lib.onset_steps[f] <= self.lv_horizon[self.level][:, None]
        t_ref = torch.where(now[..., None], self.lib.contact_pos[f], self.lib.onset_pos[f])
        yaw_ref = math_utils.yaw_quat(self.lib.root_quat[f])[:, None].expand(-1, t_ref.shape[1], -1)
        rel = math_utils.quat_apply_inverse(yaw_ref.reshape(-1, 4), (t_ref - self.lib.root_pos[f][:, None]).reshape(-1, 3))
        rel = rel.view_as(t_ref)
        opos, oq = self.odom_pose()          # the observation takes this back to rel through the same odometry pose
        yaw_cur = math_utils.yaw_quat(oq)[:, None].expand(-1, t_ref.shape[1], -1)
        t_cur = opos[:, None] + math_utils.quat_apply(yaw_cur.reshape(-1, 4), rel.reshape(-1, 3)).view_as(t_ref)
        ok_ret = now | soon
        return torch.where(fall[:, None, None], t_cur, tgt), torch.where(fall[:, None], ok_ret, ok)

    def stand_error(self):
        """target base height minus the current (m)"""
        return self.cfg.stand_height - self.robot.data.root_pos_w[:, 2]

    def standing(self):
        upright = -self.robot.data.projected_gravity_b[:, 2] > self.cfg.upright_cos
        return (self.stand_error().abs() < self.cfg.stand_tol) & upright

    def _update_metrics(self):
        super()._update_metrics()
        self.metrics["fall_class_max"][:] = self.class_max
        for i, c in enumerate(CLASS_NAMES):
            self.metrics[f"success_{c}"][:] = self.class_success[i]
        self.metrics["track_share"][:] = (self.mode == TRACK).float().mean()
        fall = self.mode == FALL
        self.metrics["retrieve_dist"][:] = self.ret_dist[fall].mean() if fall.any() else 0.0

    def _resample_command(self, env_ids: Sequence[int]):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # bookkeeping of the finished episodes
        was_track = env_ids[self.mode[env_ids] == TRACK]
        was_fall = env_ids[(self.mode[env_ids] == FALL) & (self.episode_steps[env_ids] > 0)]
        self._segment_curriculum(was_track)
        if len(was_fall):
            for c in range(len(CLASS_NAMES)):
                ids = was_fall[self.fall_class[was_fall] == c]
                if len(ids):
                    rate = self.succeeded[ids].float().mean()
                    w = 1.0 - (1.0 - self.cfg.success_ema) ** len(ids)
                    self.class_success[c] = (1 - w) * self.class_success[c] + w * rate
                    self.class_episodes[c] += len(ids)
            if (self.class_max < len(CLASS_NAMES) - 1 and self.class_success[self.class_max] >= self.cfg.unlock_success
                    and self.class_episodes[self.class_max] >= self.cfg.min_class_episodes):
                self.class_max += 1
                print(f"[RecoverCommand] fall class -> {CLASS_NAMES[self.class_max]} "
                      f"(success so far {self.class_success.tolist()})", flush=True)
        # new episodes
        track = torch.rand(len(env_ids), device=self.device) < self.cfg.track_prob
        self.mode[env_ids] = torch.where(track, TRACK, FALL)
        self.stand_timer[env_ids] = 0.0
        self.succeeded[env_ids] = False
        self.episode_steps[env_ids] = 0
        self._start_tracking(env_ids[track])
        self._start_fall(env_ids[~track])

    def _start_fall(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        cls = (torch.rand(n, device=self.device) * (self.class_max + 1)).long()
        lab = self.cfg.force_label
        if lab in CLASS_NAMES:               # recording: one class only
            cls = torch.full_like(cls, CLASS_NAMES.index(lab))
        self.fall_class[env_ids] = cls
        root = torch.zeros(n, 13, device=self.device)
        q = torch.zeros(n, len(self.robot.joint_names), device=self.device)
        for c in range(len(CLASS_NAMES)):
            m = cls == c
            if not m.any():
                continue
            rz, rq, rj = self.by_label[lab] if lab in self.by_label else self.starts[c]
            pick = torch.randint(0, len(rz), (int(m.sum()),), device=self.device)
            root[m, 2:3] = rz[pick] + 0.02
            # a random heading on top of the stored orientation (the states are heading-free)
            yaw = torch.rand(int(m.sum()), device=self.device) * 2 * np.pi
            zero = torch.zeros_like(yaw)
            root[m, 3:7] = math_utils.quat_mul(math_utils.quat_from_euler_xyz(zero, zero, yaw), rq[pick])
            q[m] = rj[pick]
        root[:, :2] = self.origin_xy[env_ids]
        lim = self.robot.data.soft_joint_pos_limits[env_ids]
        q = torch.minimum(torch.maximum(q, lim[..., 0]), lim[..., 1])
        self.robot.write_root_state_to_sim(root, env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        self._new_episode_noise(env_ids)
        self.pose_hist_pos[:, env_ids] = root[None, :, :3]
        self.pose_hist_quat[:, env_ids] = root[None, :, 3:7]
        self._retrieve(env_ids, self._features(q, root[:, 3:7], root[:, 2]), fresh=True)
        # (frame / segment stay as they were: the tracking terms are masked off in fall mode)
        self._update_goal()

    def _update_command(self):
        super()._update_command()
        self.episode_steps += 1
        if self.cfg.retrieve_contacts:
            k = self.cfg.retrieve_every
            ids = torch.nonzero((self.mode == FALL) & (self.episode_steps % k == (torch.arange(self.num_envs, device=self.device) % k))
                                ).squeeze(-1)
            if len(ids):
                r = self.robot.data
                self._retrieve(ids, self._features(r.joint_pos[ids], r.root_quat_w[ids], r.root_pos_w[ids, 2]))
        st = self.standing() & (self.mode == FALL)
        self.stand_timer = torch.where(st, self.stand_timer + self._env.step_dt, torch.zeros_like(self.stand_timer))
        self.succeeded |= self.stand_timer >= self.cfg.stand_hold_s

    def _update_goal(self):
        """fall episodes: the paper's goal-reaching goal, the goal (where the episode started) as odometry sees it,
        d / max(|d|, goal_radius_fall), and no relative heading (a get-up in place has no target heading; the paper's
        get-up success is the vertical error alone)"""
        super()._update_goal()
        if not hasattr(self, "mode"):
            return
        fall = self.mode == FALL
        if fall.any():
            goal_w = torch.cat([self.origin_xy, self.robot.data.root_pos_w[:, 2:3]], -1)
            d = self.to_base_yaw(goal_w[:, None], odom=True)[:, 0, :2]
            d = d / d.norm(dim=-1, keepdim=True).clamp(min=self.cfg.goal_radius_fall)
            self._command[fall] = torch.cat([d, torch.zeros_like(d[:, :1])], -1)[fall]


@configclass
class RecoverCommandCfg(MotionCommandCfg):
    class_type: type = RecoverCommand
    fall_pool: str = ""
    goal_radius_fall: float = 0.5         # the paper's r for goal reaching
    track_prob: float = 0.25
    ref_height_bands: tuple = ((0.40, 0.75), (0.20, 0.40), (0.0, 0.20))
    stand_height: float = 0.84
    stand_tol: float = 0.10
    upright_cos: float = 0.9
    stand_hold_s: float = 1.0
    unlock_success: float = 0.6
    min_class_episodes: int = 5000
    success_ema: float = 0.001          # per episode
    retrieve_contacts: bool = True      # fall episodes: contact targets from the retrieval planner (else none)
    retrieve_every: int = 5             # each env re-retrieves every this many policy steps (round robin over envs)
    retrieve_switch: float = 0.8        # switch frame only if the new best is this much closer than continuing along the clip
    retrieve_w_gravity: float = 2.0
    retrieve_w_height: float = 2.0
    force_label: str = ""               # recording only: "easy" / "medium" / "hard", or a fall-pool label (face_up, ...)
