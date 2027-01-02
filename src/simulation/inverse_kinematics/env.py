"""PolicyIK environment (task A4): the left arm in MuJoCo, reaching random goal poses.

One episode = one goal (or, with cfg.resample_goals, a new goal every goal_every steps). Each step:
    policy action a (7 numbers, about -1..1)
      -> move the accumulated joint reference:  z = clip(z + eta * beta * a)
      -> hold z as the PD position target and run the physics for one policy step
      -> read the arm, compute the reward, build the next observation
"""
from dataclasses import dataclass

import mujoco
import numpy as np

import pose_math as pm
from arm_model import LeftArm
from arm_sim import EPISODE_STEPS, Sim
from metrics import CONTROL_DT
from reward import PoseReward
from sampling import collision_free, sample_goal, sample_start


@dataclass
class EnvConfig:
    # TODO(A3): these are placeholders until the PD / action-scale tuning gives real numbers
    eta: float = 0.05            # largest reference change per step (rad) from a full-size action
    max_steps: int = EPISODE_STEPS   # episode time-out (steps): the shared value (160 = 5.3 s at 30 Hz)
    # Half-width of uniform noise on the joint-position and joint-velocity channels of the observation.
    # 0 for evaluation; the paper trains with 0.01.
    obs_noise: float = 0.0

    # Goal resampling (the paper's training): a new goal every goal_every steps WITHOUT moving the arm, so one
    # episode chains several attempts. Off by default: evaluation uses one goal per episode.
    resample_goals: bool = False
    goal_every: int = 120            # steps between goals (4 s at 30 Hz)

    # Near-goal starts (the paper's "reverse curriculum", Appendix H): with probability near_goal_prob, an episode starts
    # close to its goal (the goal's joint angles plus a random offset of up to near_goal_noise rad per joint) instead of at a
    # random pose. Most of a normal episode is spent on the approach, so the policy gets little practice at the final
    # correction and at holding still. Off by default: evaluation always starts at a random pose.
    near_goal_prob: float = 0.0
    near_goal_noise: float = 0.08    # rad, the largest offset per joint

    # Hard cases (not in the paper). The trained policy fails on about 1 episode in 8, always with the arm pinned at one or
    # more joint limits, and goals within 5% of a joint limit fail about twice as often as the rest. So, with these
    # probabilities (off by default; evaluation is unchanged), training practices them more:
    #   edge_goal_prob: the goal is drawn again (up to 30 tries) until one of its joints is within 5% of a limit
    #   hard_start_prob: the start has 1-3 random joints pinned at a limit (a far-from-goal start, never combined with near-goal)
    edge_goal_prob: float = 0.0
    hard_start_prob: float = 0.0

    # Goal bands (off by default). With band_goals, every goal is drawn in one of two bands of "how far the goal's closest joint
    # is from a joint limit, as a fraction of its range": with probability center_goal_prob it is 20% or more (rare: 2% of random
    # goals, so it is redrawn until it fits), otherwise 5% to 20%. Goals within 5% of a limit are left out.
    band_goals: bool = False
    center_goal_prob: float = 0.5

    # Paper setup: actions are not clipped to [-1, 1] (its rl_games config clips at 100). The default keeps the clip.
    clip_action: bool = True
    # Joint speed cap (rad/s) on the accumulated reference z: if a step would move any joint faster, the WHOLE action is
    # shrunk by one factor (same direction, smaller size). 0 = off. The real arm's joint_command caps at 90 deg/s = 1.57.
    max_ref_speed: float = 0.0

    # Error-dependent action gain beta (paper Eq. 6). beta is 1 once either error is above its upper threshold u, and
    # beta_min once both are below their lower l. The lower thresholds are the paper's (Appendix A). The UPPER ones are
    # about 3x wider than the paper's (9.31 mm, 2.328 deg): on this arm a full step at beta = 1 moves the tool 10-30 mm,
    # so at 1 cm of error the policy overshot every step and thrashed (tool speed 11.7 mm per step at the end of an
    # episode). Shrinking the step from 30 mm / 7.5 deg on gives it room to approach calmly.
    beta_min: float = 0.1
    l_pos: float = 0.5e-3                # m
    u_pos: float = 30e-3                 # m
    l_rot: float = np.radians(0.415)     # rad
    u_rot: float = np.radians(7.5)       # rad


def gain(e, l, u, beta_min):
    """One error e -> a gain from beta_min (e <= l) rising in a straight line to 1 (e >= u)."""
    return beta_min + (1.0 - beta_min) * float(np.clip((e - l) / (u - l), 0.0, 1.0))


class PolicyIKEnv:
    def __init__(self, cfg=None, seed=0):
        self.cfg = cfg or EnvConfig()
        # The arm and its physics come from arm_sim.Sim, the settings the team agreed on (1/600 s physics, 20 substeps
        # per 30 Hz control step, implicit-fast integrator). Don't set those here. No gravity compensation, as in the paper.
        self.sim = Sim(gravity_comp=False)
        self.arm = self.sim.arm
        self.model, self.data = self.sim.model, self.sim.data
        self.seed(seed)
        self.reward = PoseReward()

        # A second copy of the arm only for sampling goals and starts. sample_goal moves the arm it is given to
        # compute the goal pose, which would teleport the simulated arm in the middle of an episode.
        self.goal_arm = LeftArm()

        # joint limits as two (7,) arrays, made once: arm.limits is (7, 2) with columns [lower, upper]
        self.lo = self.arm.limits[:, 0].copy()
        self.hi = self.arm.limits[:, 1].copy()

        self.z = None           # accumulated joint reference (7,)
        self.p_goal = None       # goal tool position (3,)
        self.R_goal = None       # goal tool orientation (3, 3)
        self.t = 0               # steps since reset
        self.best_so_far = None
        self.a_prev = None
        

    def seed(self, seed):
        """(Re)start the random generators: one for goals and starts, and a separate one for observation noise,
        so turning noise on or off never changes which goals and starts you get."""
        self.rng = np.random.default_rng(seed)
        self.noise_rng = np.random.default_rng([seed, 1])

    def reset(self):
        """New goal and start pose. Returns the first observation."""
        self.t = 0 # reset steps
        self.best_so_far = None # reset best
        self.a_prev = np.zeros(7) # no previous action at the start of an episode
        self.q_goal, self.p_goal, self.R_goal = self._draw_goal()
        start_q = sample_start(self.goal_arm, self.rng) # Random angle positions for joints
        # With near_goal_prob the draw above is replaced by a start near the goal (the random numbers are only drawn
        # when the option is on, so with it off the goals and starts are the same as before it existed)
        near = self.cfg.near_goal_prob > 0 and self.rng.random() < self.cfg.near_goal_prob
        if near:
            start_q = self._near_start(self.q_goal)
        if self.cfg.edge_goal_prob > 0 and self.rng.random() < self.cfg.edge_goal_prob:
            self._edge_goal()
        if not near and self.cfg.hard_start_prob > 0 and self.rng.random() < self.cfg.hard_start_prob:
            start_q = self._pinned_start(start_q)
        self.z = start_q.copy()

        # Puts the left arm at start_q, points the motors at it, zeroes the velocities and runs forward kinematics
        self.sim.reset(start_q)

        p_t, R_t = self._tool_pose()
        e_pos, e_rot = pm.pose_errors(p_t, R_t, self.p_goal, self.R_goal)
        rho0 = pm.rho(e_pos, e_rot)
        self.reward.reset(rho0)

        return self._observation()

    def step(self, action):
        """Apply one action. Returns (obs, reward, terminated, truncated, info)."""
        action = np.clip(np.array(action), -1, 1, out=None) if self.cfg.clip_action else np.array(action, dtype=float)

        p_t, R_t = self._tool_pose()
        e_pos, e_rot = pm.pose_errors(p_t, R_t, self.p_goal, self.R_goal)

        # Compute stuff
        self.rho = pm.rho(e_pos, e_rot)
        c = self.cfg
        e_p, e_R = np.linalg.norm(e_pos), np.linalg.norm(e_rot)        # m and rad
        self.beta = max(gain(e_p, c.l_pos, c.u_pos, c.beta_min), gain(e_R, c.l_rot, c.u_rot, c.beta_min))
        if c.max_ref_speed > 0:
            biggest = c.eta * self.beta * float(np.max(np.abs(action)))        # largest joint move this step (rad)
            cap = c.max_ref_speed * CONTROL_DT
            if biggest > cap:
                action = action * (cap / biggest)
        self.z = np.clip(self.z + self.cfg.eta * self.beta * action, self.lo, self.hi)

        # Sets the motor targets to z and runs the 20 physics substeps of one control step
        self.sim.step(self.z)

        # Get new data
        q = self.data.qpos[self.arm.qadr]
        qd = self.data.qvel[self.arm.qadr]
        p_t, R_t = self._tool_pose()

        reward, terms = self.reward.step(p_t, R_t, self.p_goal, self.R_goal, q, qd, action, self.lo, self.hi,
                                         q_rest=self.arm.rest)

        self.t += 1

        truncated = False
        terminated = False
        if self.t >= self.cfg.max_steps:
            truncated = True

        self.a_prev = action

        # Every goal_every steps, a new goal while the arm stays where it is (not on the last step of the episode)
        if self.cfg.resample_goals and not truncated and self.t % self.cfg.goal_every == 0:
            self._resample_goal(p_t, R_t)

        return self._observation(), reward, terminated, truncated, terms

    def _near_start(self, q_goal):
        """A start pose close to the goal: the goal's joint angles plus a random offset. The size of the offset is itself
        random (from 5 mrad up to near_goal_noise), so the starts range from millimeters to a few centimeters away."""
        scale = self.rng.uniform(0.005, self.cfg.near_goal_noise)
        for _ in range(10):
            q = np.clip(q_goal + self.rng.uniform(-scale, scale, q_goal.shape), self.lo, self.hi)
            if collision_free(self.goal_arm, q):
                return q
        return q_goal.copy()               # the goal's own joint angles are collision-free by construction

    def _draw_goal(self):
        """A new goal (q, p, R). With cfg.band_goals only one from the 20%+ band or the 5-20% band (see EnvConfig)."""
        if not self.cfg.band_goals:
            return sample_goal(self.goal_arm, self.rng)
        lo_frac, hi_frac = (0.20, np.inf) if self.rng.random() < self.cfg.center_goal_prob else (0.05, 0.20)
        for _ in range(500):
            q, p, R = sample_goal(self.goal_arm, self.rng)
            if lo_frac <= self._edge_fraction(q) < hi_frac:
                return q, p, R
        return q, p, R               # (no goal in the band after 500 draws: practically never)

    def _edge_fraction(self, q):
        """How close the closest joint of q is to one of its limits, as a fraction of that joint's range."""
        return float(np.min(np.minimum(q - self.lo, self.hi - q) / (self.hi - self.lo)))

    def _edge_goal(self):
        """Replace the goal by one with a joint within 5% of a limit (the last draw is kept if none is found)."""
        for _ in range(30):
            self.q_goal, self.p_goal, self.R_goal = sample_goal(self.goal_arm, self.rng)
            if self._edge_fraction(self.q_goal) < 0.05:
                return

    def _pinned_start(self, q):
        """q with 1-3 random joints moved onto a joint limit (just inside it); q itself if every try collides."""
        for _ in range(10):
            out = q.copy()
            joints = self.rng.choice(len(q), size=self.rng.integers(1, 4), replace=False)
            for j in joints:
                out[j] = self.lo[j] + 0.005 * (self.hi[j] - self.lo[j]) if self.rng.random() < 0.5 \
                    else self.hi[j] - 0.005 * (self.hi[j] - self.lo[j])
            if collision_free(self.goal_arm, out):
                return out
        return q

    def _resample_goal(self, p_t, R_t):
        """Pick a new goal for the arm's current pose (p_t, R_t) and restart the per-goal memory."""
        self.q_goal, self.p_goal, self.R_goal = self._draw_goal()
        self.best_so_far = None        # the running best starts again at the new goal's rho (set in _observation)
        e_pos, e_rot = pm.pose_errors(p_t, R_t, self.p_goal, self.R_goal)
        # a_prev is kept: the arm keeps moving, so the action-rate cost continues from the last action
        self.reward.reset(pm.rho(e_pos, e_rot), a_prev=self.a_prev)

    def _tool_pose(self):
        """Current tool point position (3,) and orientation (3, 3) in the base frame, read from the simulation."""
        # mj_step leaves positions of bodies and sites one physics substep old, so recompute them first
        mujoco.mj_forward(self.model, self.data)
        return self.sim.tcp_pose()

    def _observation(self):
        """The 54-number observation, in the order of Eq. 3 of the PolicyIK paper (float32):
        joints - rest (7), joint velocities (7), goal position (3), keypoint errors (9), coarse error (6),
        fine error (6), best-so-far features (2), command state z - q (7), previous action (7)."""
        blocks = []    # each piece of the observation is appended here, and joined once at the end

        # get position and velocity of all joints
        q = self.data.qpos[self.arm.qadr]
        qd = self.data.qvel[self.arm.qadr]

        # Training noise goes on these two channels only (the paper's Appendix A). The physics, the reward and the
        # command state z - q below all use the true values.
        q_obs, qd_obs = q, qd
        if self.cfg.obs_noise > 0:
            n = self.cfg.obs_noise
            q_obs = q + self.noise_rng.uniform(-n, n, q.shape)
            qd_obs = qd + self.noise_rng.uniform(-n, n, qd.shape)

        blocks.append(q_obs - self.arm.rest) # Current joints - rest joints
        blocks.append(qd_obs) # Adds velocities

        blocks.append(self.p_goal)
        p_t, R_t = self._tool_pose()
        e_pos, e_rot = pm.pose_errors(p_t, R_t, self.p_goal, self.R_goal)
        blocks.append(pm.keypoint_errors(p_t, R_t, self.p_goal, self.R_goal))

        rho = pm.rho(e_pos, e_rot)
        self.best_so_far, features = pm.best_so_far(self.best_so_far, rho)    # call once per observation

        coarse, fine = pm.pose_feedback(p_t, R_t, self.p_goal, self.R_goal)
        blocks.append(coarse)
        blocks.append(fine)
        blocks.append(features)

        blocks.append(self.z - q)
        blocks.append(self.a_prev)

        return np.concatenate(blocks).astype(np.float32)
