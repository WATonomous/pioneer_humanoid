"""One Pioneer, five policies, driven from the keyboard: flat walking, rough-terrain walking, straight stairs, climbing
over a box, and the get-up policy, which takes over by itself whenever the robot is down and hands back once it has stood
for a second.

    tools/demo/run_demo.sh                                  # window, from the host
    tools/demo/run_demo.sh --headless --autotest            # scripted run, prints what happened

Keys (in the Isaac window): W walk forward, A / D step left / right, Q / E rotate left / right (no walking backwards: the
walkers weren't trained for it); 0 pick the walking policy from where the robot is (default), 1 flat, 2 rough, 3 stairs;
7 / 8 / 9 put the robot at the start of the flat / rough / stair area; B a volley of balls; R reset.

The box is ahead of the start. 6 puts the robot in front of it; 4 climbs over it from there. In auto mode, walking up to
the box within reach also starts the climb. H changes the box's height. It can be climbed from either side.

The robot is the get-up task's 29-joint model. Walking keeps the motor limits the walkers were trained with, which are
faster at the hips and ankles than the real motors; get-up runs on the real, derated ones.
Real time comes from doing only what one robot needs: one vectorised motor model for all joints, no rewards or
terminations, the get-up observations only while that policy drives, at most 30 frames a second, physics on the CPU.

Sim only.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
parser = argparse.ArgumentParser()
parser.add_argument("--getup", default=os.path.join(REPO, "models", "pioneer_humanoid_getup", "model_8398.pt"))
parser.add_argument("--vault", default=os.path.join(REPO, "models", "pioneer_box_vault", "model_3999.pt"))
parser.add_argument("--balls", type=int, default=15)
parser.add_argument("--autotest", action="store_true", help="a scripted run instead of the keyboard")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(rendering_mode="performance")
args = parser.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "tools", "fall_recovery"))
import getup_play  # noqa: E402
import vault  # noqa: E402
import walkers  # noqa: E402

torch.set_num_threads(1)                     # one robot: the tensors are tiny, thread hand-offs cost more than they save
STARTS = {"flat": (0.0, 0.0, math.pi / 2), "rough": (0.0, -3.3, -math.pi / 2), "stairs": (*walkers.STAIRS_START, math.pi / 2),
          "box": (vault.CENTRE[0] - vault.DEPTH / 2 - vault.AWAY, vault.CENTRE[1] + vault.LATERAL, vault.HEADING)}
MOVE_KEYS = ("W", "A", "D", "Q", "E")
POLICY_KEYS = {"KEY_0": "auto", "KEY_1": "flat", "KEY_2": "rough", "KEY_3": "stairs"}
PLACE_KEYS = {"KEY_6": "box", "KEY_7": "flat", "KEY_8": "rough", "KEY_9": "stairs", "R": "flat"}
COLOURS = {"flat": (0.2, 0.8, 0.3), "rough": (0.9, 0.6, 0.1), "stairs": (0.2, 0.5, 1.0), "get-up": (0.95, 0.1, 0.1),
           "vault": (0.7, 0.2, 0.9)}
MOTOR_ATTRS = ("stiffness", "damping", "effort_limit", "stall", "velocity_limit")
READY = 0.6                                  # s of standing before the climb


def parked(ball: int) -> tuple:
    return (14.0 + 0.6 * ball, -14.0, 0.22)


class Demo:
    def __init__(self):
        cfg = getup_play.one_robot_cfg(args.device)
        for name in list(vars(cfg.events)):          # a nominal robot, nothing randomised
            if name != "motors":
                setattr(cfg.events, name, None)
        for name in list(vars(cfg.rewards)):         # nothing is learned here
            setattr(cfg.rewards, name, None)
        cfg.scene.box = vault.box_cfg()
        # the get-up task keeps a margin from the motors' peak torque and speed; the climb was trained without one
        self.margins = (cfg.events.motors.params["torque_margin"], cfg.events.motors.params["speed_margin"])
        for b in range(args.balls):
            setattr(cfg.scene, f"ball_{b}", getup_play.ball_cfg(b, radius=0.22, mass=3.0, parked_at=parked(b)))
        env, self.getup = getup_play.load_policy(gym.make(getup_play.TASK, cfg=cfg), args.getup)
        self.u = env.unwrapped
        self.dev, self.dt = self.u.device, self.u.step_dt
        self.cmd = self.u.command_manager.get_term("motion")
        self.cmd.class_max = 2
        self.robot = self.u.scene["robot"]
        self.balls = [self.u.scene[f"ball_{b}"] for b in range(args.balls)]
        self.default = self.robot.data.default_joint_pos.clone()
        self.terrain = walkers.Terrain(self.dev)
        self.walkers = walkers.Walkers(self.robot, self.terrain)
        self.vault = vault.Vault(self.robot, self.u.scene["box"], args.vault)

        # the get-up motors as configured, to switch back to after walking
        self.originals = {n: {k: getattr(a, k).clone() for k in MOTOR_ATTRS} for n, a in self.robot.actuators.items()}
        self.joint_vel_limits = self.robot.data.joint_vel_limits.clone()
        self.motor = {}                              # MOTOR_ATTRS over all joints, for drive()
        self.robot._apply_actuator_model = self.drive
        # retrieval must see the height above the local ground, not above z = 0
        self.ground = 0.0
        features = self.cmd._features
        self.cmd._features = lambda q, quat, z: features(q, quat, z - self.ground)

        self.state, self.walk, self.policy_mode = "walk", "flat", "auto"
        self.held = set()
        self.command = torch.zeros(1, 3, device=self.dev)
        self.stand_t, self.zone_t, self.blend = 0.0, 0.0, 1.0
        self.ready_t = 0.0
        self.obs = None

    # ---- motors and simulation ---------------------------------------------------------------------------------------
    def set_motors(self, walking: bool, climbing: bool = False):
        """the motor limits and gains of the policy about to drive"""
        joint_vel_limits = self.joint_vel_limits.clone()
        for name, act in self.robot.actuators.items():
            for attr, value in self.originals[name].items():
                getattr(act, attr)[:] = value
            if climbing:
                torque, speed = self.margins
                act.effort_limit /= torque
                act.stall /= torque
                act.velocity_limit /= speed
            if not walking:
                continue
            if name == "waist":                      # rigid in the walking model: hold it stiffer
                act.stiffness *= 3.0
                act.damping *= 3.0
            joints = torch.arange(self.robot.num_joints, device=self.dev)[act.joint_indices].tolist()
            for k, j in enumerate(joints):
                kind = self.robot.joint_names[j].rsplit("_", 1)[0]
                if kind in walkers.LEG_LIMITS:       # a flat torque cap, the speed limit in PhysX
                    effort, joint_vel_limits[:, j] = walkers.LEG_LIMITS[kind]
                    act.effort_limit[:, k], act.stall[:, k], act.velocity_limit[:, k] = effort, 1.0e9, 1.0e9
        self.robot.write_joint_velocity_limit_to_sim(joint_vel_limits)
        for attr in MOTOR_ATTRS:
            full = self.motor.setdefault(attr, torch.zeros_like(self.default))
            for act in self.robot.actuators.values():
                full[:, act.joint_indices] = getattr(act, attr)

    def drive(self):
        """the actuator groups' work (getup.DelayedMotor at zero delay: PD under a torque-speed line) for all joints at once"""
        kp, kd, peak, stall, no_load = (self.motor[k] for k in MOTOR_ATTRS)
        d = self.robot.data
        torque = kp * (d.joint_pos_target - d.joint_pos) + kd * (d.joint_vel_target - d.joint_vel) + d.joint_effort_target
        ratio = d.joint_vel / no_load
        hi = torch.minimum(stall * (1.0 - ratio), peak).clamp(min=0.0)
        lo = torch.maximum(stall * (-1.0 - ratio), -peak).clamp(max=0.0)
        applied = torch.clamp(torque, lo, hi)
        d.computed_torque[:] = torque
        d.applied_torque[:] = applied
        self.robot._joint_effort_target_sim[:] = applied

    def observe(self):
        """the get-up policy's observations, one step further in their history"""
        return TensorDict(self.u.observation_manager.compute(update_history=True), batch_size=[1])

    def simulate(self, action: torch.Tensor):
        """one policy step: env.step without the training bookkeeping (and without rendering: the main loop does that)"""
        u = self.u
        u.action_manager.process_action(action)
        for _ in range(u.cfg.decimation):
            u.action_manager.apply_action()
            u.scene.write_data_to_sim()
            u.sim.step(render=False)
            u.scene.update(dt=u.physics_dt)
        u.episode_length_buf += 1
        if self.state == "get-up":
            self.cmd._update_command()
            self.obs = self.observe()

    # ---- modes and keys ----------------------------------------------------------------------------------------------
    def enter_getup(self):
        self.state = "get-up"
        self.stand_t = 0.0
        self.set_motors(walking=False)
        getup_play.restart_retrieval(self.cmd)
        self.cmd.odom_drift[:] = 0.0
        self.cmd.pose_hist_pos[:] = self.robot.data.root_pos_w[:1]
        self.cmd.pose_hist_quat[:] = self.robot.data.root_quat_w[:1]
        self.u.action_manager.reset()
        self.u.observation_manager.reset()
        self.obs = self.observe()

    def enter_walk(self, blend: bool):
        """``blend``: ease from the pose the get-up policy left into the walker's"""
        self.state = "walk"
        self.set_motors(walking=True)
        self.walkers.reset()
        self.command[:] = 0.0
        self.blend = 0.0 if blend else 1.0
        self.blend_from = self.robot.data.joint_pos_target.clone()

    def place(self, zone: str):
        """the robot standing at the start of ``zone``, the balls put away"""
        x, y, yaw = STARTS[zone]
        self.walk = "flat" if zone == "box" else self.walk
        self.ground = float(self.terrain.height(torch.tensor([[x, y]], device=self.dev), 3.0)[0])
        root = torch.zeros(1, 13, device=self.dev)
        root[0, :3] = torch.tensor([x, y, self.ground + 0.86], device=self.dev)
        root[0, 3], root[0, 6] = math.cos(yaw / 2), math.sin(yaw / 2)
        self.robot.write_root_state_to_sim(root)
        self.robot.write_joint_state_to_sim(self.default, torch.zeros_like(self.default))
        self.robot.reset()
        for b, ball in enumerate(self.balls):
            ball.write_root_pose_to_sim(torch.tensor([[*parked(b), 1.0, 0.0, 0.0, 0.0]], device=self.dev))
            ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))
        self.enter_walk(blend=False)

    def prepare_vault(self):
        """stop and stand for a moment, then climb"""
        self.state, self.ready_t = "ready", 0.0
        print(f"[demo] box within reach: climbing over {self.vault.height:.2f} m", flush=True)

    def enter_vault(self):
        self.state = "vault"
        self.set_motors(walking=False, climbing=True)
        self.vault.start()
        self.landed_t = 0.0

    def key(self, name: str, pressed: bool):
        if name in MOVE_KEYS:
            self.held.add(name) if pressed else self.held.discard(name)
        elif not pressed:
            return
        elif name in POLICY_KEYS:
            self.policy_mode = POLICY_KEYS[name]
            print(f"[demo] walking policy: {self.policy_mode}", flush=True)
        elif name in PLACE_KEYS:
            self.place(PLACE_KEYS[name])
        elif name == "KEY_4" and self.state == "walk":
            ok, why = self.vault.in_reach()
            self.prepare_vault() if ok else print(f"[demo] can't climb from here: {why}", flush=True)
        elif name == "H" and self.state == "walk":
            if abs(float(self.robot.data.root_pos_w[0, 0]) - vault.CENTRE[0]) > vault.DEPTH / 2 + 0.5:
                self.vault.next_height()
                print(f"[demo] box height {self.vault.height:.2f} m", flush=True)
        elif name == "B":
            getup_play.throw(self.robot, self.balls, speed=11.0)

    # ---- control -----------------------------------------------------------------------------------------------------
    def floor(self, p: torch.Tensor, reach: float) -> float:
        """what is under the point ``p``: terrain or box top, looking down from ``reach`` above it"""
        terrain = float(self.terrain.height(p[None, :2], float(p[2]) + reach)[0])
        box = float(self.vault.under(p[None, :2])[0])
        return max(terrain, box if box < float(p[2]) + reach else 0.0)

    def zone(self) -> str:
        """which walking policy fits the ground around the robot"""
        p = self.robot.data.root_pos_w[0]
        x, y = float(p[0]), float(p[1])
        x0, x1, y0, y1 = walkers.ROUGH_BOX
        if x0 - 0.5 < x < x1 + 0.5 and y0 - 0.5 < y < y1 + 0.5:
            return "rough"
        if y > walkers.STAIRS_START[1] - 3.0:
            offsets = torch.arange(-1.0, 1.01, 0.2, device=self.dev)
            around = torch.cartesian_prod(offsets, offsets) + p[:2]
            if float(self.terrain.height(around, float(p[2]) + 0.6).max()) > 0.03:
                return "stairs"
        return "flat"

    def update_command(self):
        """the velocity command from the held keys, ramped"""
        vx = walkers.POLICIES[self.walk][3] if "W" in self.held else 0.0
        vy = 0.3 * (("A" in self.held) - ("D" in self.held))
        wz = 0.8 * (("Q" in self.held) - ("E" in self.held))
        if self.walk == "stairs":
            vy = 0.0
            if wz == 0.0 and vx > 0.0:               # trained walking along the course: hold its axis (either way)
                yaw = float(math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w[:1])[2][0])
                axis = math.pi / 2 if math.sin(yaw) >= 0 else -math.pi / 2
                wz = max(-0.5, min(0.5, 0.5 * math.atan2(math.sin(axis - yaw), math.cos(axis - yaw))))
        goal = torch.tensor([[vx, vy, wz]], device=self.dev)
        self.command += (goal - self.command).clamp(-2.0 * self.dt, 2.0 * self.dt)

    def switch_policies(self):
        """to the get-up policy when down, back once stood for 1 s; the walker that fits the ground (after 0.4 s on it)"""
        r = self.robot.data
        p = r.root_pos_w[0]
        if self.state == "vault":                    # leaning and crouching on the box is part of it
            self.finish_vault()
            return
        self.ground = self.floor(p, 0.1)
        height, upright = float(p[2]) - self.ground, float(-r.projected_gravity_b[0, 2])
        if self.state == "get-up":
            still = float(r.root_lin_vel_w[0].norm()) < 0.4
            self.stand_t = self.stand_t + self.dt if (height > 0.74 and upright > 0.93 and still) else 0.0
            if self.stand_t < 1.0:
                return
            print("[demo] standing again: back to walking", flush=True)
            self.enter_walk(blend=True)
        elif upright < 0.6 or height < 0.5:
            print(f"[demo] down (height {height:.2f} m, upright {upright:.2f}): get-up policy", flush=True)
            self.enter_getup()
            return
        if self.state == "ready":
            return
        if self.policy_mode == "auto" and "W" in self.held and self.vault.in_reach()[0]:
            self.prepare_vault()
            return
        wanted = self.zone() if self.policy_mode == "auto" else self.policy_mode
        self.zone_t = self.zone_t + self.dt if wanted != self.walk else 0.0
        if wanted != self.walk and (self.zone_t > 0.4 or self.policy_mode != "auto"):
            print(f"[demo] {self.walk} -> {wanted} policy", flush=True)
            self.walk, self.zone_t = wanted, 0.0
            self.walkers.last_action[:] = 0.0

    def finish_vault(self):
        """back to walking once it has landed past the box and is steady (or the climb has run its time on its feet); to the
        get-up policy if it ended on the floor"""
        r = self.robot.data
        p = r.root_pos_w[0]
        height, upright = float(p[2]) - self.floor(p, 0.1), float(-r.projected_gravity_b[0, 2])
        fallen = float(p[2]) < 0.4 and upright < 0.5
        past = self.vault.direction * (float(p[0]) - vault.CENTRE[0]) - vault.DEPTH / 2
        self.landed_t = self.landed_t + self.dt if (past > 0.35 and upright > 0.93 and height > 0.74) else 0.0
        if not fallen and self.vault.time < vault.DURATION and self.landed_t < 1.0:
            return
        if not fallen and upright > 0.85 and height > 0.65:
            over = self.vault.direction * (float(p[0]) - vault.CENTRE[0]) > vault.DEPTH / 2
            print(f"[demo] {'over the box' if over else 'did not get over'} after {self.vault.time:.1f} s: back to walking",
                  flush=True)
            self.enter_walk(blend=True)
        else:
            print(f"[demo] fell during the climb (height {height:.2f} m): get-up policy", flush=True)
            self.ground = self.floor(p, 0.1)
            self.enter_getup()

    def step(self):
        self.switch_policies()
        if self.state == "get-up":
            action = self.getup(self.obs)
        elif self.state == "vault":
            action = (self.vault.targets(self.dt) - self.default) / 0.25
        else:
            self.update_command()
            if self.state == "ready":                # stand still in front of the box, then hand over
                self.command[:] = 0.0
                self.ready_t += self.dt
            target = self.walkers.targets(self.walk, self.command, self.dt)
            if self.blend < 1.0:
                self.blend = min(1.0, self.blend + self.dt / 0.5)
                target = self.blend_from + self.blend * (target - self.blend_from)
            action = (target - self.default) / 0.25
        self.simulate(action.clone())
        if self.state == "ready" and self.ready_t >= READY:
            self.enter_vault()

    @property
    def policy_name(self):
        return self.state if self.state in ("get-up", "vault") else self.walk


# (time s, key, pressed): flat walking, two volleys, rough ground, the stairs
SCRIPT = [(1.0, "W", True), (4.0, "W", False), (5.0, "B", True), (7.0, "B", True), (13.0, "W", True), (15.0, "W", False),
          (17.0, "KEY_8", True), (18.0, "W", True), (28.0, "W", False), (30.0, "KEY_9", True), (31.0, "W", True),
          (50.0, "W", False),
          # the box: put in front of it, climb on request
          (54.0, "KEY_6", True), (56.0, "KEY_4", True)]
SCRIPT_END = 68.0


def subscribe_keyboard(queue: list):
    """key events of the Isaac window into ``queue``: they arrive in the middle of a simulation step"""
    import carb
    import omni.appwindow

    def on_key(event, *_):
        if event.type in (carb.input.KeyboardEventType.KEY_PRESS, carb.input.KeyboardEventType.KEY_RELEASE):
            queue.append((event.input.name, event.type == carb.input.KeyboardEventType.KEY_PRESS))
        return True

    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    return carb.input.acquire_input_interface().subscribe_to_keyboard_events(keyboard, on_key)


class Window:
    """draws the window and paces the loop to real time; a ball over the robot shows the active policy"""

    def __init__(self, demo: Demo):
        self.demo = demo
        self.marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/policy", markers={
            k.replace("-", "_"): sim_utils.SphereCfg(radius=0.07, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c))
            for k, c in COLOURS.items()}))                   # (USD names can't hold a hyphen)
        self.due = self.last_frame = self.report_t = time.perf_counter()
        self.frames = self.steps = 0

    def update(self, eye: torch.Tensor, look: torch.Tensor):
        """after each simulation step: a frame if there is time for one, then wait until the step is due"""
        demo, now = self.demo, time.perf_counter()
        self.steps += 1
        self.due = max(self.due + demo.dt, now - 0.1)                   # no catching up for ever
        # up to 30 frames a second, skipped while the simulation is behind (but never fewer than 10 a second)
        if (now - self.last_frame >= 1.0 / 30.0 and now - self.due < 0.02) or now - self.last_frame >= 0.1:
            above = demo.robot.data.root_pos_w[:1] + torch.tensor([0.0, 0.0, 1.0], device=demo.dev)
            self.marker.visualize(translations=above, marker_indices=torch.tensor([list(COLOURS).index(demo.policy_name)]))
            demo.u.sim.set_camera_view(eye=tuple(eye.tolist()), target=tuple(look.tolist()))
            demo.u.sim.render()
            self.last_frame, self.frames = now, self.frames + 1
        time.sleep(max(0.0, self.due - time.perf_counter()))
        since = time.perf_counter() - self.report_t
        if since >= 5.0:
            print(f"[demo] speed {self.steps * demo.dt / since:.2f}x real time, {self.frames / since:.0f} frames/s", flush=True)
            self.report_t, self.frames, self.steps = time.perf_counter(), 0, 0


def main():
    demo = Demo()
    script = list(SCRIPT) if args.autotest else []
    queue = []
    if not args.autotest:
        subscription = subscribe_keyboard(queue)  # noqa: F841
        print(__doc__, flush=True)
    window = None if args.headless else Window(demo)
    with torch.inference_mode():
        demo.place("flat")
        step, look = 0, demo.robot.data.root_pos_w[0].clone()
        while app.is_running():
            t = step * demo.dt
            if args.autotest and t >= SCRIPT_END:
                break
            while script and t >= script[0][0]:
                queue.append(script.pop(0)[1:])
            while queue:
                demo.key(*queue.pop(0))
            demo.step()
            step += 1
            p = demo.robot.data.root_pos_w[0]
            look = p.clone() if float((p - look).norm()) > 3.0 else look + 0.06 * (p - look)    # smoothed; jumps with R etc.
            eye = look + torch.tensor([3.0, -2.6, 1.1], device=demo.dev)
            if args.autotest and step % 50 == 0:
                print(f"[demo] t={t:5.1f}s {demo.policy_name:7s} pos ({float(p[0]):5.2f}, {float(p[1]):6.2f}) height "
                      f"{float(p[2]) - demo.ground:.2f} (base z {float(p[2]):.2f}) cmd vx {float(demo.command[0, 0]):.2f}", flush=True)
            if window:
                window.update(eye, look)
    print("[demo] done", flush=True)
    os._exit(0)                          # app.close() can hang for minutes holding the GPU


if __name__ == "__main__":
    main()
