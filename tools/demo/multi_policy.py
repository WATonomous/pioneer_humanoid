"""One Pioneer, four policies, driven from the keyboard: flat walking, rough-terrain walking, straight stairs, and the
get-up policy, which takes over by itself whenever the robot is down and hands back once it has stood for a second.

    isaaclab.sh -p tools/demo/multi_policy.py                       # window (tools/demo/run_demo.sh)
    isaaclab.sh -p tools/demo/multi_policy.py --headless --autotest # scripted run, prints what happened
    ... --autotest --record demo.mp4                                # the same, filmed

Keys (in the Isaac window): W walk forward, A / D step left / right, Q / E rotate left / right (no walking backwards: the
walkers weren't trained for it);
0 pick the walking policy from where the robot is (default), 1 flat, 2 rough, 3 stairs;
7 / 8 / 9 put the robot at the start of the flat / rough / stair area; B a volley of balls; R reset.

The robot is the get-up task's 29-joint model. The walking policies drive its 12 leg joints (arms swung on their gait clock,
the rest held) and keep the motor limits they were trained with, which are faster at the hips and ankles than the real
motors; the get-up policy runs on its own (real, derated) motor limits. --real_motors keeps those for walking too.
It runs in real time by doing only what one robot needs: one vectorised motor model for all joints, no rewards or
terminations, the get-up policy's observations only while it drives, 30 frames a second, physics on the CPU.

Sim only.
"""
import argparse
import os

from isaaclab.app import AppLauncher

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
parser = argparse.ArgumentParser()
parser.add_argument("--getup", default=os.path.join(REPO, "outputs", "rl", "getup", "model_8398.pt"))
parser.add_argument("--balls", type=int, default=15)
parser.add_argument("--real_motors", action="store_true", help="walk on the get-up policy's motor limits too")
parser.add_argument("--autotest", action="store_true", help="a scripted run instead of the keyboard")
parser.add_argument("--record", default="", help="mp4 (with --autotest)")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(rendering_mode="performance")
args = parser.parse_args()
if args.record:
    args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402
import time  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import trimesh  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as math_utils  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.sensors import CameraCfg  # noqa: E402
from isaaclab.terrains.utils import create_prim_from_mesh  # noqa: E402
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import humanoid_rl_tasks  # noqa: E402,F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg  # noqa: E402
from pioneer_humanoid.getup import getup_cfg  # noqa: E402

torch.set_num_threads(1)                     # one robot: the tensors are tiny, thread hand-offs cost more than they save
TASK = "Isaac-Getup-Recover-PioneerHumanoid-v0"
LEGS = ["Hip_F_L", "Hip_F_R", "Hip_A_L", "Hip_A_R", "Hip_R_L", "Hip_R_R", "Knee_L", "Knee_R", "Ankle_P_L", "Ankle_P_R",
        "Ankle_R_L", "Ankle_R_R"]
# the walking tasks' (effort Nm, speed rad/s) per leg joint (pioneer_humanoid.leg_only on the branch they were trained on)
WALK_LIMITS = {"Hip_F": (222.0, 3.6652), "Hip_A": (120.0, 20.944), "Hip_R": (60.0, 20.42), "Knee": (222.0, 3.6652),
               "Ankle_P": (60.0, 20.42), "Ankle_R": (60.0, 20.42)}
# walking policies: checkpoint, foot predictor, patch rows behind the heel (None: blind), forward speed
WALKERS = {
    "flat": ("models/pioneer_whole_body_flat/model_2299.pt", None, None, 0.6),
    "rough": ("models/pioneer_whole_body_rough_foothold/model_4500.pt",
              "models/pioneer_whole_body_rough_foothold/foot_model_3505.pt", 0, 0.5),
    "stairs": ("models/pioneer_humanoid_stairs_foothold/model_599.pt",
               "models/pioneer_humanoid_stairs_foothold/foot_model_2505.pt", 1, 0.4),
}
STAIRS_USD = "assets/staircase_onshape/straight_stairs_terrain.usd"
STAIRS_SPAWN_USD = (4.163, -1.549)           # the course's start marker, in the USD
STAIRS_START = (0.0, 4.0)                    # where that marker goes in the arena; the course runs along +y from it
ROUGH_BOX = (-3.0, 3.0, -10.0, -4.0)         # x0, x1, y0, y1
STARTS = {"flat": (0.0, 0.0, math.pi / 2), "rough": (0.0, -3.3, -math.pi / 2), "stairs": (*STAIRS_START, math.pi / 2)}
PERIOD, STANCE = 1.0, 0.55                   # the walkers' gait clock
SCAN_X, SCAN_Y, RES = 33, 21, 0.05           # their 1.6 x 1.0 m height grid
COLOURS = {"flat": (0.2, 0.8, 0.3), "rough": (0.9, 0.6, 0.1), "stairs": (0.2, 0.5, 1.0), "get-up": (0.95, 0.1, 0.1)}


def stairs_mesh() -> trimesh.Trimesh:
    stage = Usd.Stage.Open(os.path.join(REPO, STAIRS_USD))
    cache = UsdGeom.XformCache()
    parts = []
    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if p.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(p)
            pts = np.array(m.GetPointsAttr().Get(), dtype=np.float64)
            X = np.array(cache.GetLocalToWorldTransform(p)).T
            pts = pts @ X[:3, :3].T + X[:3, 3]
            parts.append(trimesh.Trimesh(pts, np.array(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3), process=False))
    mesh = trimesh.util.concatenate(parts)
    mesh.apply_translation((STAIRS_START[0] - STAIRS_SPAWN_USD[0], STAIRS_START[1] - STAIRS_SPAWN_USD[1], 0.001))
    return mesh


def rough_mesh(cell: float = 0.4) -> trimesh.Trimesh:
    """a grid of blocks 1-5 cm high (the rough walker's boxes terrain, on the mild side)"""
    rng = np.random.default_rng(3)
    x0, x1, y0, y1 = ROUGH_BOX
    boxes = []
    for x in np.arange(x0, x1 - 1e-6, cell):
        for y in np.arange(y0, y1 - 1e-6, cell):
            h = float(rng.uniform(0.01, 0.05))
            b = trimesh.creation.box((cell, cell, h))
            b.apply_translation((x + cell / 2, y + cell / 2, h / 2))
            boxes.append(b)
    return trimesh.util.concatenate(boxes)


class Terrain:
    def __init__(self, device):
        self.device = device
        self.stairs, self.rough = stairs_mesh(), rough_mesh()
        both = trimesh.util.concatenate([self.stairs, self.rough])
        self.warp = convert_to_warp_mesh(both.vertices, both.faces, device)

    def spawn(self):
        material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
        for name, mesh, colour in (("Stairs", self.stairs, (0.35, 0.37, 0.42)), ("Rough", self.rough, (0.45, 0.35, 0.22))):
            create_prim_from_mesh(f"/World/{name}", mesh, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour),
                                  physics_material=material)

    def height(self, xy: torch.Tensor, top: float) -> torch.Tensor:
        """terrain height under world points (n, 2), looking down from ``top``; the ground plane (0) where nothing is hit"""
        n = len(xy)
        start = torch.cat([xy, torch.full((n, 1), top, device=self.device)], -1)
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(n, 3)
        hits = raycast_mesh(start[None], down[None].contiguous(), self.warp)[0][0]
        z = hits[:, 2]
        return torch.where(torch.isfinite(z), z, torch.zeros_like(z)).clamp(min=0.0)


class Actor(torch.nn.Module):
    """an rsl_rl actor MLP (ELU, no normaliser) straight from a checkpoint"""

    def __init__(self, path, device):
        super().__init__()
        sd = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
        idx = sorted(int(k.split(".")[1]) for k in sd if k.startswith("actor.") and k.endswith(".weight"))
        layers = []
        for i in idx:
            w = sd[f"actor.{i}.weight"]
            lin = torch.nn.Linear(w.shape[1], w.shape[0])
            lin.load_state_dict({"weight": w, "bias": sd[f"actor.{i}.bias"]})
            layers += [lin, torch.nn.ELU()]
        self.net = torch.nn.Sequential(*layers[:-1]).to(device).eval()
        self.inputs = sd[f"actor.{idx[0]}.weight"].shape[1]

    def forward(self, x):
        return self.net(x)


class Demo:
    def __init__(self):
        cfg = parse_env_cfg(TASK, device=args.device, num_envs=1, use_fabric=True)
        cfg.observations.policy.enable_corruption = False
        cfg.commands.motion.track_prob = 0.0
        cfg.episode_length_s = 1.0e9
        cfg.scene.robot = getup_cfg(delay_steps=(0, 0)).replace(prim_path="{ENV_REGEX_NS}/Robot")
        for name in list(vars(cfg.events)):          # nominal robot: no randomisation, no pushes
            if name != "motors":
                setattr(cfg.events, name, None)
        for name in list(vars(cfg.rewards)):         # nothing is learned here
            setattr(cfg.rewards, name, None)
        # the get-up policy's safety margin, nominal strength and voltage
        cfg.events.motors.params.update(strength_range=(1.0, 1.0), bus_voltage_range=(41.0, 41.0), friction=None)
        for b in range(args.balls):
            setattr(cfg.scene, f"ball_{b}", RigidObjectCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Ball_{b}",
                spawn=sim_utils.SphereCfg(
                    radius=0.22, rigid_props=sim_utils.RigidBodyPropertiesCfg(), mass_props=sim_utils.MassPropertiesCfg(mass=3.0),
                    collision_props=sim_utils.CollisionPropertiesCfg(),
                    physics_material=sim_utils.RigidBodyMaterialCfg(restitution=0.9, restitution_combine_mode="max"),
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.55))),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(14.0 + 0.6 * b, -14.0, 0.22))))
        if args.record:
            cfg.scene.cam = CameraCfg(prim_path="{ENV_REGEX_NS}/Cam", update_period=0.0, height=720, width=1280, data_types=["rgb"],
                                      spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.1, 60.0)),
                                      offset=CameraCfg.OffsetCfg(convention="world"))
        env = gym.make(TASK, cfg=cfg)
        self.u = env.unwrapped
        self.dev, self.dt = self.u.device, self.u.step_dt
        self.cmd = self.u.command_manager.get_term("motion")
        self.cmd.class_max = 2
        self.env = RslRlVecEnvWrapper(env, clip_actions=None)
        agent = GetupRecoverPPORunnerCfg()
        agent.device = self.dev
        runner = OnPolicyRunner(self.env, agent.to_dict(), log_dir=None, device=self.dev)
        runner.load(args.getup)
        self.getup = runner.get_inference_policy(device=self.dev)

        self.terrain = Terrain(self.dev)
        self.terrain.spawn()
        self.walkers = {}
        for name, (ck, fpm, rows, speed) in WALKERS.items():
            actor = Actor(os.path.join(REPO, ck), self.dev)
            foot = torch.jit.load(os.path.join(REPO, fpm), map_location=self.dev).eval() if fpm else None
            expected = 50 if foot is None else 48 + 2 + 2 * (2 + (7 + rows) * 7)
            assert actor.inputs == expected, (name, actor.inputs, expected)
            self.walkers[name] = (actor, foot, rows, speed)

        self.robot = self.u.scene["robot"]
        jn, bn = self.robot.joint_names, self.robot.body_names
        self.legs = [jn.index(j) for j in LEGS]
        self.arm = {j: jn.index(j) for j in ("l_shoulder_pitch", "r_shoulder_pitch", "l_elbow", "r_elbow")}
        # the bodies the walking model merges into its root: its base velocity is that of their common centre of mass
        self.trunk = [bn.index(b) for b in ("base", "torso", "neck_link", "head") if b in bn]
        self.trunk_mass = self.robot.data.default_mass[0, self.trunk].to(self.dev)
        self.balls = [self.u.scene[f"ball_{b}"] for b in range(args.balls)]
        self.default = self.robot.data.default_joint_pos.clone()
        self.originals = {n: (a.effort_limit.clone(), a.stall.clone(), a.velocity_limit.clone(), a.stiffness.clone(), a.damping.clone())
                          for n, a in self.robot.actuators.items()}
        self.vel_limits = self.robot.data.joint_vel_limits.clone()
        # retrieval must see the height above the local ground, not above z = 0
        self.ground = 0.0
        features = self.cmd._features
        self.cmd._features = lambda q, quat, z: features(q, quat, z - self.ground)

        self.zone_mode = "auto"
        self.walk = "flat"
        self.state = "walk"
        self.held = set()
        self.command = torch.zeros(1, 3, device=self.dev)
        self.last_walk_action = torch.zeros(1, 12, device=self.dev)
        self.walk_steps = 0
        self.stand_t, self.zone_t, self.blend = 0.0, 0.0, 1.0
        self.log = []
        self.obs = None
        self.pd = None                               # (kp, kd, peak, stall, no-load) over all joints
        self.robot._apply_actuator_model = self.drive

    # ---- modes -----------------------------------------------------------------------------------------------------
    def motors(self, walking: bool):
        """the motor limits of the policy about to drive"""
        vel = self.vel_limits.clone()
        for name, act in self.robot.actuators.items():
            effort, stall, no_load, kp, kd = self.originals[name]
            act.effort_limit[:], act.stall[:], act.velocity_limit[:] = effort, stall, no_load
            act.stiffness[:], act.damping[:] = kp, kd
            if not walking:
                continue
            if name == "waist":                      # rigid in the walking model: hold it stiffer
                act.stiffness[:], act.damping[:] = 3.0 * kp, 3.0 * kd
            if args.real_motors:
                continue
            ids = list(range(len(self.robot.joint_names)))[act.joint_indices] if isinstance(act.joint_indices, slice) \
                else act.joint_indices.tolist()
            for k, j in enumerate(ids):
                key = self.robot.joint_names[j].rsplit("_", 1)[0]
                if key in WALK_LIMITS:
                    act.effort_limit[:, k], act.stall[:, k], act.velocity_limit[:, k] = WALK_LIMITS[key][0], 1.0e9, 1.0e9
                    vel[:, j] = WALK_LIMITS[key][1]
        self.robot.write_joint_velocity_limit_to_sim(vel)
        self.pd = None                               # the groups' gains and limits changed

    def drive(self):
        """the actuator groups' work (getup.DelayedMotor at zero delay: PD under a torque-speed line) for all joints at once"""
        if self.pd is None:
            self.pd = tuple(torch.zeros_like(self.default) for _ in range(5))
            for act in self.robot.actuators.values():
                for full, part in zip(self.pd, (act.stiffness, act.damping, act.effort_limit, act.stall, act.velocity_limit)):
                    full[:, act.joint_indices] = part
        kp, kd, peak, stall, no_load = self.pd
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

    def enter_getup(self):
        self.state = "get-up"
        self.stand_t = 0.0
        self.motors(walking=False)
        ids = torch.tensor([0], device=self.dev)
        r = self.robot.data
        self.cmd.origin_xy[0] = r.root_pos_w[0, :2]
        self.cmd.odom_drift[:] = 0.0
        self.cmd._retrieve(ids, self.cmd._features(r.joint_pos[:1], r.root_quat_w[:1], r.root_pos_w[:1, 2]), fresh=True)
        self.cmd.pose_hist_pos[:] = r.root_pos_w[:1]
        self.cmd.pose_hist_quat[:] = r.root_quat_w[:1]
        self.u.action_manager.reset()
        self.u.observation_manager.reset()
        self.obs = self.observe()

    def enter_walk(self, blend_s: float = 0.5):
        self.state = "walk"
        self.motors(walking=True)
        self.last_walk_action[:] = 0.0
        self.walk_steps = 0
        self.blend = 0.0 if blend_s else 1.0
        self.from_target = self.robot.data.joint_pos_target.clone()

    def place(self, zone: str):
        x, y, yaw = STARTS[zone]
        root = torch.zeros(1, 13, device=self.dev)
        z = float(self.terrain.height(torch.tensor([[x, y]], device=self.dev), 3.0)[0])
        root[0, :3] = torch.tensor([x, y, z + 0.86], device=self.dev)
        root[0, 3], root[0, 6] = math.cos(yaw / 2), math.sin(yaw / 2)
        self.robot.write_root_state_to_sim(root)
        self.robot.write_joint_state_to_sim(self.default, torch.zeros_like(self.default))
        self.robot.reset()
        self.cmd.pose_hist_pos[:] = root[:, :3]
        self.cmd.pose_hist_quat[:] = root[:, 3:7]
        for i, ball in enumerate(self.balls):
            pose = torch.tensor([[14.0 + 0.6 * i, -14.0, 0.22, 1.0, 0.0, 0.0, 0.0]], device=self.dev)
            ball.write_root_pose_to_sim(pose)
            ball.write_root_velocity_to_sim(torch.zeros(1, 6, device=self.dev))
        self.ground = z
        self.enter_walk(blend_s=0.0)
        self.from_target = self.default.clone()

    def throw(self, speed: float = 11.0):
        rp = self.robot.data.root_pos_w[:1]
        heading = torch.rand(1, device=self.dev) * 2 * math.pi
        for i, ball in enumerate(self.balls):
            ang = heading + math.radians(40.0) * (torch.rand(1, device=self.dev) - 0.5)
            start = rp + 4.0 * torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
            start[:, 2] = rp[:, 2] + 0.55 + (0.15 * i) % 0.9
            target = rp + torch.tensor([0.0, 0.0, 0.25], device=self.dev)
            T = (target - start)[:, :2].norm(dim=-1) / speed
            v = (target - start) / T[:, None]
            v[:, 2] += 0.5 * 9.81 * T
            ball.write_root_pose_to_sim(torch.cat([start, torch.tensor([[1.0, 0, 0, 0]], device=self.dev)], -1))
            ball.write_root_velocity_to_sim(torch.cat([v, torch.zeros_like(v)], -1))

    def key(self, name: str, pressed: bool):
        if name in ("W", "A", "D", "Q", "E"):
            self.held.add(name) if pressed else self.held.discard(name)
        elif not pressed:
            return
        elif name in ("KEY_0", "KEY_1", "KEY_2", "KEY_3"):
            self.zone_mode = {"KEY_0": "auto", "KEY_1": "flat", "KEY_2": "rough", "KEY_3": "stairs"}[name]
            print(f"[demo] walking policy: {self.zone_mode}", flush=True)
        elif name in ("KEY_7", "KEY_8", "KEY_9"):
            self.place({"KEY_7": "flat", "KEY_8": "rough", "KEY_9": "stairs"}[name])
        elif name == "B":
            self.throw()
        elif name == "R":
            self.place("flat")

    # ---- observations and control ------------------------------------------------------------------------------------
    def zone(self) -> str:
        """which walking policy fits the ground around the robot"""
        p = self.robot.data.root_pos_w[0]
        x, y = float(p[0]), float(p[1])
        x0, x1, y0, y1 = ROUGH_BOX
        if x0 - 0.5 < x < x1 + 0.5 and y0 - 0.5 < y < y1 + 0.5:
            return "rough"
        if y > STAIRS_START[1] - 3.0:
            g = torch.arange(-1.0, 1.01, 0.2, device=self.dev)
            pts = torch.cartesian_prod(g, g) + p[:2]
            if float(self.terrain.height(pts, float(p[2]) + 0.6).max()) > 0.03:
                return "stairs"
        return "flat"

    def walk_command(self):
        speed = self.walkers[self.walk][3]
        vx = speed if "W" in self.held else 0.0
        vy = 0.3 * (("A" in self.held) - ("D" in self.held))
        wz = 0.8 * (("Q" in self.held) - ("E" in self.held))
        if self.walk == "stairs":
            vy = 0.0
            if wz == 0.0 and vx > 0.0:           # trained walking along the course: hold its axis (either way)
                q = self.robot.data.root_quat_w[:1]
                yaw = float(math_utils.euler_xyz_from_quat(q)[2][0])
                target = math.pi / 2 if math.sin(yaw) >= 0 else -math.pi / 2
                wz = max(-0.5, min(0.5, 0.5 * math.atan2(math.sin(target - yaw), math.cos(target - yaw))))
        goal = torch.tensor([[vx, vy, wz]], device=self.dev)
        self.command += (goal - self.command).clamp(-2.0 * self.dt, 2.0 * self.dt)

    def walk_targets(self) -> torch.Tensor:
        actor, foot, rows, _ = self.walkers[self.walk]
        r = self.robot.data
        q = r.root_quat_w[:1]
        m = self.trunk_mass[:, None]
        v_w = (r.body_com_lin_vel_w[0, self.trunk] * m).sum(0, keepdim=True) / m.sum()
        base = [math_utils.quat_apply_inverse(q, v_w), r.root_ang_vel_b[:1], r.projected_gravity_b[:1], self.command]
        pos = (r.joint_pos - self.default)[:, self.legs]
        vel = r.joint_vel[:, self.legs]
        phase = (self.walk_steps * self.dt) % PERIOD / PERIOD
        clock = torch.tensor([[math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]], device=self.dev)
        parts = base + [pos, vel, self.last_walk_action, clock]
        if foot is not None:
            with torch.inference_mode():
                feet = foot(torch.cat(base + [pos, vel], -1)).view(2, 2)       # predicted footholds, base frame
            yaw = math_utils.yaw_quat(q)
            base_z = r.root_pos_w[0, 2]
            ix = torch.arange(-3 - rows, 4, device=self.dev)
            iy = torch.arange(-3, 4, device=self.dev)
            off_x, off_y = (g.flatten() for g in torch.meshgrid(ix, iy, indexing="ij"))
            scan = []
            for i in range(2):
                ax = torch.round((feet[i, 0] + 0.8) / RES).long()
                ay = torch.round((feet[i, 1] + 0.5) / RES).long()
                gx = (ax + off_x).clamp(0, SCAN_X - 1) * RES - 0.8
                gy = (ay + off_y).clamp(0, SCAN_Y - 1) * RES - 0.5
                local = torch.stack([gx, gy, torch.zeros_like(gx)], -1)
                world = r.root_pos_w[0] + math_utils.quat_apply(yaw.expand(len(local), 4), local)
                heights = base_z - self.terrain.height(world[:, :2], float(base_z) + 0.6) - 0.5
                scan.append(torch.cat([feet[i], heights])[None])
            parts.append(torch.cat(scan, -1).clamp(-1.0, 1.0))
        with torch.inference_mode():
            action = actor(torch.cat(parts, -1)).clamp(-10.0, 10.0)
        self.last_walk_action[:] = action
        target = self.default.clone()
        target[:, self.legs] += 0.25 * action
        # arms: swung on the gait clock, elbows a little bent (arm_swing.py)
        amplitude = 0.35 * min(abs(float(self.command[0, 0])) / 0.8, 1.0)
        swing = amplitude * math.sin(2 * math.pi * (phase - STANCE / 2 + 0.25))
        target[:, self.arm["l_shoulder_pitch"]], target[:, self.arm["r_shoulder_pitch"]] = -swing, swing
        target[:, self.arm["l_elbow"]] = target[:, self.arm["r_elbow"]] = -0.3
        return target

    def step(self):
        r = self.robot.data
        p = r.root_pos_w[0]
        self.ground = float(self.terrain.height(p[None, :2], float(p[2]) + 0.1)[0])
        height, upright = float(p[2]) - self.ground, float(-r.projected_gravity_b[0, 2])
        if self.state == "walk" and (upright < 0.6 or height < 0.5):
            print(f"[demo] down (height {height:.2f} m, upright {upright:.2f}): get-up policy", flush=True)
            self.log.append(("fall", self.walk))
            self.enter_getup()
        elif self.state == "get-up":
            still = float(r.root_lin_vel_w[0].norm()) < 0.4
            self.stand_t = self.stand_t + self.dt if (height > 0.74 and upright > 0.93 and still) else 0.0
            if self.stand_t >= 1.0:
                print("[demo] standing again: back to walking", flush=True)
                self.log.append(("up", self.walk))
                self.command[:] = 0.0
                self.enter_walk()
        if self.state == "walk":
            wanted = self.zone() if self.zone_mode == "auto" else self.zone_mode
            self.zone_t = self.zone_t + self.dt if wanted != self.walk else 0.0
            if wanted != self.walk and (self.zone_t > 0.4 or self.zone_mode != "auto"):
                print(f"[demo] {self.walk} -> {wanted} policy", flush=True)
                self.walk, self.zone_t = wanted, 0.0
                self.last_walk_action[:] = 0.0
            self.walk_command()
            target = self.walk_targets()
            if self.blend < 1.0:                     # ease from the get-up pose into the walker's
                self.blend = min(1.0, self.blend + self.dt / 0.5)
                target = self.from_target + self.blend * (target - self.from_target)
            action = (target - self.default) / 0.25
            self.walk_steps += 1
        else:
            with torch.inference_mode():
                action = self.getup(self.obs)
        self.simulate(action.clone())

    @property
    def policy_name(self):
        return "get-up" if self.state == "get-up" else self.walk


# (time s, key, pressed): flat walking, a volley, rough ground, the stairs
SCRIPT = [(1.0, "W", True), (4.0, "W", False), (5.0, "B", True), (7.0, "B", True), (13.0, "W", True), (15.0, "W", False),
          (17.0, "KEY_8", True), (18.0, "W", True), (28.0, "W", False), (30.0, "KEY_9", True), (31.0, "W", True),
          (50.0, "W", False)]
SCRIPT_END = 54.0


def main():
    demo = Demo()
    with torch.inference_mode():
        demo.u.reset()
        demo.obs = demo.env.get_observations()
        demo.place("flat")
    script = list(SCRIPT) if args.autotest else []
    queue = []
    if not args.autotest:
        import carb
        import omni.appwindow

        keyboard = omni.appwindow.get_default_app_window().get_keyboard()
        events = carb.input.acquire_input_interface()

        def on_key(event, *_):
            # queued: events arrive in the middle of a simulation step
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                queue.append((event.input.name, True))
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                queue.append((event.input.name, False))
            return True

        subscription = events.subscribe_to_keyboard_events(keyboard, on_key)  # noqa: F841
        print(__doc__, flush=True)
    writer = None
    if args.record:
        import cv2
        import imageio

        writer = imageio.get_writer(args.record, fps=25, codec="libx264", quality=7)
    marker = None
    if not args.headless:
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        marker = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/policy", markers={
            k.replace("-", "_"): sim_utils.SphereCfg(radius=0.07, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=c))
            for k, c in COLOURS.items()}))                   # (USD names can't hold a hyphen)
    step, cam = 0, None
    clock, last_frame, frames, report = time.perf_counter(), 0.0, 0, (time.perf_counter(), 0)
    while app.is_running():
        t = step * demo.dt
        while script and t >= script[0][0]:
            queue.append(script.pop(0)[1:])
        if args.autotest and t >= SCRIPT_END:
            break
        with torch.inference_mode():
            while queue:
                demo.key(*queue.pop(0))
            demo.step()
        step += 1
        p = demo.robot.data.root_pos_w[0]
        cam = p.clone() if cam is None or float((p - cam).norm()) > 3.0 else cam + 0.06 * (p - cam)
        eye = cam + torch.tensor([3.0, -2.6, 1.1], device=demo.dev)
        if args.autotest and step % 50 == 0:
            print(f"[demo] t={t:5.1f}s {demo.policy_name:7s} pos ({float(p[0]):5.2f}, {float(p[1]):6.2f}) "
                  f"height {float(p[2]) - demo.ground:.2f} (base z {float(p[2]):.2f}) cmd vx {float(demo.command[0, 0]):.2f}", flush=True)
        if writer is not None and step % 2 == 0:                                     # 25 fps
            c = demo.u.scene["cam"]
            c.set_world_poses_from_view(eye[None], cam[None])
            demo.u.sim.render()
            img = c.data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy()
            cv2.putText(img, f"policy: {demo.policy_name}", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        tuple(int(255 * v) for v in COLOURS[demo.policy_name]), 3)
            writer.append_data(img)
        if not args.headless:
            now = time.perf_counter()
            clock = max(clock + demo.dt, now - 0.1)                                  # when this step is due; no catching up for ever
            # a frame at up to 30 a second, skipped while the simulation is behind (but never fewer than 10 a second)
            if (now - last_frame >= 1.0 / 30.0 and now - clock < 0.02) or now - last_frame >= 0.1:
                above = p.clone()
                above[2] += 1.0
                marker.visualize(translations=above[None], marker_indices=torch.tensor([list(COLOURS).index(demo.policy_name)]))
                demo.u.sim.set_camera_view(eye=tuple(eye.tolist()), target=tuple(cam.tolist()))
                demo.u.sim.render()
                last_frame, frames = now, frames + 1
            wait = clock - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            since = time.perf_counter() - report[0]
            if since >= 5.0:
                print(f"[demo] speed {(step - report[1]) * demo.dt / since:.2f}x real time, {frames / since:.0f} frames/s", flush=True)
                report, frames = (time.perf_counter(), step), 0
    if writer is not None:
        writer.close()
    print(f"[demo] done: events {demo.log}", flush=True)
    os._exit(0)                          # app.close() can hang for minutes holding the GPU


if __name__ == "__main__":
    main()
