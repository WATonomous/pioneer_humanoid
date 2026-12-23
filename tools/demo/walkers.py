"""The demo's walking side: the terrain, and the flat / rough / stairs walking policies with their observations, rebuilt
for the get-up task's 29-joint robot. They drive its 12 leg joints, the arms swing on their gait clock, the rest is held.
Import after Isaac Sim's AppLauncher has started.
"""
import math
import os

import numpy as np
import torch
import trimesh
from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.terrains.utils import create_prim_from_mesh
from isaaclab.utils.warp import convert_to_warp_mesh, raycast_mesh

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LEGS = ["Hip_F_L", "Hip_F_R", "Hip_A_L", "Hip_A_R", "Hip_R_L", "Hip_R_R", "Knee_L", "Knee_R", "Ankle_P_L", "Ankle_P_R",
        "Ankle_R_L", "Ankle_R_R"]
# the walking tasks' (effort Nm, speed rad/s) per leg joint (pioneer_humanoid.leg_only on the branch they were trained on)
LEG_LIMITS = {"Hip_F": (222.0, 3.6652), "Hip_A": (120.0, 20.944), "Hip_R": (60.0, 20.42), "Knee": (222.0, 3.6652),
              "Ankle_P": (60.0, 20.42), "Ankle_R": (60.0, 20.42)}
# checkpoint, foot predictor (None: blind), height patch rows behind the heel, forward speed
POLICIES = {
    "flat": ("models/pioneer_whole_body_flat/model_2299.pt", None, 0, 0.6),
    "rough": ("models/pioneer_whole_body_rough_foothold/model_4500.pt",
              "models/pioneer_whole_body_rough_foothold/foot_model_3505.pt", 0, 0.5),
    "stairs": ("models/pioneer_humanoid_stairs_foothold/model_599.pt",
               "models/pioneer_humanoid_stairs_foothold/foot_model_2505.pt", 1, 0.4),
}
PERIOD, STANCE = 1.0, 0.55                   # their gait clock
SCAN_X, SCAN_Y, RES = 33, 21, 0.05           # their 1.6 x 1.0 m height grid

STAIRS_USD = "assets/staircase_onshape/straight_stairs_terrain.usd"
STAIRS_SPAWN_USD = (4.163, -1.549)           # the course's start marker, in the USD
STAIRS_START = (0.0, 4.0)                    # where that marker goes in the arena; the course runs along +y from it
ROUGH_BOX = (-3.0, 3.0, -10.0, -4.0)         # x0, x1, y0, y1


def stairs_mesh() -> trimesh.Trimesh:
    stage = Usd.Stage.Open(os.path.join(REPO, STAIRS_USD))
    cache = UsdGeom.XformCache()
    parts = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            to_world = np.array(cache.GetLocalToWorldTransform(prim)).T
            points = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64) @ to_world[:3, :3].T + to_world[:3, 3]
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            parts.append(trimesh.Trimesh(points, faces, process=False))
    course = trimesh.util.concatenate(parts)
    course.apply_translation((STAIRS_START[0] - STAIRS_SPAWN_USD[0], STAIRS_START[1] - STAIRS_SPAWN_USD[1], 0.001))
    return course


def rough_mesh(cell: float = 0.4) -> trimesh.Trimesh:
    """a grid of blocks 1-5 cm high (the rough walker's boxes terrain, on the mild side)"""
    rng = np.random.default_rng(3)
    x0, x1, y0, y1 = ROUGH_BOX
    boxes = []
    for x in np.arange(x0, x1 - 1e-6, cell):
        for y in np.arange(y0, y1 - 1e-6, cell):
            h = float(rng.uniform(0.01, 0.05))
            box = trimesh.creation.box((cell, cell, h))
            box.apply_translation((x + cell / 2, y + cell / 2, h / 2))
            boxes.append(box)
    return trimesh.util.concatenate(boxes)


class Terrain:
    """the stairs and the rough blocks, on the task's flat ground"""

    def __init__(self, device):
        self.device = device
        stairs, rough = stairs_mesh(), rough_mesh()
        material = sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0)
        for name, mesh, colour in (("Stairs", stairs, (0.35, 0.37, 0.42)), ("Rough", rough, (0.45, 0.35, 0.22))):
            create_prim_from_mesh(f"/World/{name}", mesh, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour),
                                  physics_material=material)
        both = trimesh.util.concatenate([stairs, rough])
        self.warp = convert_to_warp_mesh(both.vertices, both.faces, device)

    def height(self, xy: torch.Tensor, top: float) -> torch.Tensor:
        """terrain height under world points (n, 2), looking down from ``top``; the ground plane (0) where nothing is hit"""
        start = torch.cat([xy, torch.full((len(xy), 1), top, device=self.device)], -1)
        down = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(len(xy), 3)
        z = raycast_mesh(start[None], down[None].contiguous(), self.warp)[0][0][:, 2]
        return torch.where(torch.isfinite(z), z, torch.zeros_like(z)).clamp(min=0.0)


def load_actor(path: str, device) -> torch.nn.Sequential:
    """an rsl_rl actor MLP (ELU, no observation normaliser) straight from a checkpoint"""
    state = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
    state = {k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")}
    layers = []
    for i in sorted(int(k.split(".")[0]) for k in state if k.endswith(".weight")):
        outputs, inputs = state[f"{i}.weight"].shape
        layers += [torch.nn.Linear(inputs, outputs), torch.nn.ELU()]
    actor = torch.nn.Sequential(*layers[:-1])
    actor.load_state_dict(state)
    return actor.to(device).eval()


class Walkers:
    """the walking policies on one robot; they share the gait clock and the last action"""

    def __init__(self, robot, terrain: Terrain):
        self.robot, self.terrain = robot, terrain
        device = robot.device
        self.actors, self.predictors = {}, {}
        for name, (checkpoint, predictor, *_) in POLICIES.items():
            self.actors[name] = load_actor(os.path.join(REPO, checkpoint), device)
            if predictor:
                self.predictors[name] = torch.jit.load(os.path.join(REPO, predictor), map_location=device).eval()
        joints, bodies = robot.joint_names, robot.body_names
        self.legs = [joints.index(j) for j in LEGS]
        self.shoulders = [joints.index(f"{s}_shoulder_pitch") for s in "lr"]
        self.elbows = [joints.index(f"{s}_elbow") for s in "lr"]
        # the bodies the walking model merges into its root: its base velocity is that of their common centre of mass
        self.trunk = [bodies.index(b) for b in ("base", "torso", "neck_link", "head")]
        self.trunk_mass = robot.data.default_mass[0, self.trunk].to(device)[:, None]
        self.default = robot.data.default_joint_pos.clone()
        self.last_action = torch.zeros(1, len(LEGS), device=device)
        self.steps = 0

    def reset(self):
        self.last_action[:] = 0.0
        self.steps = 0

    def foot_scan(self, feet: torch.Tensor, rows: int) -> torch.Tensor:
        """per predicted foothold (2, 2; base frame): the foothold and the terrain heights in a patch around it"""
        r = self.robot.data
        yaw = math_utils.yaw_quat(r.root_quat_w[:1])
        base_z = r.root_pos_w[0, 2]
        ix = torch.arange(-3 - rows, 4, device=feet.device)
        iy = torch.arange(-3, 4, device=feet.device)
        off_x, off_y = (g.flatten() for g in torch.meshgrid(ix, iy, indexing="ij"))
        scan = []
        for foot in feet:
            gx = (torch.round((foot[0] + 0.8) / RES).long() + off_x).clamp(0, SCAN_X - 1) * RES - 0.8
            gy = (torch.round((foot[1] + 0.5) / RES).long() + off_y).clamp(0, SCAN_Y - 1) * RES - 0.5
            local = torch.stack([gx, gy, torch.zeros_like(gx)], -1)
            world = r.root_pos_w[0] + math_utils.quat_apply(yaw.expand(len(local), 4), local)
            heights = base_z - self.terrain.height(world[:, :2], float(base_z) + 0.6) - 0.5
            scan.append(torch.cat([foot, heights]))
        return torch.cat(scan)[None].clamp(-1.0, 1.0)

    def targets(self, name: str, command: torch.Tensor, dt: float) -> torch.Tensor:
        """one policy step of walker ``name``: joint position targets for the whole robot"""
        r = self.robot.data
        velocity = (r.body_com_lin_vel_w[0, self.trunk] * self.trunk_mass).sum(0, keepdim=True) / self.trunk_mass.sum()
        base = [math_utils.quat_apply_inverse(r.root_quat_w[:1], velocity), r.root_ang_vel_b[:1], r.projected_gravity_b[:1],
                command]
        pos = (r.joint_pos - self.default)[:, self.legs]
        vel = r.joint_vel[:, self.legs]
        phase = (self.steps * dt) % PERIOD / PERIOD
        clock = torch.tensor([[math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]], device=pos.device)
        obs = base + [pos, vel, self.last_action, clock]
        if name in self.predictors:
            feet = self.predictors[name](torch.cat(base + [pos, vel], -1)).view(2, 2)
            obs.append(self.foot_scan(feet, rows=POLICIES[name][2]))
        action = self.actors[name](torch.cat(obs, -1)).clamp(-10.0, 10.0)
        self.last_action[:] = action
        self.steps += 1
        target = self.default.clone()
        target[:, self.legs] += 0.25 * action
        # arms: swung on the gait clock, elbows a little bent (the walking tasks' arm_swing.py)
        amplitude = 0.35 * min(abs(float(command[0, 0])) / 0.8, 1.0)
        swing = amplitude * math.sin(2 * math.pi * (phase - STANCE / 2 + 0.25))
        target[:, self.shoulders] = torch.tensor([-swing, swing], device=pos.device)
        target[:, self.elbows] = -0.3
        return target
