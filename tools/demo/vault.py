"""The demo's box: an adjustable box in the arena, and the policy that climbs over it (tools/box_vault/README.md), with
its observations rebuilt for one robot. Import after Isaac Sim's AppLauncher has started.
"""
import math
import os

import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as math_utils
from isaaclab.assets import RigidObjectCfg

import walkers

# the box, in the arena: it is climbed along x, from either side
CENTRE = (6.8, 0.0)
DEPTH, WIDTH = 1.25, 1.5
HEIGHTS = (0.65, 0.89, 0.45)                 # H steps through these (trained: 0.35 - 0.89 m)
BLOCK = 1.2                                  # the block's real size in z: the rest is sunk into the floor

# where a climb can start, as the robot sees it: distance to the near face, offset from the box's centre line, heading.
# Training drew these around (2.15, -0.35, 0): the robot starts a little to the right of the box's middle.
AWAY, LATERAL, HEADING = 2.15, -0.35, 0.0
AWAY_RANGE, LATERAL_RANGE, HEADING_RANGE = (-0.3, 0.4), (-0.3, 0.3), (-0.3, 0.3)

DURATION = 8.2                               # s: the climb and walking off, as long as it was trained on
HISTORY = 20                                 # policy steps of every observation


def box_cfg() -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Box",
        spawn=sim_utils.CuboidCfg(
            size=(DEPTH, WIDTH, BLOCK), collision_props=sim_utils.CollisionPropertiesCfg(),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.55, 0.2))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(*CENTRE, HEIGHTS[0] - BLOCK / 2)))


class Vault:
    def __init__(self, robot, box, checkpoint: str):
        self.robot, self.box, self.device = robot, box, robot.device
        state = torch.load(checkpoint, map_location=self.device, weights_only=False)["model_state_dict"]
        self.actor = walkers.load_actor(checkpoint, self.device)
        self.mean = state["actor_obs_normalizer._mean"]
        self.std = state["actor_obs_normalizer._std"]
        self.default = robot.data.default_joint_pos.clone()
        self.height_index = 0
        self.direction = 1.0                 # +1: climbing towards +x
        self.reset()

    @property
    def height(self) -> float:
        return HEIGHTS[self.height_index]

    def next_height(self):
        self.height_index = (self.height_index + 1) % len(HEIGHTS)
        pose = torch.tensor([[*CENTRE, self.height - BLOCK / 2, 1.0, 0.0, 0.0, 0.0]], device=self.device)
        self.box.write_root_pose_to_sim(pose)

    def under(self, xy: torch.Tensor) -> torch.Tensor:
        """the box's height at world points (n, 2); 0 beside it"""
        inside = ((xy[:, 0] - CENTRE[0]).abs() < DEPTH / 2) & ((xy[:, 1] - CENTRE[1]).abs() < WIDTH / 2)
        return inside.float() * self.height

    # ---- where the robot stands to it --------------------------------------------------------------------------------
    def relative(self):
        """(distance to the near face, offset left of the centre line, heading error, side) of the side it is facing"""
        p = self.robot.data.root_pos_w[0]
        yaw = float(math_utils.euler_xyz_from_quat(self.robot.data.root_quat_w[:1])[2][0])
        side = 1.0 if float(p[0]) < CENTRE[0] else -1.0
        away = side * (CENTRE[0] - float(p[0])) - DEPTH / 2
        lateral = side * (float(p[1]) - CENTRE[1])
        heading = yaw - (0.0 if side > 0 else math.pi)
        return away, lateral, math.atan2(math.sin(heading), math.cos(heading)), side

    def in_reach(self):
        """(whether a climb can start here, why not)"""
        away, lateral, heading, _ = self.relative()
        if not AWAY_RANGE[0] <= away - AWAY <= AWAY_RANGE[1]:
            return False, f"stand {AWAY:.1f} m from the box (now {away:.2f})"
        if not LATERAL_RANGE[0] <= lateral - LATERAL <= LATERAL_RANGE[1]:
            return False, f"move {'right' if lateral > LATERAL else 'left'} by {abs(lateral - LATERAL):.2f} m"
        if not HEADING_RANGE[0] <= heading - HEADING <= HEADING_RANGE[1]:
            return False, f"face the box (off by {math.degrees(heading):.0f} degrees)"
        return True, ""

    # ---- the policy ---------------------------------------------------------------------------------------------------
    def reset(self):
        self.history = None
        self.last_action = torch.zeros_like(self.default)
        self.time = 0.0

    def start(self):
        self.reset()
        self.direction = self.relative()[3]

    def box_observation(self) -> torch.Tensor:
        """the middle of the near and far top edges in the base yaw frame, then height, depth, width"""
        r = self.robot.data
        near = CENTRE[0] - self.direction * DEPTH / 2
        far = CENTRE[0] + self.direction * DEPTH / 2
        edges = torch.tensor([[near, CENTRE[1], self.height], [far, CENTRE[1], self.height]], device=self.device)
        yaw = math_utils.yaw_quat(r.root_quat_w[:1]).expand(2, 4)
        rel = math_utils.quat_apply_inverse(yaw, edges - r.root_pos_w[0]).flatten()
        size = torch.tensor([self.height, DEPTH, WIDTH], device=self.device)
        return torch.cat([rel, size])[None]

    def targets(self, dt: float) -> torch.Tensor:
        """one policy step: joint position targets for the whole robot"""
        r = self.robot.data
        terms = [r.root_ang_vel_b[:1], r.projected_gravity_b[:1], r.joint_pos[:1] - self.default,
                 r.joint_vel[:1] - r.default_joint_vel[:1], self.last_action, self.box_observation()]
        if self.history is None:                     # as after a reset in training: filled with the first value
            self.history = [term.repeat(HISTORY, 1) for term in terms]
        else:
            self.history = [torch.cat([past[1:], term]) for past, term in zip(self.history, terms)]
        obs = torch.cat([past.flatten() for past in self.history])[None]
        action = self.actor((obs - self.mean) / (self.std + 1.0e-2))
        self.last_action = action.clone()
        self.time += dt
        return self.default + 0.25 * action
