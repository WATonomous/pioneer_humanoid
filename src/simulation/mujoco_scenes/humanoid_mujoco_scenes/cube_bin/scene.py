"""Cube into bin: pick up a cube and drop it in an open bin, in front of the LEFT arm.

A 4 cm cube and a bin (four walls, no lid, the table is its floor) sit on the table. Every reset moves
both to random spots (the cube in CUBE_AREA, turned a little; the bin in BIN_AREA), never overlapping,
so the policy sees a new layout each episode. ``in_bin``: the cube rests inside the walls, let go.
"""
from __future__ import annotations

import mujoco
import numpy as np

from humanoid_mujoco_scenes import TABLE_TOP_Z, add_workcell, scene
from pioneer_humanoid.mujoco_bimanual_arm_8dof import ARM_CONTYPE

T = TABLE_TOP_Z

CUBE = 0.04                     # edge (m)
CUBE_MASS = 0.05                # kg
CUBE_AREA = ((0.26, 0.36), (0.18, 0.28))   # x, y range of the cube's centre (10 x 10 cm)
CUBE_YAW = 0.4                  # rad, random turn either way

BIN_INNER = 0.10                # inside width (m), square
BIN_WALL = 0.006                # wall thickness
BIN_HEIGHT = 0.05               # wall height
BIN_AREA = ((0.38, 0.44), (0.28, 0.37))    # x, y range of the bin's centre
MIN_GAP = 0.04                  # cube edge to bin wall, at least (room for the open jaws)

STILL_SPEED = 0.05              # m/s: slower than this counts as resting


def reset(model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> None:
    """New episode: random cube and bin spots, far enough apart. Call after mj_resetData."""
    (cx0, cx1), (cy0, cy1) = CUBE_AREA
    (bx0, bx1), (by0, by1) = BIN_AREA
    reach = BIN_INNER / 2 + BIN_WALL + CUBE * 0.71 + MIN_GAP   # bin half-width + cube half-diagonal + gap
    while True:
        cube = rng.uniform((cx0, cy0), (cx1, cy1))
        bin_ = rng.uniform((bx0, by0), (bx1, by1))
        if np.max(np.abs(cube - bin_)) >= reach:
            break
    yaw = rng.uniform(-CUBE_YAW, CUBE_YAW)
    adr = model.joint("cube").qposadr[0]
    data.qpos[adr:adr + 7] = [cube[0], cube[1], T + CUBE / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    model.body_pos[model.body("bin").id, :2] = bin_


def in_bin(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """The cube is inside the bin's walls, resting low and still, and the gripper has let go."""
    cube = model.body("cube").id
    x, y, z = data.xpos[cube]
    bx, by = model.body_pos[model.body("bin").id, :2]
    inside = abs(x - bx) < BIN_INNER / 2 and abs(y - by) < BIN_INNER / 2
    low = z < T + BIN_HEIGHT
    v = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, cube, v, 0)
    geom = model.geom("cube").id
    held = any(
        geom in (c.geom1, c.geom2) and model.geom_contype[c.geom2 if c.geom1 == geom else c.geom1] & ARM_CONTYPE
        for c in data.contact[:data.ncon]
    )
    return bool(inside and low and np.linalg.norm(v) < STILL_SPEED and not held)


@scene("cube_bin", camera=dict(lookat=[0.36, 0.28, T + 0.03], distance=0.55, azimuth=200, elevation=-40),
       reset=reset, success=in_bin)
def build(spec: mujoco.MjSpec) -> None:
    add_workcell(spec)
    world = spec.worldbody
    box = mujoco.mjtGeom.mjGEOM_BOX

    # Bin: four walls around an open square; the table top is its floor. Moved by reset (body_pos).
    bin_body = world.add_body(name="bin", pos=[0.40, 0.32, T + BIN_HEIGHT / 2])
    a = BIN_INNER / 2 + BIN_WALL / 2           # wall centre, from the bin centre
    long_, short = BIN_INNER / 2 + BIN_WALL, BIN_WALL / 2
    for name, pos, size in (
        ("bin_px", [a, 0, 0], [short, long_, BIN_HEIGHT / 2]),
        ("bin_nx", [-a, 0, 0], [short, long_, BIN_HEIGHT / 2]),
        ("bin_py", [0, a, 0], [BIN_INNER / 2, short, BIN_HEIGHT / 2]),
        ("bin_ny", [0, -a, 0], [BIN_INNER / 2, short, BIN_HEIGHT / 2]),
    ):
        bin_body.add_geom(name=name, type=box, pos=pos, size=size, rgba=[0.25, 0.5, 0.8, 1])

    # Cube: a free body (it can fall, slide, be carried). Placed by reset.
    cube = world.add_body(name="cube", pos=[0.31, 0.24, T + CUBE / 2])
    cube.add_freejoint(name="cube")
    cube.add_geom(name="cube", type=box, size=[CUBE / 2] * 3, mass=CUBE_MASS,
                  friction=[1.0, 0.02, 0.001], condim=4, rgba=[0.85, 0.25, 0.2, 1])
