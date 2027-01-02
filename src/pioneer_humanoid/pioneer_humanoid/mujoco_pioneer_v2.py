"""The whole humanoid (assets/pioneer_v2_humanoid, grippers version) as a drop-in for the bimanual 8dof rig in MuJoCo scenes.

Same joint and actuator names, zeros and directions as mujoco_bimanual_arm_8dof (joint_command's command frame), and the robot
faces +x, so scenes, teleop and policies use it unchanged. Different: the links, their masses, and the gripper, whose two jaws
turn (0 open .. JAW_CLOSED rad) where the old fingers slide. The pelvis is fixed; the legs, waist and neck hold `stand`.

CPU only; needs ``pip install mujoco``.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .arm_8dof_params import ARM_ARMATURE, ARM_JOINT_SUFFIXES, CAMERAS, vertical_fov_deg
from .mujoco_bimanual_arm_8dof import (ARM_CONAFFINITY, ARM_CONTYPE, FINGER_CONDIM, FINGER_COUPLING_SOLREF, FINGER_FRICTION,
                                       FINGER_SOLIMP, FINGER_SOLREF)
from .pioneer_v2_arms import JAW_CLOSED, OFFSET, SIGN, humanoid_spec, joint_names

GRIPPER_CLOSED = JAW_CLOSED
HAND = {"left": "l_gripper", "right": "r_gripper"}
# The jaw on the robot's left first, as left_finger_a is.
FINGERS = {"left": ("l_jaw_b", "l_jaw_a"), "right": ("r_jaw_a", "r_jaw_b")}

# Head RealSense D455 (`ego`): ESTIMATE, not measured and not in the CAD. Middle of the visor, 4 mm in front of the glass, 1.67 m above
# the soles; m from the neck_pitch axis, x forward. Lens and 50 deg down tilt: arm_8dof_params.CAMERAS["ego"]. Replace with the real mount.
EGO_POS = (0.105, 0.0, 0.045)

# v2 faces -y with its left along +x; the scenes' robot faces +x.
_FACE_X = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
_R = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
SHOULDER_Z = 1.414115          # above v2's soles
RIG_SHOULDER = (0.02157, 0.0, 0.06048)   # the 8dof rig's shoulder axis in its base_link (x, z)
# The robot's ground below base_link. The rig's stand puts base_link 1.1997 m up, so this robot's feet are 15 cm below z = 0.
GROUND_BELOW_BASE = SHOULDER_Z - RIG_SHOULDER[2]


def _drop_visuals(spec: mujoco.MjSpec) -> None:
    """The detailed meshes: about 1 GB in memory that physics doesn't use (each link's mass is written in the .xml)."""
    for geom in [g for g in spec.geoms if not (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH]:
        spec.delete(geom)
    used = {g.meshname for g in spec.geoms}
    for mesh in [m for m in spec.meshes if m.name not in used]:
        spec.delete(mesh)


def _true_jaws(spec: mujoco.MjSpec) -> None:
    """Collide with the jaws' own meshes (MuJoCo takes their convex hulls). The asset's first jaw hulls were up
    to 11 mm off at the grip surface, and everything held turned crooked; its current ones match to about 0.1 mm."""
    for name in (f"{s}_jaw_{j}" for s in "lr" for j in "ab"):
        geoms = spec.body(name).geoms
        real = next(g for g in geoms if not (g.contype or g.conaffinity))
        hull = next(g for g in geoms if g.contype or g.conaffinity)
        hull.meshname, hull.pos, hull.quat = real.meshname, real.pos, real.quat


def _to_command_frame(spec: mujoco.MjSpec, side: str) -> None:
    for name, suffix, sign, offset in zip(joint_names(side), ARM_JOINT_SUFFIXES, SIGN, OFFSET):
        joint, act, new = spec.joint(name), spec.actuator(name), f"{side}_{suffix}"
        joint.axis = sign * np.array(joint.axis)
        joint.ref = -sign * offset                 # the command angle at v2's zero
        joint.range = sorted(sign * (np.array(joint.range) - offset))
        act.ctrlrange = joint.range
        joint.armature = ARM_ARMATURE
        joint.name = act.name = act.target = new
    a, b = spec.joint(f"{side[0]}_jaw_a"), spec.joint(f"{side[0]}_jaw_b")
    act = spec.actuator(f"{side[0]}_jaw_a")
    for eq in spec.equalities:
        if eq.name1 == b.name:
            eq.name1, eq.name2, eq.solref = f"{side}_gripper_mimic", f"{side}_gripper", FINGER_COUPLING_SOLREF
    a.name = act.name = act.target = f"{side}_gripper"
    b.name = f"{side}_gripper_mimic"


def arm_spec(cameras: dict[str, tuple[int, int]] | None = None, visuals: bool = True, base_pos=(0.0, 0.0, 0.0)) -> mujoco.MjSpec:
    """MjSpec of the humanoid, its shoulders where the 8dof rig would have them with its base_link at ``base_pos``.

    ``cameras``: {name: (height, width)} from arm_8dof_params.CAMERAS, all poses ESTIMATED. `ego` is on the head (EGO_POS); the wrist ones
    are where the old gripper has them, though v2's has its own bracket.
    ``visuals=False``: collision shapes only.
    """
    robot = humanoid_spec()
    _true_jaws(robot)
    if not visuals:
        _drop_visuals(robot)
    stand = np.array(robot.keys[0].qpos)
    compiled = robot.copy().compile()
    for side in ("left", "right"):
        _to_command_frame(robot, side)
    arms = {b.name for side in "lr" for b in robot.body(f"{side}_arm_link1").find_all("body")} | {"l_arm_link1", "r_arm_link1"}
    for body in robot.bodies:
        for geom in body.geoms:
            if not (geom.contype or geom.conaffinity):
                continue
            # The arms touch the world and the robot's own body, but not each other or themselves.
            geom.contype, geom.conaffinity = (ARM_CONTYPE, ARM_CONAFFINITY) if body.name in arms else (1, ARM_CONTYPE)
            if "jaw" in body.name:
                geom.friction, geom.solref, geom.solimp, geom.condim = FINGER_FRICTION, FINGER_SOLREF, FINGER_SOLIMP, FINGER_CONDIM
    for i in range(compiled.njnt):   # legs, waist and neck: rigid in `stand`, so they cost nothing and can't fall
        name = compiled.joint(i).name
        joint = robot.joint(name)
        if joint is None:            # renamed above: an arm's
            continue
        angle = stand[compiled.jnt_qposadr[i]]
        body = joint.parent
        quat, turned = np.zeros(4), np.zeros(4)
        mujoco.mju_axisAngle2Quat(quat, np.array(joint.axis), angle)
        mujoco.mju_mulQuat(turned, np.array(body.quat), quat)
        anchor, moved = np.array(joint.pos), np.zeros(3)
        mujoco.mju_rotVecQuat(moved, anchor, quat)
        shift = np.zeros(3)
        mujoco.mju_rotVecQuat(shift, anchor - moved, np.array(body.quat))
        body.pos, body.quat = np.array(body.pos) + shift, turned
        robot.delete(robot.actuator(name))
        robot.delete(joint)
    for key in list(robot.keys):
        robot.delete(key)
    # The viewer's surroundings: the scene brings its own.
    for thing in (*robot.textures, *robot.lights, *[g for g in robot.worldbody.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]):
        robot.delete(thing)
    for name, (height, width) in (cameras or {}).items():
        cam = CAMERAS[name]
        body, pos = ("head", EGO_POS) if name == "ego" else (HAND[name.removeprefix("wrist_")], cam.pos)
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, np.array([_FACE_X[0], 0.0, 0.0, -_FACE_X[3]]), np.array(cam.rot))
        robot.body(body).add_camera(name=name, pos=_R.T @ np.array(pos), quat=quat, fovy=vertical_fov_deg(name, height, width),
                                    resolution=[width, height])

    # Turn to +x and place: the bodies and the (fixed) pelvis's geoms that sit directly in the world.
    origin = np.array(base_pos) + [RIG_SHOULDER[0], 0.0, -GROUND_BELOW_BASE]
    for thing in (*[b for b in robot.bodies if b.parent == robot.worldbody], *robot.worldbody.geoms):
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, np.array(_FACE_X), np.array(thing.quat))
        thing.pos, thing.quat = _R @ np.array(thing.pos) + origin, quat
    return robot
