"""Scene registry: ``@scene``-decorated builders, auto-discovered from
``humanoid_mujoco_scenes/<name>/scene.py``.

A scene is one function that adds world geometry to an ``mujoco.MjSpec``; ``make_model``
builds it into the robot's spec (pioneer_humanoid.mujoco_pioneer_v2, or the old rig's mujoco_bimanual_arm_8dof) and compiles.
CPU only: no Isaac imports anywhere in this package.
"""
from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable, Optional

import mujoco
import numpy as np

# base_link lift that puts the stand's feet on the floor (z=0); same value as Isaac's push scene.
ROBOT_STAND_LIFT_Z = 1.1997

# 1 ms: at 2 ms a carried object still shifts ~4 mm in the jaws (2 mm at 1 ms). CPU cost is ~20 ms per
# simulated second, far below the camera rendering when recording.
TIMESTEP = 0.001
# Contact time constant 4 ms (>= 2 x TIMESTEP), solimp near 1: ~0.5 mm penetration under a grasp.
CONTACT_SOLREF = [0.004, 1.0]
CONTACT_SOLIMP = [0.95, 0.99, 0.001, 0.5, 2.0]
NOSLIP_ITERATIONS = 5
_DEFAULT_SOLREF = [0.02, 1.0]
_DEFAULT_SOLIMP = [0.9, 0.95, 0.001, 0.5, 2.0]


@dataclass
class _Entry:
    build: Callable[[mujoco.MjSpec], None]
    robot_pos: tuple = (0.0, 0.0, ROBOT_STAND_LIFT_Z)
    camera: Optional[dict] = None  # mujoco free-camera fields: lookat, distance, azimuth, elevation
    step: Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]] = None
    reset: Optional[Callable] = None      # reset(model, data, rng): randomise a new episode
    progress: Optional[Callable] = None   # progress(model, data) -> (step index, n steps, instruction)
    success: Optional[Callable] = None    # success(model, data) -> bool


_REGISTRY: dict[str, _Entry] = {}
_DISCOVERED = False


def scene(name: str, *, robot_pos=(0.0, 0.0, ROBOT_STAND_LIFT_Z), camera=None, step=None, reset=None, progress=None, success=None):
    """Register ``build(spec)`` under ``name``. ``robot_pos``: arm base placement (default: on its stand).

    ``step(model, data)``: optional, called by the teleop once per control step before stepping the
    physics -- for scene mechanics a static model can't express (e.g. a one-way ratchet). It must keep
    its state in ``data`` so ``mj_resetData`` resets it.

    ``reset(model, data, rng)``: optional, called after every reset (and at startup) to randomise the
    new episode, e.g. object placement. ``progress(model, data) -> (index, total, instruction)``:
    optional, for multi-step tasks: which step the operator is on (index == total when done) and its
    instruction, shown by the teleop and recorded per frame. ``success(model, data) -> bool``: optional,
    whether the task is done (default for a multi-step task: all its steps are).
    """
    def deco(build):
        _REGISTRY[name] = _Entry(build, tuple(robot_pos), camera, step, reset, progress, success)
        return build

    return deco


def _discover() -> None:
    global _DISCOVERED
    if _DISCOVERED:
        return
    import warnings

    import humanoid_mujoco_scenes

    for m in pkgutil.iter_modules(humanoid_mujoco_scenes.__path__):
        if not m.ispkg or m.name.startswith("_"):
            continue
        try:
            importlib.import_module(f"humanoid_mujoco_scenes.{m.name}.scene")
        except Exception as e:  # noqa: BLE001 -- one broken scene must not hide the rest
            warnings.warn(f"humanoid_mujoco_scenes: skipping {m.name!r} -- {type(e).__name__}: {e}", stacklevel=2)
    _DISCOVERED = True


def list_scenes() -> list[str]:
    _discover()
    return sorted(_REGISTRY)


def scene_camera(name: str) -> Optional[dict]:
    _discover()
    return _REGISTRY[name].camera


def scene_step(name: str) -> Optional[Callable[[mujoco.MjModel, mujoco.MjData], None]]:
    _discover()
    return _REGISTRY[name].step


def scene_reset(name: str) -> Optional[Callable]:
    _discover()
    return _REGISTRY[name].reset


def scene_progress(name: str) -> Optional[Callable]:
    _discover()
    return _REGISTRY[name].progress


def scene_success(name: str) -> Optional[Callable]:
    _discover()
    entry = _REGISTRY[name]
    if entry.success is not None or entry.progress is None:
        return entry.success

    def all_steps_done(model, data) -> bool:
        index, total, _ = entry.progress(model, data)
        return index >= total
    return all_steps_done


def add_floor(spec: mujoco.MjSpec, light: bool = True) -> None:
    """Checker floor at z=0, a skybox and (``light``) an overhead light. Scenes use ``add_workcell``."""
    tex = spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=512, height=512,
    )
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.6, 0.7, 0.8], rgb2=[0.1, 0.1, 0.15], width=256, height=256,
    )
    mat = spec.add_material(name="grid", texrepeat=[8, 8], reflectance=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.05], material="grid")
    if light:
        spec.worldbody.add_light(pos=[0.5, 0, 3.0], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8], castshadow=True)


def _lower_ground(spec: mujoco.MjSpec, drop: float) -> None:
    """Floor ``drop`` lower, the table on a riser: a taller robot stands on it with its shoulders, and so every task, unmoved."""
    from .workcell import TABLE_CENTER, TABLE_HALF_Y, TABLE_X
    if spec.geom("floor") is not None:
        spec.geom("floor").pos = [0, 0, -drop]
    if spec.geom("table") is not None:
        spec.worldbody.add_geom(name="table_riser", type=mujoco.mjtGeom.mjGEOM_BOX, size=[(TABLE_X[1] - TABLE_X[0]) / 2, TABLE_HALF_Y, drop / 2],
                                pos=[*TABLE_CENTER, -drop / 2], rgba=[0.3, 0.3, 0.32, 1], contype=0, conaffinity=0, group=1)


def make_model(name: str, cameras: dict[str, tuple[int, int]] | None = None, robot: str = "v2", visuals: bool = True) -> mujoco.MjModel:
    """Compile scene ``name`` around the robot (7-DoF arms + 1-DoF grippers); joint/actuator names are
    pioneer_bimanual_arm_8dof's URDF joint names.

    ``cameras``: robot cameras to mount, {name: (height, width)} (arm_8dof_params.CAMERAS).
    ``robot``: "v2", the whole humanoid (pioneer_humanoid.mujoco_pioneer_v2), or "8dof", the old arm rig. Same joint names and arm
    angles; v2's gripper turns (rad), the old one slides (m). ``visuals=False`` leaves out v2's detailed meshes (1 GB). Its shoulders
    are 15 cm higher, so the table is raised.
    """
    if robot == "v2":
        from pioneer_humanoid import mujoco_pioneer_v2 as v2
    elif robot != "8dof":
        raise ValueError(f"robot must be 8dof or v2, not {robot!r}")
    from pioneer_humanoid.mujoco_bimanual_arm_8dof import arm_spec

    _discover()
    entry = _REGISTRY[name]
    # The robot spec is the root and the scene is built into it (MuJoCo Menagerie's scene.xml-includes-robot
    # pattern): nothing is attached, so no name prefix is needed and joint/actuator names stay the URDF's. Its
    # compiler stays in the URDF's radians: switching to MuJoCo's default degrees rescales every joint limit, and a
    # scene that sets euler/axisangle angles must give them in radians.
    if robot == "v2":
        spec = v2.arm_spec(cameras, visuals, entry.robot_pos)
    else:
        spec = arm_spec(cameras)
        spec.body("base_link").pos = list(entry.robot_pos)
    spec.modelname = name
    spec.option.timestep = TIMESTEP
    # Implicit damping keeps the stiff arm PD (kp up to 2270) stable at this step.
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    # Grasping: elliptic friction cones with impratio 10 hold a squeezed object instead of
    # letting it creep (MuJoCo's defaults, pyramidal + 1, are soft in the tangential direction).
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    entry.build(spec)
    if robot == "v2":
        # v2's jaws are parallel only when closed, so a held object is always loaded sideways, and MuJoCo's soft friction lets it creep
        # out (about 1 deg and 0.7 mm a second). The no-slip pass stops that.
        spec.option.noslip_iterations = NOSLIP_ITERATIONS
        _lower_ground(spec, v2.GROUND_BELOW_BASE - entry.robot_pos[2])
    for geom in spec.geoms:
        # Stiffer than MuJoCo's default contact (0.02 s, 0.9-0.95), which lets a 50 g peg sink mm
        # into the fingers and eats a 1 mm insertion clearance. Geoms a scene tuned are left alone.
        if np.allclose(geom.solref, _DEFAULT_SOLREF) and np.allclose(geom.solimp, _DEFAULT_SOLIMP):
            geom.solref = CONTACT_SOLREF
            geom.solimp = CONTACT_SOLIMP
    return spec.compile()
