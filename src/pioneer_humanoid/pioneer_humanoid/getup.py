"""Isaac Lab config of the fall-recovery humanoid (the URDF itself: getup_urdf.py, shared with the GMR retargeting).

Every joint actuated but the fingers (a fixed fist); effort_scale x the URDF's motor limits, wrists a fixed 15 Nm,
joint speeds unlimited.
Import only after Isaac Sim's AppLauncher has started (it pulls in isaaclab / pxr).
"""
from __future__ import annotations

import math
import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .leg_only import _spawn_coloured

from .getup_urdf import (FIXED_SCALE, GROUPS, HIP_UNLOCKED, OUT, RANGE_FIXES, VELOCITY_LIMIT, effort_cap,  # noqa: F401
                        getup_urdf)


# PD gains (stiffness, damping) per motor group for training: the walking tasks' (pioneer_humanoid.leg_only; the arms
# as the arm-swing task, 40 / 2), the rest scaled to their motors.
TRAIN_GAINS = {
    "hip_knee": (200.0, 5.0), "hip_abd": (150.0, 5.0), "hip_rot": (150.0, 5.0), "ankle": (40.0, 2.0),
    "waist": (100.0, 5.0), "neck": (10.0, 0.5), "shoulder": (40.0, 2.0), "upper_arm": (40.0, 2.0), "wrist": (10.0, 0.5),
}


# the standing default pose (a slight crouch, soles level, as the walking tasks): the action offset, and the paper's q0
STAND_POSE = {"Hip_F_.*": 0.25, "Knee_.*": -0.5, "Ankle_P_.*": -0.25}


def getup_cfg(effort_scale: float = 2.0, unlock_hip: bool = True, fix_base: bool = False,
              self_collision: bool = False, gains: str = "stiff", soft_limit_factor: float = 1.0,
              delay_steps: tuple[int, int] | None = None, stand_default: bool = False) -> ArticulationCfg:
    """``gains``: "stiff" (full torque at ~3 deg error, for the feasibility checks: sag there means a saturated motor,
    not a soft servo; fixed at 2x URDF effort at 3 deg whatever effort_scale is) or "train" (TRAIN_GAINS).
    ``delay_steps``: (min, max) physics steps of actuation delay, per env (explicit PD, DelayedPDActuatorCfg; the paper's
    0-20 ms is (0, 4) at 200 Hz); None: implicit PD, no delay. ``stand_default``: STAND_POSE as the default joint pose
    (else all zero: straight)."""
    path = getup_urdf(effort_scale, unlock_hip)
    actuators = {}
    for group, (exprs, effort) in GROUPS.items():
        e = effort_cap(group, effort_scale)
        if gains == "train":
            kp, kd = TRAIN_GAINS[group]
        else:
            kp = (e if group in FIXED_SCALE else 2.0 * effort) / math.radians(3.0)
            kd = 0.05 * kp
        if delay_steps is None:
            actuators[group] = ImplicitActuatorCfg(joint_names_expr=exprs, effort_limit_sim=e, velocity_limit_sim=VELOCITY_LIMIT,
                                                   stiffness=kp, damping=kd, armature=0.01)
        else:
            actuators[group] = DelayedPDActuatorCfg(joint_names_expr=exprs, effort_limit=e, effort_limit_sim=e,
                                                    velocity_limit=VELOCITY_LIMIT, velocity_limit_sim=VELOCITY_LIMIT,
                                                    stiffness=kp, damping=kd, armature=0.01,
                                                    min_delay=delay_steps[0], max_delay=delay_steps[1])
    return ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            func=_spawn_coloured,
            asset_path=path,
            usd_dir=os.path.join(OUT, "usd", os.path.splitext(os.path.basename(path))[0]),
            force_usd_conversion=False,
            make_instanceable=True,
            fix_base=fix_base,
            merge_fixed_joints=True,
            root_link_name="base",
            self_collision=self_collision,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=None, damping=None)),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=self_collision, solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.2),
                                                   # (patterns may not overlap: zero for every joint STAND_POSE doesn't set)
                                                   joint_pos=({"(?!Hip_F_|Knee_|Ankle_P_).*": 0.0, **STAND_POSE}
                                                              if stand_default else {".*": 0.0}),
                                                   joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=soft_limit_factor,
        actuators=actuators,
    )
