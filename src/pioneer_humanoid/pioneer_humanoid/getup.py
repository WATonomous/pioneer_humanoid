"""Isaac Lab config of the fall-recovery humanoid (the URDF itself: getup_urdf.py, shared with the GMR retargeting).

Every joint actuated but the fingers (a fixed fist), torque limits and PD gains per motor group (getup_urdf.SIM_MOTOR_GROUPS),
joint speeds unlimited, a standing default pose.
Import only after Isaac Sim's AppLauncher has started (it pulls in isaaclab / pxr).
"""
from __future__ import annotations

import os

from isaaclab.actuators import DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

from .getup_urdf import OUT, SIM_MOTOR_GROUPS, VELOCITY_LIMIT, getup_urdf
from .leg_only import LEG_ONLY_HUMANOID_CFG


# the standing default pose (the walking tasks' crouch): the action offset
STAND_POSE = {k: v for k, v in LEG_ONLY_HUMANOID_CFG.init_state.joint_pos.items() if v}


def getup_cfg(delay_steps: tuple[int, int] | None = None, soft_limit_factor: float = 0.9) -> ArticulationCfg:
    """``delay_steps``: (min, max) physics steps of actuation delay, per env (explicit PD, DelayedPDActuatorCfg; the
    paper's 0-20 ms is (0, 4) at 200 Hz); None: implicit PD, no delay (cheaper: viewers, fall-pool generation)."""
    path = getup_urdf()
    actuators = {}
    for group, (exprs, effort, kp, kd) in SIM_MOTOR_GROUPS.items():
        if delay_steps is None:
            actuators[group] = ImplicitActuatorCfg(joint_names_expr=exprs, effort_limit_sim=effort,
                                                   velocity_limit_sim=VELOCITY_LIMIT, stiffness=kp, damping=kd, armature=0.01)
        else:
            actuators[group] = DelayedPDActuatorCfg(joint_names_expr=exprs, effort_limit=effort, effort_limit_sim=effort,
                                                    velocity_limit=VELOCITY_LIMIT, velocity_limit_sim=VELOCITY_LIMIT,
                                                    stiffness=kp, damping=kd, armature=0.01,
                                                    min_delay=delay_steps[0], max_delay=delay_steps[1])
    spawn = LEG_ONLY_HUMANOID_CFG.spawn.replace(asset_path=path, usd_dir=os.path.join(OUT, "usd", "pioneer_getup"))
    # patterns may not overlap: zero for every joint the standing pose doesn't set
    zero = {"Hip_A_.*": 0.0, "Hip_R_.*": 0.0, "Ankle_R_.*": 0.0, "waist_yaw": 0.0, "neck_.*": 0.0, ".*_shoulder_.*": 0.0,
            ".*_upper_arm_yaw": 0.0, ".*_elbow": 0.0, ".*_forearm_roll": 0.0, ".*_wrist_.*": 0.0}
    return ArticulationCfg(
        spawn=spawn,
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.2), joint_pos={**zero, **STAND_POSE}, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=soft_limit_factor,
        actuators=actuators,
    )
