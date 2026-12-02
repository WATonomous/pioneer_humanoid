"""Isaac Lab config of the fall-recovery humanoid (the URDF itself: getup_urdf.py, shared with the GMR retargeting).

Every joint actuated but the fingers (a fixed fist), motor and PD gains per group (getup_urdf.SIM_MOTOR_GROUPS, MOTORS),
a standing default pose.
Import only after Isaac Sim's AppLauncher has started (it pulls in isaaclab / pxr).
"""
from __future__ import annotations

import os
from dataclasses import MISSING

import torch

from isaaclab.actuators import DelayedPDActuator, DelayedPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils import configclass

from .getup_urdf import BUS_VOLTAGE, MOTORS, OUT, SIM_MOTOR_GROUPS, VELOCITY_LIMIT, getup_urdf  # noqa: F401
from .leg_only import LEG_ONLY_HUMANOID_CFG


# the standing default pose (the walking tasks' crouch): the action offset
STAND_POSE = {k: v for k, v in LEG_ONLY_HUMANOID_CFG.init_state.joint_pos.items() if v}


class DelayedMotor(DelayedPDActuator):
    """Delayed PD with the motors' torque-speed line (as DCMotor): driving torque falls with speed, to zero at no-load speed;
    braking up to the peak. effort_limit, velocity_limit (no-load) and stall are per env and joint, for randomization."""

    cfg: DelayedMotorCfg

    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.stall = torch.full_like(self.effort_limit, cfg.saturation_effort)
        self._joint_vel = torch.zeros_like(self.effort_limit)

    def compute(self, control_action, joint_pos, joint_vel):
        self._joint_vel[:] = joint_vel
        return super().compute(control_action, joint_pos, joint_vel)

    def _clip_effort(self, effort):
        r = self._joint_vel / self.velocity_limit
        hi = torch.minimum(self.stall * (1.0 - r), self.effort_limit).clamp(min=0.0)
        lo = torch.maximum(self.stall * (-1.0 - r), -self.effort_limit).clamp(max=0.0)
        return torch.clamp(effort, lo, hi)


@configclass
class DelayedMotorCfg(DelayedPDActuatorCfg):
    class_type: type = DelayedMotor
    saturation_effort: float = MISSING


def getup_cfg(delay_steps: tuple[int, int] | None = None, soft_limit_factor: float = 0.9) -> ArticulationCfg:
    """``delay_steps``: (min, max) physics steps of actuation delay, per env, with the motors' torque-speed line
    (DelayedMotor; the paper's 0-20 ms is (0, 4) at 200 Hz). None: implicit PD capped at the peak torque, no delay, no speed
    effect: for what runs no policy (fall-pool generation, replay)."""
    path = getup_urdf()
    actuators = {}
    for group, (exprs, motor_name, kp, kd) in SIM_MOTOR_GROUPS.items():
        motor = MOTORS[motor_name]
        if delay_steps is None:
            actuators[group] = ImplicitActuatorCfg(joint_names_expr=exprs, effort_limit_sim=motor.peak,
                                                   velocity_limit_sim=VELOCITY_LIMIT, stiffness=kp, damping=kd, armature=0.01)
        else:
            actuators[group] = DelayedMotorCfg(joint_names_expr=exprs, effort_limit=motor.peak, effort_limit_sim=motor.peak,
                                               saturation_effort=motor.stall, velocity_limit=motor.no_load,
                                               velocity_limit_sim=VELOCITY_LIMIT, stiffness=kp, damping=kd, armature=0.01,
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
