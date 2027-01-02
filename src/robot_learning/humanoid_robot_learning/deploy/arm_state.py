"""The real arm as joint_command sees it: measured angles and setpoints of one arm, in the command (= URDF) frame.

Feedback and commands on the bus are in each motor's own frame; joint_config.py (the reader the CAN tools use) converts
them with the same arm_calibration.yaml joint_command loads. Joints follow the ArmPose slots, which are also the dataset
schema's order. No ROS imports: the callbacks take any object with the messages' fields.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

# joint_config is one of the CAN scripts, not a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "interfacing" / "can" / "scripts"))

from joint_config import gripper_position, load_joint_map, load_joint_safety, motor_to_cmd_deg  # noqa: E402

N_ARM = 7
GRIPPER = "gripper.open_close"
STALE_S = 0.5  # joint_command's kSeedFeedbackMaxAgeS: older feedback is a motor that stopped reporting
SETPOINT_STALE_S = 0.2  # ten of joint_command's ticks without a setpoint: it has stopped driving the joint
MIT_CONTROL, POSITION_LOOP, POSITION_VELOCITY = 0, 4, 6  # MotorCmd control types that carry a position


class ArmState:
    def __init__(self, calibration: Path, actuators: Path, side: str = "left", use_gripper: bool = True,
                 stale_s: float = STALE_S, clock: Callable[[], float] = time.monotonic) -> None:
        by_slot, gripper = {}, None
        for motor_id, info in load_joint_map(calibration, side).items():
            joint = dict(info, motor_id=motor_id)
            if info["slot"] is not None:
                by_slot[info["slot"]] = joint
            elif info["name"] == GRIPPER:
                gripper = joint
        if sorted(by_slot) != list(range(N_ARM)):
            raise SystemExit(f"{calibration}: the {side} arm needs {N_ARM} joints, found slots {sorted(by_slot)}")
        self.side = side
        self.joints = [by_slot[i] for i in range(N_ARM)]
        self.names = [j["name"] for j in self.joints]
        _, blocks = load_joint_safety(actuators, side)
        # joint_command drives only active joints; the others stay limp and are never commanded.
        self.active = np.array([bool(blocks.get(n, {}).get("active")) for n in self.names])
        self.gripper = gripper if use_gripper else None
        self.gripper_driven = bool(blocks.get(GRIPPER, {}).get("active"))  # False too when it has no block
        # A joint without limit_range is not clamped by joint_command, so it has no limits here either.
        self.lower = np.array([j["lower"] if j["limit_range"] else -np.inf for j in self.joints])
        self.upper = np.array([j["upper"] if j["limit_range"] else np.inf for j in self.joints])
        self._watched = self.joints + ([self.gripper] if self.gripper else [])
        self._by_id = {j["motor_id"]: j for j in self._watched}
        self._stale_s, self._clock = stale_s, clock
        self._lock = threading.Lock()
        self._measured: dict[int, tuple[float, float]] = {}  # motor id -> (command-frame deg, arrival time)
        self._setpoint: dict[int, tuple[float, float]] = {}

    # ---- ROS callbacks ------------------------------------------------------------------------------------

    def on_feedback(self, msg: Any) -> None:
        joint = self._by_id.get(int(msg.motor_id))
        if joint is not None and math.isfinite(msg.position):
            self._store(self._measured, joint, float(msg.position))

    def on_motor_cmd(self, msg: Any) -> None:
        """joint_command's output. MIT frames carry radians; kp = 0 is its limp / damped frame, not a setpoint."""
        joint, kind = self._by_id.get(int(msg.motor_id)), int(msg.control_type)
        if joint is None or kind not in (MIT_CONTROL, POSITION_LOOP, POSITION_VELOCITY) or (kind == MIT_CONTROL and msg.kp <= 0):
            return
        self._store(self._setpoint, joint, math.degrees(msg.position) if kind == MIT_CONTROL else float(msg.position))

    def _store(self, table: dict, joint: dict, motor_deg: float) -> None:
        with self._lock:
            table[joint["motor_id"]] = (motor_to_cmd_deg(joint, motor_deg), self._clock())

    # ---- state --------------------------------------------------------------------------------------------

    def _fresh(self, table: dict, stale_s: float) -> dict[int, float]:
        now = self._clock()
        with self._lock:
            return {motor_id: deg for motor_id, (deg, t) in table.items() if now - t < stale_s}

    def missing(self) -> list[str]:
        """Motors without fresh feedback; empty when snapshot() is complete."""
        fresh = self._fresh(self._measured, self._stale_s)
        return [f"{j['name']} (motor {j['motor_id']})" for j in self._watched if j["motor_id"] not in fresh]

    def snapshot(self) -> tuple[np.ndarray, np.ndarray] | None:
        """(observation.state, measured deg) from one read of the feedback, or None if any motor is stale.

        observation.state: (8,) float32, the schema's: seven joints in rad, then the gripper 0 open .. 1 closed
        (0 when the gripper is left out).
        """
        fresh = self._fresh(self._measured, self._stale_s)
        if any(j["motor_id"] not in fresh for j in self._watched):
            return None
        q_deg = np.array([fresh[j["motor_id"]] for j in self.joints])
        grip = gripper_position(self.gripper, fresh[self.gripper["motor_id"]]) if self.gripper else 0.0
        return np.append(np.radians(q_deg), np.clip(grip, 0.0, 1.0)).astype(np.float32), q_deg

    def setpoints(self) -> np.ndarray:
        """joint_command's present setpoint per joint (deg); NaN where it isn't driving the joint."""
        fresh = self._fresh(self._setpoint, SETPOINT_STALE_S)
        return np.array([fresh.get(j["motor_id"], np.nan) for j in self.joints])

    def undriven(self) -> list[str]:
        """Active joints, and the gripper, that joint_command isn't driving."""
        idle = [n for n, sp, a in zip(self.names, self.setpoints(), self.active) if a and not np.isfinite(sp)]
        if self.gripper and self.gripper_driven and self.gripper["motor_id"] not in self._fresh(self._setpoint, SETPOINT_STALE_S):
            idle.append(GRIPPER)
        return idle

    def config_failures(self, live: bool) -> list[str]:
        """What in the two config files rules out a run."""
        out = [f"{j['name']} (motor {j['motor_id']}) is not calibrated: run calibrate_actuators.py" for j in self._watched if not j["calibrated"]]
        if self.gripper and not self.gripper["upper"] > 0:
            out.append("the gripper has no closed limit (not calibrated): calibrate it, or pass --no-gripper")
        if live and not self.active.any():
            out.append(f"no joint of the {self.side} arm is active in arm_actuators.yaml: joint_command won't drive it")
        if live and self.gripper and not self.gripper_driven:
            out.append("joint_command doesn't drive the gripper (no active block in arm_actuators.yaml): pass --no-gripper")
        return out

    def limit_failures(self, q_deg: np.ndarray) -> list[str]:
        """Joints measured outside their limits: stale calibration, and joint_command would leave them out."""
        out = [f"{n} is at {q:+.1f} deg, outside its limits [{lo:g}, {hi:g}]: recalibrate"
               for n, q, lo, hi in zip(self.names, q_deg, self.lower, self.upper) if not lo <= q <= hi]
        g = self.gripper
        q = self._fresh(self._measured, self._stale_s).get(g["motor_id"]) if g else None
        if q is not None and g["limit_range"] and not g["lower"] <= q <= g["upper"]:
            out.append(f"the gripper is at {q:+.2f} deg, outside its limits [{g['lower']:g}, {g['upper']:g}]: "
                       "open must be a little inside them (lower_limit -2, say, not 0)")
        return out
