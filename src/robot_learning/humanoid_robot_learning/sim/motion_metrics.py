"""Motion measurements shared by policy evaluation and trajectory replay."""

from __future__ import annotations

import numpy as np


class MotionMetrics:
    """Accumulate travel from measured positions, starting with the reset pose."""

    def __init__(self, wrist_position: np.ndarray, joint_positions: np.ndarray):
        self._previous_wrist = wrist_position.copy()
        self._previous_joints = joint_positions.copy()
        self._wrist_travel_m = 0.0
        self._joint_travel_rad = 0.0

    def sample(self, wrist_position: np.ndarray, joint_positions: np.ndarray) -> None:
        """Record the measured wrist position in metres and arm joint positions in radians."""
        self._wrist_travel_m += float(np.linalg.norm(wrist_position - self._previous_wrist))
        self._joint_travel_rad += float(np.abs(joint_positions - self._previous_joints).sum())
        self._previous_wrist[:] = wrist_position
        self._previous_joints[:] = joint_positions

    def result(self, elapsed_s: float, success: bool) -> dict[str, float | bool | None]:
        return {
            "success": success,
            "elapsed_s": elapsed_s,
            "time_to_success_s": elapsed_s if success else None,
            "wrist_travel_cm": 100 * self._wrist_travel_m,
            "joint_travel_rad": self._joint_travel_rad,
        }
