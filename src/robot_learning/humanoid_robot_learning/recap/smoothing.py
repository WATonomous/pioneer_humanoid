"""Zero-lag smoothing of the rollouts' arm commands in a RECAP training copy (label.py --smooth_rollouts).

A policy fine-tuned on its own rollouts copies their jitter: on drawer_stow, pi0.5's rollout commands carry ~10x the
scripted demos' jerk, and each RECAP round trained on them made the policy jerkier. Smoothing
the rollouts' recorded arm commands before training removes that jitter from the targets while keeping the motion.

Savitzky-Golay: each frame becomes the value at its own frame of a cubic least-squares fit to the centred window, i.e.
a fixed symmetric FIR filter. Centred, so it adds no lag (the whole episode is recorded); a cubic passes unchanged, so
reaches and turns keep their shape. 15 frames at 25 fps: -3 dB near 1.8 Hz. Only rollout episodes change; demos and
corrections are already smooth, and the gripper (an open / close switch) is left as is. Values, advantages and tags
come from the raw rollouts; only the action targets change.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from humanoid_robot_learning.recap import features

ARM_JOINTS = 7      # action = 7 arm joint targets (rad) + gripper (pioneer_8dof_dataset_schema.yaml)


def savgol(x: np.ndarray, window: int, order: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing along axis 0, zero lag: each frame becomes its centred window's least-squares
    polynomial; the first and last half windows take the end windows' polynomials (scipy's mode="interp")."""
    if window % 2 == 0 or window <= order:
        raise ValueError(f"window {window} must be odd and > the polynomial order {order}")
    x, n, half = np.asarray(x, np.float64), len(x), window // 2
    if n < window:
        return x.copy()
    t = np.arange(window) - half
    fit = np.linalg.pinv(np.vander(t, order + 1, increasing=True))     # window samples -> polynomial coefficients
    out = np.empty_like(x)
    out[half:n - half] = np.lib.stride_tricks.sliding_window_view(x, window, axis=0) @ fit[0]
    out[:half] = np.vander(t[:half], order + 1, increasing=True) @ (fit @ x[:window])
    out[n - half:] = np.vander(t[half + 1:], order + 1, increasing=True) @ (fit @ x[-window:])
    return out


def command_jerk(actions: np.ndarray) -> float:
    """Median |third difference| of the arm commands (rad / frame^3)."""
    if len(actions) <= 3:
        return 0.0
    return float(np.median(np.linalg.norm(np.diff(actions[:, :ARM_JOINTS], 3, axis=0), axis=1)))


def smooth_rollouts(root: Path, window: int) -> tuple[int, float, float]:
    """Smooth, in place, the arm commands of every rollout episode of the dataset at `root` (its data parquet files).
    Returns (episodes smoothed, median command jerk before, after)."""
    import pandas as pd

    n, before, after = 0, [], []
    for path in sorted(Path(root).glob("data/*/*.parquet")):
        data = pd.read_parquet(path)
        actions = np.stack(data["action"].to_numpy())
        for rows in data.groupby("episode_index").indices.values():
            if features.SOURCES[int(np.asarray(data[features.EPISODE].iloc[rows[0]])[1])] != "rollout":
                continue
            rows = rows[np.argsort(data["frame_index"].to_numpy()[rows])]
            raw = actions[rows].astype(np.float64)
            smooth = raw.copy()
            smooth[:, :ARM_JOINTS] = savgol(raw[:, :ARM_JOINTS], window)
            actions[rows] = smooth.astype(actions.dtype)
            n, before, after = n + 1, before + [command_jerk(raw)], after + [command_jerk(smooth)]
        data["action"] = list(actions)
        data.to_parquet(path, index=False)
    return n, float(np.median(before)) if before else 0.0, float(np.median(after)) if after else 0.0
