"""RECAP training data: every frame of a dataset with its episode's source, Monte Carlo return and value inputs.

Episode source and outcome come from the RECAP features (recap/features.py); datasets without them read as successful
demos with no sim state.

Value inputs per frame: observation.state, progress (subtask_index), elapsed (time / limit), and privileged sim state
(every qpos + userdata) decoded from observation.sim_state. `valued`: frames with a sim state in an episode whose
outcome is known; the value trains only on these, and recap/label.py forces the rest positive.

Return (pi*0.6 eq. 5), T = time limit, C_fail = failure penalty, both in steps:

    success   G_t = -(steps left) / (T + C_fail)              in (-T / (T + C_fail), 0]
    failure   G_t = -(steps left + C_fail) / (T + C_fail)     in [-1, -C_fail / (T + C_fail)]

so every failing frame is worth less than every successful one. Default C_fail = T.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from humanoid_robot_learning.recap import features

# mjtState bits in mj_getState's order: the fields STATE_SPEC packs, in sequence.
_STATE_BITS = sorted({int(m) for m in mujoco.mjtState.__members__.values() if int(m) > 0 and int(m) & (int(m) - 1) == 0})


@dataclass
class Frames:
    """All frames of a dataset, in dataset order (arrays have one row per frame)."""

    index: np.ndarray           # global dataset index
    episode: np.ndarray
    frame: np.ndarray
    valued: np.ndarray          # bool: has a snapshot and a full return
    task_index: np.ndarray
    source: np.ndarray          # features.SOURCES
    returns: np.ndarray         # normalised Monte Carlo return, [-1, 0]
    inputs: np.ndarray          # value inputs (float32)
    episodes: object            # pandas DataFrame, one row per episode (episode_table)


class SnapshotDecoder:
    """Reads qpos and userdata out of mj_getState(STATE_SPEC) vectors of one scene."""

    def __init__(self, scene: str):
        from humanoid_mujoco_scenes import make_model

        model = make_model(scene)
        offset, self.slices = 0, {}
        for bit in _STATE_BITS:
            if int(features.STATE_SPEC) & bit:
                size = mujoco.mj_stateSize(model, mujoco.mjtState(bit))
                self.slices[bit] = slice(offset, offset + size)
                offset += size
        self.size = mujoco.mj_stateSize(model, features.STATE_SPEC)
        if offset != self.size:
            raise RuntimeError(f"state fields add up to {offset}, mj_stateSize says {self.size}")
        self.dim = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_QPOS) + model.nuserdata

    def __call__(self, states: np.ndarray) -> np.ndarray:
        """(frames, state size) snapshots -> (frames, dim) privileged features."""
        if states.shape[1] != self.size:
            raise ValueError(f"snapshots have {states.shape[1]} values, this scene {self.size}: wrong --scene")
        qpos = states[:, self.slices[int(mujoco.mjtState.mjSTATE_QPOS)]]
        userdata = states[:, self.slices[int(mujoco.mjtState.mjSTATE_USERDATA)]]
        return np.concatenate([qpos, userdata], axis=1)


def episode_table(data):
    """One row per episode, from its first frame's recap.episode: success, judged (outcome known), source, round."""
    import pandas as pd

    first = data.groupby("episode_index", sort=True).head(1)
    default = features.default_columns(1)[features.EPISODE]
    values = (np.stack(first[features.EPISODE].map(np.asarray).to_numpy()) if features.EPISODE in data
              else np.tile(default, (len(first), 1)))
    table = pd.DataFrame({"episode_index": first["episode_index"].to_numpy(), "success": values[:, 0] == 1.0,
                          "judged": values[:, 0] != features.UNKNOWN, "round": values[:, 2].astype(int),
                          "source": [features.SOURCES[int(v)] for v in values[:, 1]]})
    return table.set_index("episode_index", drop=False)


def read_dataset_frames(root: Path):
    """The dataset's frames (data/*/*.parquet), sorted by episode then frame."""
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"{root}: no data/*/*.parquet (not a LeRobot v3 dataset?)")
    frames = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return frames.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def mc_returns(num_frames: int, success: bool, max_steps: int, fail_steps: int) -> np.ndarray:
    """Normalised Monte Carlo return of every frame of one episode."""
    steps_left = np.arange(num_frames - 1, -1, -1, dtype=np.float64)
    penalty = 0 if success else fail_steps
    return np.clip(-(steps_left + penalty) / (max_steps + fail_steps), -1.0, 0.0)


def return_steps(fps: int, max_s: float, fail_s: float) -> tuple[int, int]:
    """(T, C_fail) in steps, from the time limit and failure penalty in seconds."""
    return int(round(max_s * fps)), int(round(fail_s * fps))


def _column(frames, name: str) -> np.ndarray:
    return np.stack([np.asarray(v, np.float64).reshape(-1) for v in frames[name]])


def episode_inputs(rows, decoder: SnapshotDecoder, max_s: float) -> np.ndarray | None:
    """Value inputs of one episode's dataset rows (module docstring); None without a sim state."""
    if features.STATE not in rows or not np.asarray(rows[features.EPISODE].iloc[0])[3]:
        return None
    state = _column(rows, features.STATE)
    progress = _column(rows, "subtask_index")[:, 0] if "subtask_index" in rows else np.full(len(rows), -1.0)
    time = rows["timestamp"].to_numpy(np.float64)
    return np.column_stack([_column(rows, "observation.state"), progress, time / max_s, decoder(state)]).astype(np.float32)


def load_frames(root: str | Path, scene: str, fps: int, max_s: float, fail_s: float) -> Frames:
    """Every frame of the dataset at `root` with its return and value inputs (`max_s`, `fail_s` in seconds)."""
    root = Path(root)
    data = read_dataset_frames(root)
    episodes = episode_table(data)
    decoder, (max_steps, fail_steps) = SnapshotDecoder(scene), return_steps(fps, max_s, fail_s)
    width = np.asarray(data["observation.state"].iloc[0]).size + 2 + decoder.dim   # arm, progress, elapsed, privileged
    inputs, returns, sources, valued = [], [], [], []
    for episode, rows in data.groupby("episode_index", sort=True):
        row = episodes.loc[episode]
        x = episode_inputs(rows, decoder, max_s)
        inputs.append(x if x is not None else np.zeros((len(rows), width), np.float32))
        valued.append(np.full(len(rows), x is not None and bool(row["judged"])))
        returns.append(mc_returns(len(rows), bool(row["success"]), max_steps, fail_steps))
        sources.append(np.full(len(rows), row["source"], dtype=object))
    return Frames(index=data["index"].to_numpy(), episode=data["episode_index"].to_numpy(),
                  frame=data["frame_index"].to_numpy(), valued=np.concatenate(valued),
                  task_index=data["task_index"].to_numpy(), source=np.concatenate(sources),
                  returns=np.concatenate(returns), inputs=np.concatenate(inputs), episodes=episodes)


def stall_start(rows, stall_s: float) -> float | None:
    """For one episode's frames: the time `stall_s` after a failed rollout's last task-step progress; None for any
    other episode (successes, demos, corrections)."""
    success, source = np.asarray(rows[features.EPISODE].iloc[0])[:2]
    if success != 0.0 or features.SOURCES[int(source)] != "rollout":
        return None
    times = rows["timestamp"].to_numpy()
    progress = (np.array([np.asarray(v).ravel()[0] for v in rows["subtask_index"]]) if "subtask_index" in rows
                else np.zeros(len(rows)))
    rises = np.flatnonzero(np.diff(progress) > 0)
    return float(times[rises[-1] + 1 if len(rises) else 0] + stall_s)


def stalled_mask(root: str | Path, stall_s: float) -> np.ndarray:
    """Per frame, in read_dataset_frames (= load_frames) order: a failed rollout's frame `stall_s` or more past its
    last progress."""
    data = read_dataset_frames(Path(root))
    start = {e: stall_start(rows, stall_s) for e, rows in data.groupby("episode_index", sort=True)}
    onset = data["episode_index"].map(lambda e: np.inf if start[e] is None else start[e]).to_numpy(np.float64)
    return data["timestamp"].to_numpy() >= onset


def stalled_frames(root: str | Path, stall_s: float, every_s: float) -> list[tuple[int, float, np.ndarray]]:
    """(episode, time, state) every `every_s` from `stall_s` after a failed rollout's last progress to its end:
    where corrections start."""
    out = []
    for episode, rows in read_dataset_frames(Path(root)).groupby("episode_index", sort=True):
        t = stall_start(rows, stall_s)
        if t is None:
            continue
        times = rows["timestamp"].to_numpy()
        while t <= times[-1]:
            i = int(max(0, np.searchsorted(times, t, side="right") - 1))
            out.append((int(episode), float(times[i]), np.asarray(rows[features.STATE].iloc[i], np.float64)))
            t += every_s
    return out
