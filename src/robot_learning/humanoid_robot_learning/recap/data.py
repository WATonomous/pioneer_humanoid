"""RECAP training data: every frame of a dataset with its episode's origin, Monte Carlo return and value inputs.

Episodes come from the sidecar (recap/sidecar.py): rollouts (sim/evaluate.py), corrections (synthetic
--resume_from) and synthetic demos (synthetic_teleop) all write one. Dataset episodes without a sidecar
row were recorded before demos wrote it: source "demo", successful, round 0, and no sim snapshot.

Value inputs, per frame (task-agnostic: the scene and robot only size the snapshot):

    observation.state     the arm joints + gripper, as recorded
    progress              the scene's step index (sidecar `progress`)
    elapsed               sim time / time limit
    privileged            from the sim snapshot: every qpos (objects, drawer, arms) and userdata (latched step, the
                          drawer_stow colour order)

`valued` marks the frames the value function trains on: episodes with a snapshot that ran to the task's end. An
episode without a snapshot cannot be valued (its inputs are filled with zeros, and an "is a demo" flag would let the
value read success off it), and a truncated one has no return; recap/label.py forces both positive.

Return (pi*0.6, arXiv 2511.14759 eq. 5): reward -1 per step, 0 at a successful end, -C_fail at a failed end. With T the
time limit and C_fail the failure penalty (both in steps), returns are normalised by T + C_fail:

    success   G_t = -(steps left) / (T + C_fail)               in (-T / (T + C_fail), 0]
    failure   G_t = -(steps left + C_fail) / (T + C_fail)      in [-1, -C_fail / (T + C_fail)]

so every failing frame is worth less than every succeeding one, however slow the success (the paper's "failed episodes
have low values"), and a failing frame keeps its time to go. The default C_fail = T puts successes in (-0.5, 0]. Each step
costs 1 / (T + C_fail) in both, which is the reward recap/label.py's N-step advantage uses.

C_fail None is the earlier convention (rounds 1-4 of drawer_stow_two): normalised by T, every failing frame clipped to -1.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from humanoid_robot_learning.recap import sidecar

# mjtState bits in mj_getState's order: the fields STATE_SPEC packs, in sequence.
_STATE_BITS = sorted({int(m) for m in mujoco.mjtState.__members__.values() if int(m) > 0 and int(m) & (int(m) - 1) == 0})


@dataclass
class Frames:
    """All frames of a dataset, in dataset order (arrays have one row per frame)."""

    index: np.ndarray           # global dataset index
    episode: np.ndarray
    frame: np.ndarray
    valued: np.ndarray          # bool: the value function trains on and labels this frame (module docstring)
    task_index: np.ndarray
    source: np.ndarray          # sidecar.SOURCES
    returns: np.ndarray         # normalised Monte Carlo return, [-1, 0]
    inputs: np.ndarray          # value inputs (float32), see the module docstring
    episodes: object            # pandas DataFrame, one row per dataset episode (sidecar.EPISODE_COLUMNS)


class SnapshotDecoder:
    """Reads qpos and userdata out of mj_getState(STATE_SPEC) vectors of one scene + robot."""

    def __init__(self, scene: str, robot: str):
        from humanoid_mujoco_scenes import make_model

        model = make_model(scene, robot=robot)
        offset, self.slices = 0, {}
        for bit in _STATE_BITS:
            if int(sidecar.STATE_SPEC) & bit:
                size = mujoco.mj_stateSize(model, mujoco.mjtState(bit))
                self.slices[bit] = slice(offset, offset + size)
                offset += size
        self.size = mujoco.mj_stateSize(model, sidecar.STATE_SPEC)
        if offset != self.size:
            raise RuntimeError(f"state fields add up to {offset}, mj_stateSize says {self.size}")
        self.dim = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_QPOS) + model.nuserdata

    def __call__(self, states: np.ndarray) -> np.ndarray:
        """(frames, state size) snapshots -> (frames, dim) privileged features."""
        if states.shape[1] != self.size:
            raise ValueError(f"snapshots have {states.shape[1]} values, this scene + robot {self.size}: wrong --scene/--robot")
        qpos = states[:, self.slices[int(mujoco.mjtState.mjSTATE_QPOS)]]
        userdata = states[:, self.slices[int(mujoco.mjtState.mjSTATE_USERDATA)]]
        return np.concatenate([qpos, userdata], axis=1)


def episode_table(root: Path, lengths: dict[int, int]):
    """Sidecar rows of the dataset's episodes; episodes without one become demo rows (successful, round 0)."""
    import pandas as pd

    rows = sidecar.read_episodes(root).set_index("episode_index", drop=False)
    missing = [e for e in sorted(lengths) if e not in rows.index]
    demos = pd.DataFrame([{**sidecar.EPISODE_COLUMNS, "episode_index": e, "source": "demo", "success": True,
                           "num_frames": lengths[e]} for e in missing])
    table = pd.concat([rows, demos], ignore_index=True) if len(demos) else rows.reset_index(drop=True)
    table["truncated"] = table["truncated"].fillna(False).astype(bool) if "truncated" in table else False   # older sidecars
    return table.set_index("episode_index", drop=False).sort_index()


def read_dataset_frames(root: Path):
    """The dataset's frames (data/*/*.parquet), sorted by episode then frame."""
    import pandas as pd

    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"{root}: no data/*/*.parquet (not a LeRobot v3 dataset?)")
    frames = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return frames.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def mc_returns(num_frames: int, success: bool, max_steps: int, fail_steps: int | None) -> np.ndarray:
    """Normalised Monte Carlo return of every frame of one episode (module docstring); clipped at -1 only for an
    episode longer than the time limit, or every failing frame with fail_steps None (the clipped convention)."""
    if fail_steps is None and not success:
        return np.full(num_frames, -1.0)
    steps_left = np.arange(num_frames - 1, -1, -1, dtype=np.float64)
    penalty = 0 if success else fail_steps
    return np.clip(-(steps_left + penalty) / (max_steps + (fail_steps or 0)), -1.0, 0.0)


def return_steps(fps: int, max_s: float, fail_s: float | None) -> tuple[int, int | None]:
    """(T, C_fail) in steps: the time limit and the failure penalty (None: clipped returns), given in seconds."""
    return int(round(max_s * fps)), None if fail_s is None else int(round(fail_s * fps))


def _column(frames, name: str) -> np.ndarray:
    return np.stack([np.asarray(v, np.float64).reshape(-1) for v in frames[name]])


def episode_inputs(root: Path, episode: int, rows, decoder: SnapshotDecoder, max_s: float) -> np.ndarray | None:
    """Value inputs of one episode's dataset rows (module docstring); None without a sim snapshot."""
    snap = sidecar.frames_path(root, episode)
    if not snap.exists():
        return None
    side = sidecar.read_frames(root, episode)
    if len(side) != len(rows):
        raise ValueError(f"{root} episode {episode}: {len(rows)} dataset frames but {len(side)} sidecar frames")
    privileged = decoder(np.stack(side["state"].to_numpy()))
    progress, time = side["progress"].to_numpy(np.float64), side["time"].to_numpy(np.float64)
    return np.column_stack([_column(rows, "observation.state"), progress, time / max_s, privileged]).astype(np.float32)


def load_frames(root: str | Path, scene: str, robot: str, fps: int, max_s: float, fail_s: float | None) -> Frames:
    """Every frame of the dataset at `root` with its return and value inputs; `max_s`: the rollouts' time limit,
    `fail_s`: the failure penalty C_fail (s)."""
    root = Path(root)
    data = read_dataset_frames(root)
    lengths = data.groupby("episode_index").size().to_dict()
    episodes = episode_table(root, lengths)
    decoder, (max_steps, fail_steps) = SnapshotDecoder(scene, robot), return_steps(fps, max_s, fail_s)
    width = np.asarray(data["observation.state"].iloc[0]).size + 2 + decoder.dim   # arm, progress, elapsed, privileged
    inputs, returns, sources, valued = [], [], [], []
    for episode, rows in data.groupby("episode_index", sort=True):
        row = episodes.loc[episode]
        x = episode_inputs(root, int(episode), rows, decoder, max_s)
        inputs.append(x if x is not None else np.zeros((len(rows), width), np.float32))
        valued.append(np.full(len(rows), x is not None and not row["truncated"]))
        returns.append(mc_returns(len(rows), bool(row["success"]), max_steps, fail_steps))
        sources.append(np.full(len(rows), row["source"], dtype=object))
    return Frames(index=data["index"].to_numpy(), episode=data["episode_index"].to_numpy(),
                  frame=data["frame_index"].to_numpy(), valued=np.concatenate(valued),
                  task_index=data["task_index"].to_numpy(), source=np.concatenate(sources),
                  returns=np.concatenate(returns), inputs=np.concatenate(inputs), episodes=episodes)
