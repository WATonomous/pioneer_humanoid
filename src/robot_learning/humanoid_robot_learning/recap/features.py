"""RECAP columns: what RECAP records beyond the teleop schema, as ordinary per-frame dataset features.

    observation.sim_state   full MuJoCo state (mj_getState, STATE_SPEC): value inputs and correction restarts
    recap.episode           [success, source, round, has_state], constant over an episode; success UNKNOWN if not judged

Datasets without them (teleop demos, real data) get default_columns() at merge (recap/merge.py): successful demo, has_state 0 (zero
state: Arrow stores NaN as null, which LeRobot's batched reads can't turn into tensors).
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

# full integration state, incl. userdata (where scenes latch their step); float32 is plenty to restart from
STATE_SPEC = mujoco.mjtState.mjSTATE_INTEGRATION
STATE = "observation.sim_state"
EPISODE = "recap.episode"
EPISODE_NAMES = ["success", "source", "round", "has_state"]
SOURCES = ("rollout", "correction", "demo")
UNKNOWN = -1.0      # success of a correction that stopped after its step: no return to learn from


def state_size(model: mujoco.MjModel) -> int:
    return mujoco.mj_stateSize(model, STATE_SPEC)


def extra_features(model: mujoco.MjModel) -> dict[str, list[str]]:
    """The two columns as SimLeRobotRecorder extra features."""
    return {STATE: [f"s{i}" for i in range(state_size(model))], EPISODE: list(EPISODE_NAMES)}


def capture(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    state = np.empty(state_size(model))
    mujoco.mj_getState(model, data, state, STATE_SPEC)
    return state.astype(np.float32)


def restore(model: mujoco.MjModel, data: mujoco.MjData, state: np.ndarray) -> None:
    """Put `data` back at a captured state; derived quantities are recomputed."""
    if len(state) != state_size(model):
        raise ValueError(f"state has {len(state)} values, this model {state_size(model)}: a different scene or robot")
    mujoco.mj_setState(model, data, np.asarray(state, np.float64), STATE_SPEC)
    mujoco.mj_forward(model, data)


def episode_value(success: bool | None, source: str, round_: int = 0, has_state: bool = True) -> np.ndarray:
    """The recap.episode value; success None = UNKNOWN."""
    return np.array([UNKNOWN if success is None else float(success), SOURCES.index(source), round_, has_state], np.float32)


def default_columns(state_dim: int) -> dict[str, np.ndarray]:
    """Per-frame values for a dataset recorded without the columns (saved demos are successes)."""
    return {STATE: np.zeros(state_dim, np.float32), EPISODE: episode_value(True, "demo", has_state=False)}


def fill_missing(datasets: list, workdir: Path) -> list:
    """`datasets` with default_columns() added to those that lack the RECAP columns (copies under `workdir`);
    unchanged when none has them."""
    spec = next((d.meta.features for d in datasets if STATE in d.meta.features), None)
    if spec is None:
        return datasets
    from lerobot.datasets.dataset_tools import add_features

    defaults, out = default_columns(spec[STATE]["shape"][0]), []
    for i, d in enumerate(datasets):
        missing = [k for k in (STATE, EPISODE) if k not in d.meta.features]
        if missing:
            # a callable: LeRobot's array path only takes 1-D values
            values = {k: (lambda row, ep, frame, v=defaults[k]: v.copy(), dict(spec[k])) for k in missing}
            d = add_features(d, values, output_dir=Path(workdir) / f"input_{i}", repo_id=f"local/recap_defaults_{i}")
        out.append(d)
    return out
