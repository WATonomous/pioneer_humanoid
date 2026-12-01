"""RECAP rollouts (``sim/evaluate.py --record``): a LeRobot dataset in the teleop demos' single-arm schema plus the
RECAP columns (recap/features.py), so rollouts, corrections and demos merge into one training set.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from humanoid_robot_learning.recap import features

RECORD_ARMS = ["left"]    # sim evaluation drives the left arm only
# pi*0.6's advantage tag, appended to the prompt. One source for both sides: recap/label.py writes it into the training
# copy's task text, sim/evaluate.py (--advantage) appends it at run time; they must match exactly.
ADVANTAGES = {"none": "", "positive": " Advantage: positive", "negative": " Advantage: negative"}


def advantage_prompt(task: str, advantage: str) -> str:
    """The prompt of an advantage-conditioned policy: `task` plus ADVANTAGES[advantage].
    Called by sim/evaluate.py's rollout() every control step, with --advantage."""
    return task + ADVANTAGES[advantage]


def record_schema(root: str | Path):
    """(namespace for make_sim_recorder, RecordSchema) of the default schema, left arm, writing to `root`."""
    from humanoid_robot_learning.sim.sim_teleop_record import load_record_schema

    ns = argparse.Namespace(record=True, schema=None, cameras=None, image_size=None, dataset_root=str(root),
                            num_episodes=None, task_description="policy rollout")
    return ns, load_record_schema(argparse.ArgumentParser(prog="--record"), ns, arms=RECORD_ARMS)


class RolloutRecorder:
    """Records rollouts frame by frame; finish() writes the episode."""

    def __init__(self, root: str | Path, fps: int, max_s: float, scene: str, cameras: dict[str, tuple[int, int]]):
        """`cameras`: the policy's, {name: (height, width)}; its images are recorded, so they must be the demos'."""
        from humanoid_mujoco_scenes import make_model, scene_progress
        from humanoid_robot_learning.sim.sim_teleop_record import make_sim_recorder

        ns, schema = record_schema(root)
        recorded = {name: (int(spec["height"]), int(spec["width"])) for name, spec in schema.images.items()}
        if any(cameras.get(name) != size for name, size in recorded.items()):
            raise ValueError(f"the policy's cameras {cameras} are not the recorded {recorded}: rollouts would not merge with demos")
        self.cameras = list(recorded)
        self.steps = scene_progress(scene) is not None
        extra = {**features.extra_features(make_model(scene)), **({"subtask_index": ["subtask_index"]} if self.steps else {})}
        self.recorder, every = make_sim_recorder(ns, schema, device="cpu", sim_dt=1 / fps, extra_features=extra,
                                                 buffer_capacity_s=max_s + 1)
        if every != 1:
            raise ValueError(f"--fps {fps} differs from the schema's {self.recorder.fps}: rollouts would not merge with demos")

    def add(self, env, obs: dict[str, np.ndarray], action: np.ndarray, task: str) -> None:
        """One frame: `obs` (env.observe()) and the action taken from it; `task`: the plain step instruction."""
        images = {name: obs[f"observation.images.{name}"] for name in self.cameras}
        extras = {features.STATE: features.capture(env.model, env.data), features.EPISODE: features.episode_value(None, "rollout")}
        if self.steps:
            extras["subtask_index"] = np.array([env.progress(env.model, env.data)[0]], np.float32)
        self.recorder.push_frame_to_buffer(action, obs["observation.state"], images, extras=extras, task=task)

    def finish(self, success: bool, round_: int) -> None:
        """Save the episode with its outcome."""
        self.recorder.fill_extra(features.EPISODE, features.episode_value(success, "rollout", round_))
        self.recorder.save_episode()
        self.recorder.wait_saved()

    def close(self) -> None:
        self.recorder.finalize()
