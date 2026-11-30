"""Evaluate saved LeRobot checkpoints on a fixed MuJoCo layout suite."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CheckpointEval:
    scene: str
    task: str | None = None
    episodes: int = 40
    seed: int = 1000
    fps: int = 25
    max_s: float = 40.0
    device: str = "cpu"

    def validate_scene(self) -> None:
        from humanoid_mujoco_scenes import scene_success

        try:
            success = scene_success(self.scene)
        except KeyError as exc:
            raise SystemExit(f"Unknown MuJoCo scene: {self.scene!r}") from exc
        if success is None:
            raise SystemExit(f"MuJoCo scene {self.scene!r} needs a success or progress callback.")

    def evaluate(self, checkpoint: Path) -> None:
        run_dir = checkpoint.parent.parent
        reports = run_dir / "sim_eval"
        reports.mkdir(exist_ok=True)
        suite_path = reports / "suite.json"
        suite = asdict(self)
        if suite_path.exists():
            if json.loads(suite_path.read_text()) != suite:
                raise ValueError(f"Use the same MuJoCo suite on resume as recorded in {suite_path}.")
        else:
            write_json(suite_path, suite)

        report_path = reports / f"{checkpoint.name}.json"
        pending_report = report_path.with_suffix(".json.tmp")
        policy_path = checkpoint / "pretrained_model"
        command = [sys.executable, "-m", "humanoid_robot_learning.sim.evaluate",
                   "--scene", self.scene, "--policy", str(policy_path), "--metrics_json", str(pending_report),
                   "--episodes", str(self.episodes), "--seed", str(self.seed), "--seed_policy", "--fps", str(self.fps),
                   "--max_s", str(self.max_s), "--device", self.device]
        if self.task is not None:
            command.extend(["--task", self.task])

        print(f"[SIM EVAL] Evaluating {policy_path}", flush=True)
        try:
            subprocess.run(command, check=True)
            pending_report.replace(report_path)
        finally:
            pending_report.unlink(missing_ok=True)

        best = None
        best_report = None
        for path in sorted(reports.glob("*.json")):
            if not path.stem.isdecimal():
                continue
            policy = checkpoint.parent / path.stem / "pretrained_model"
            if not policy.is_dir():
                continue
            result = json.loads(path.read_text())
            if best_report is None or prefer_checkpoint(result, best_report):
                best_report = result
                best = {"checkpoint": str(policy.relative_to(run_dir)), "report": str(path.relative_to(run_dir)),
                        "success_count": result["success_count"], "episode_count": result["episode_count"]}

        if best is None:
            raise RuntimeError(f"No evaluated checkpoint is available in {checkpoint.parent}.")
        write_json(reports / "best.json", best)
        print(f"[SIM EVAL] Best checkpoint is {best['checkpoint']} ({best['success_count']}/{best['episode_count']})", flush=True)


def prefer_checkpoint(candidate: dict, incumbent: dict) -> bool:
    """Prefer more successes. Break ties by motion on layouts both completed."""
    if candidate["success_count"] != incumbent["success_count"]:
        return candidate["success_count"] > incumbent["success_count"]

    candidate_trials = {row["seed"]: row for row in candidate["episodes"] if row["success"]}
    incumbent_trials = {row["seed"]: row for row in incumbent["episodes"] if row["success"]}
    paired_seeds = sorted(candidate_trials.keys() & incumbent_trials.keys())
    if not paired_seeds:
        return False

    def travel(trials):
        return tuple(math.fsum(trials[seed][metric] for seed in paired_seeds)
                     for metric in ("wrist_travel_cm", "joint_travel_rad"))

    return travel(candidate_trials) < travel(incumbent_trials)


def write_json(path: Path, payload: dict) -> None:
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n")
    pending.replace(path)


def parse_checkpoint_eval(argv: list[str]) -> tuple[CheckpointEval | None, list[str]]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument("--sim_eval_scene", dest="scene")
    parser.add_argument("--sim_eval_task", dest="task")
    parser.add_argument("--sim_eval_seed", dest="seed", type=int)
    parser.add_argument("--sim_eval_episodes", dest="episodes", type=int)
    parser.add_argument("--sim_eval_fps", dest="fps", type=int)
    parser.add_argument("--sim_eval_max_s", dest="max_s", type=float)
    parser.add_argument("--sim_eval_device", dest="device")
    args, train_args = parser.parse_known_args(argv)
    if not vars(args):
        return None, train_args
    if not getattr(args, "scene", None):
        parser.error("--sim_eval_scene is required when configuring MuJoCo checkpoint evaluation")
    suite = CheckpointEval(**vars(args))
    if suite.episodes < 1 or suite.seed < 0 or not math.isfinite(suite.max_s) or suite.max_s <= 0:
        parser.error("MuJoCo evaluation needs positive episodes and time limit, and a nonnegative layout seed")
    if suite.fps <= 0 or 100 % suite.fps:
        parser.error("--sim_eval_fps must divide 100 Hz")
    return suite, train_args
