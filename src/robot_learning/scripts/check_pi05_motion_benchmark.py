"""Check paired π0.5 results against every scored MuJoCo manipulation scene."""

import argparse
import json
from pathlib import Path

from humanoid_mujoco_scenes import list_scenes, scene_success
from humanoid_robot_learning.sim.residual_selection import (
    BENCHMARK_DEVELOPMENT_TRIALS, BENCHMARK_EVALUATION_TRIALS, benchmark_result,
)


def check_suite(normal, reduced, count):
    result = benchmark_result(normal, reduced)
    seeds = {row["seed"] for row in normal["trials"]}
    if len(seeds) != count or len(normal["trials"]) != count or any(not 0 <= seed < 100_000 for seed in seeds):
        raise ValueError(f"Expected {count} distinct benchmark layouts below seed 100000")
    return result, seeds


def check_scene(report):
    if report["policy_type"] != "pi05":
        raise ValueError("Expected a π0.5 checkpoint")
    selected = report["selected_reduced"]
    candidate = f"{Path(selected['checkpoint']).stem}/gain-{selected['gain']:g}"
    development, used = check_suite(
        report["normal_development"][report["normal_checkpoint"]],
        report["reduced_development"][candidate]["result"],
        BENCHMARK_DEVELOPMENT_TRIALS,
    )
    comparisons = {"development": development}
    used.update(report.get("normal_selection_seeds", ()))
    used.update(report.get("previous_evaluation_seeds", ()))
    for name in ("matched", "fresh"):
        suite = report["evaluation"][name]
        comparisons[name], seeds = check_suite(suite["normal"], suite["reduced"], BENCHMARK_EVALUATION_TRIALS)
        if used & seeds:
            raise ValueError("Held-out layouts must be disjoint from development and previous evaluations")
        used.update(seeds)
    return {"passed": all(result["passed"] for result in comparisons.values()), "suites": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="benchmark.json files, one per scored scene")
    args = parser.parse_args()
    expected = {name for name in list_scenes() if scene_success(name) is not None}
    results = {}
    for path in args.reports:
        try:
            report = json.loads(path.read_text())
            scene = report["scene"]
            if scene not in expected or scene in results:
                raise ValueError(f"Unexpected or repeated scene {scene}")
            results[scene] = check_scene(report)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"{path}: {exc}")
    missing = sorted(expected - results.keys())
    passed = not missing and all(result["passed"] for result in results.values())
    print(json.dumps({"passed": passed, "missing_scenes": missing, "scenes": results}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
