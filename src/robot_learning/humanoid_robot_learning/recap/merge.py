"""Merge RECAP datasets (rollouts, corrections, demos) into one training set.

    python -m humanoid_robot_learning.recap.merge datasets/<demos> datasets/recap/r1_rollouts/a \\
        datasets/recap/r1_rollouts/b --output datasets/recap/r1_all

humanoid-merge-takes plus one step: inputs without the RECAP features (teleop demos, real data) are first copied to a
temporary folder with their defaults (recap/features.py: a successful demo, no sim state), since LeRobot only merges
datasets with identical features. Inputs are only read; --output must not exist yet.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", type=Path, help="datasets, session folders or take folders (as humanoid-merge-takes)")
    p.add_argument("--output", type=Path, required=True, help="merged dataset folder (must not exist)")
    return p.parse_args(argv)


def main(argv=None) -> int:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from humanoid_robot_learning.recap.features import fill_missing
    from humanoid_robot_learning.recording import merge_takes

    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"--output {args.output} already exists; pick a new folder")
    takes = merge_takes.collect_takes(args.paths)
    if not takes:
        raise SystemExit("No saved datasets found.")
    datasets = [LeRobotDataset(repo_id=f"local/{t.parent.name}_{t.name}", root=t) for t in takes]
    with tempfile.TemporaryDirectory() as work:
        filled = fill_missing(datasets, Path(work))
        return merge_takes.main([str(d.root) for d in filled] + ["--output", str(args.output)])


if __name__ == "__main__":
    sys.exit(main())
