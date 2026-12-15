#!/usr/bin/env python3
"""The D455 table in docs/imu_tuning.md: the old backend against the new one on the same D455 runs, scored like the
"IMU Testing" doc (start-to-end gap of the per-frame trajectory, position in m and rotation in deg).

    git worktree add /tmp/old_backend 599d649f        # the backend branch before the IMU moved into IncrementalBackend
    python slam_tools/backend/d455_compare.py --old /tmp/old_backend/src/perception/slam

Each recording's run folder (--runs, with {bag} for the bag number) holds the files of the doc's own VO run: keyframes.txt,
kf_vo.txt, frames.txt, loops.txt and imu.txt (imu_padded.txt is used instead if it exists). Both backends get exactly
these files, so a difference in the numbers comes from the backend alone. For every bag:
  VO only, loops without IMU (old backend: the doc's baseline columns);
  loops + IMU and no loops + IMU, with the old backend and with the new one (its defaults, nothing tuned on these bags).
Each case is slam_tools/backend/replay_vo_keyframes.py, then export_backend_trajectory.py to expand the keyframes to every
frame, run from that backend's own checkout. The walks start and end on the same spot, so the gap is the drift.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NEW_DEFAULT = os.path.normpath(os.path.join(HERE, "..", ".."))       # this checkout's src/perception/slam
sys.path.insert(0, os.path.join(NEW_DEFAULT, "slam_core"))
from slam_core.types.pose import from_tum, rotation_angle  # noqa: E402


# Start-to-end gap of a TUM trajectory file: (position in m, rotation in deg) between its first and last pose
def gap(path):
    poses = np.loadtxt(path, comments="#", ndmin=2)
    T0, T1 = from_tum(poses[0, -7:]), from_tum(poses[-1, -7:])
    return np.linalg.norm(T1[:3, 3] - T0[:3, 3]), np.degrees(rotation_angle(T0[:3, :3].T @ T1[:3, :3]))


# One case: replay the run's keyframes through the backend in slam_dir (with loops and/or IMU), expand to every frame,
# score the gap. Returns "0.123, 4.5" or "FAILED: <last line of the error>"
def run_case(slam_dir, run_dir, out_dir, name, loops, imu):
    kf_out, frames_out = os.path.join(out_dir, f"{name}_kf.txt"), os.path.join(out_dir, f"{name}_frames.txt")
    tools = os.path.join(slam_dir, "slam_tools", "backend")
    args = [sys.executable, os.path.join(tools, "replay_vo_keyframes.py"), os.path.join(run_dir, "keyframes.txt"),
            os.path.join(run_dir, "kf_vo.txt"), "--output", kf_out]
    if loops:
        args += ["--loops", os.path.join(run_dir, "loops.txt")]
    if imu:
        padded = os.path.join(run_dir, "imu_padded.txt")
        args += ["--imu", padded if os.path.exists(padded) else os.path.join(run_dir, "imu.txt")]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.join(slam_dir, "slam_core"), tools]))
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if result.returncode:
        return "FAILED: " + (result.stderr.strip().splitlines() or ["?"])[-1][:60]
    subprocess.run([sys.executable, os.path.join(tools, "export_backend_trajectory.py"), kf_out,
                    os.path.join(run_dir, "frames.txt"), frames_out], env=env, check=True, capture_output=True)
    position, degrees = gap(frames_out)
    return f"{position:.3f}, {degrees:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", required=True, help="src/perception/slam of a checkout of the old backend (599d649f)")
    ap.add_argument("--new", default=NEW_DEFAULT, help="src/perception/slam of the new backend (default: this checkout)")
    ap.add_argument("--runs", default="~/data/d455/d455_bag{bag}/live_trajectories/vo_run",
                    help="each recording's run folder, {bag} = bag number")
    ap.add_argument("--bags", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--out", default="~/runs/d455_compare", help="folder for the replayed trajectories")
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)

    print("start-to-end gap: position (m), rotation (deg)\n")
    print("| bag | VO only | loops, no IMU | loops + IMU: old → new | no loops + IMU: old → new |")
    print("|---|---|---|---|---|")
    for bag in args.bags:
        run_dir = os.path.expanduser(args.runs.format(bag=bag))
        cells = [run_case(args.old, run_dir, out, f"bag{bag}_old_vo", False, False),      # no loops, no IMU: VO's chain
                 run_case(args.old, run_dir, out, f"bag{bag}_old_loops", True, False)]
        for loops in (True, False):
            tag = "loops_imu" if loops else "imu"
            old = run_case(args.old, run_dir, out, f"bag{bag}_old_{tag}", loops, True)
            new = run_case(args.new, run_dir, out, f"bag{bag}_new_{tag}", loops, True)
            cells.append(f"{old} → {new}")
        print(f"| {bag} | " + " | ".join(cells) + " |", flush=True)


if __name__ == "__main__":
    main()
