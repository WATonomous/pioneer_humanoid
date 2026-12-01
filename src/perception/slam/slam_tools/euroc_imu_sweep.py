#!/usr/bin/env python3
"""Tune the backend's IMU settings on EuRoC by ATE, with sequences held out from the choice.

    python slam_tools/euroc_imu_sweep.py --data ~/data/euroc --runs ~/runs --out sweep.json

Needs one saved VO run per sequence (run_tum_loop.py --set zmax=8 --out RUNS/euroc8_<sequence>: keyframes.txt,
kf_vo.txt, loops.txt). Each setting is a replay of those keyframes through IncrementalBackend, with and without the IMU
and the loops, scored by ATE of the keyframe poses against EuRoC's ground truth. No VO is re-run.

What is swept: one factor k on all four of EuRoC's own IMU noise terms (imu0/sensor.yaml, Allan values: ImuNoise.scaled)
and the number of keyframes the starting gravity (and gyro bias) estimate uses.

The choice, fixed before looking at results: the setting with the lowest geometric mean, over the TUNING sequences and
over with/without loops, of ATE(with IMU) / ATE(same run without IMU). A ratio below 1 means the IMU helped. The HELD-OUT
sequences are scored with the chosen setting but never used to choose it. Default split: tune on the machine hall
(MH_01-05), hold out both Vicon rooms (V1, V2): a different room, a different flying style.
"""
import argparse
import itertools
import json
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slam_core"))
sys.path.insert(0, os.path.join(HERE, "backend"))
sys.path.insert(0, HERE)

TUNE = ["MH_01_easy", "MH_02_easy", "MH_03_medium", "MH_04_difficult", "MH_05_difficult"]
HOLD_OUT = ["V1_01_easy", "V1_02_medium", "V1_03_difficult", "V2_01_easy", "V2_02_medium", "V2_03_difficult"]
SCALES = [1, 2, 5, 10, 20, 50]
GRAVITY_KEYFRAMES = [4, 10, 20]


# ATE of one replay: (sequence, settings) -> {"ate": m, "rejected": loops the backend took out} or {"error": text}
def replay(task):
    seq_dir, run_dir, use_imu, with_loops, scale, gravity_kfs = task
    from load_vo_data import load_vo_keyframes, load_vo_loops
    from run_tum_loop import ate
    from slam_core.backend import IncrementalBackend
    from slam_core.io.euroc import load_groundtruth, load_imu, load_imu_noise, stereo_calibration
    from slam_core.loop_closure import LoopUpdate
    from slam_core.types.pose import to_tum

    try:
        imu = load_imu(seq_dir)
        kfs = load_vo_keyframes(os.path.join(run_dir, "keyframes.txt"), os.path.join(run_dir, "kf_vo.txt"))
        # keyframes.txt rounds stamps to the microsecond: keep a first keyframe a hair before the IMU inside it
        kfs = [replace(k, stamp=imu[0][0]) if 0 < imu[0][0] - k.stamp < 1e-5 else k for k in kfs]
        by_new = {}
        for L in load_vo_loops(os.path.join(run_dir, "loops.txt")):
            by_new.setdefault(L.new_id, []).append(L)
        if use_imu:
            be = IncrementalBackend(use_imu=True, T_cam_imu=stereo_calibration(seq_dir).T_cam_imu,
                                    imu_noise=load_imu_noise(seq_dir).scaled(scale), gravity_keyframes=gravity_kfs)
        else:
            be = IncrementalBackend()
        rejected = 0
        for k in kfs:
            rejected += len(be.add_keyframe(k, imu if use_imu else None))
            if with_loops and by_new.get(k.id):
                rejected += len(be.apply(LoopUpdate(added=by_new[k.id])))
        est = np.array([np.concatenate([[k.stamp], to_tum(be.pose(k.id))]) for k in kfs])
        return {"ate": ate(est, load_groundtruth(seq_dir))[0], "rejected": rejected}
    except Exception as e:      # a setting that breaks the backend counts as a failure, not a crash of the sweep
        return {"error": f"{type(e).__name__}: {e}"}


def gmean_ratio(results, seqs, scale, gkf):
    ratios = []
    for s, loops in itertools.product(seqs, (False, True)):
        with_imu, without = results.get((s, True, loops, scale, gkf), {}), results.get((s, False, loops, 0, 0), {})
        if "ate" not in with_imu or "ate" not in without:
            return float("inf")             # a failure anywhere disqualifies the setting
        ratios.append(with_imu["ate"] / without["ate"])
    return float(np.exp(np.mean(np.log(ratios))))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with one EuRoC sequence per subfolder")
    ap.add_argument("--runs", required=True, help="folder with euroc8_<sequence> VO runs")
    ap.add_argument("--out", required=True, help="JSON file for every result")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    data, runs = os.path.expanduser(args.data), os.path.expanduser(args.runs)
    seqs = [s for s in TUNE + HOLD_OUT if os.path.exists(os.path.join(runs, f"euroc8_{s}", "keyframes.txt"))]
    missing = [s for s in TUNE + HOLD_OUT if s not in seqs]
    if missing:
        print(f"no VO run for {', '.join(missing)}: left out")

    keys = [(s, False, loops, 0, 0) for s in seqs for loops in (False, True)]
    keys += [(s, True, loops, k, g) for s in seqs for loops in (False, True) for k in SCALES for g in GRAVITY_KEYFRAMES]
    tasks = [(os.path.join(data, s), os.path.join(runs, f"euroc8_{s}"), imu, loops, k, g) for s, imu, loops, k, g in keys]
    with Pool(args.workers) as pool:
        results = dict(zip(keys, pool.map(replay, tasks, chunksize=1)))

    tune = [s for s in TUNE if s in seqs]
    hold = [s for s in HOLD_OUT if s in seqs]
    table = {(k, g): gmean_ratio(results, tune, k, g) for k in SCALES for g in GRAVITY_KEYFRAMES}
    best = min(table, key=table.get)
    print("\nIMU error / no-IMU error, geometric mean over the TUNING sequences (with and without loops); < 1 = IMU helps")
    print("scale  " + "  ".join(f"grav{g:<3d}" for g in GRAVITY_KEYFRAMES))
    for k in SCALES:
        print(f"x{k:<5d}" + "  ".join(f"{table[(k, g)]:7.3f}" for g in GRAVITY_KEYFRAMES))
    print(f"\nchosen on {', '.join(tune)}: scale x{best[0]}, gravity from {best[1]} keyframes")

    print("\nper sequence, ATE (m) of keyframes:   VO | VO+IMU(chosen)   ||   VO+loops | VO+loops+IMU(chosen)")
    for s in tune + hold:
        row = []
        for loops in (False, True):
            a = results[(s, False, loops, 0, 0)]
            b = results[(s, True, loops, *best)]
            row.append(f"{a.get('ate', float('nan')):.3f} | " + (f"{b['ate']:.3f}" if "ate" in b else b["error"][:40]))
        print(f"{'tune' if s in tune else 'HELD':4s} {s:16s} {row[0]:>18s}   ||   {row[1]}")
    if hold:
        print(f"\nheld-out geometric mean ratio with the chosen setting: {gmean_ratio(results, hold, *best):.3f}"
              f"  (best possible on held-out, for reference only: "
              f"{min(gmean_ratio(results, hold, k, g) for k in SCALES for g in GRAVITY_KEYFRAMES):.3f})")

    with open(args.out, "w") as f:
        json.dump({"chosen": {"scale": best[0], "gravity_keyframes": best[1]}, "tune": tune, "held_out": hold,
                   "results": [dict(zip(["sequence", "imu", "loops", "scale", "gravity_keyframes"], key), **val)
                               for key, val in results.items()]}, f, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
