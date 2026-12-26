#!/usr/bin/env python3
"""The whole current system (Tracker + loop closure + iSAM2) on six TUM RGB-D sequences: accuracy, speed, time per stage.

    python slam_tools/benchmark_slam.py --data data --out data/bench

--data holds the unpacked sequences (rgbd_dataset_freiburg1_desk, ...), from
https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz and so on.
Runs every frame, one at a time, as a live system would: Tracker -> each new keyframe into iSAM2 and the loop detector ->
its loops into iSAM2. Same settings for every sequence. Nothing in slam_core is changed: stages are timed from outside.

What the numbers mean:
  ATE          RMSE in cm after rigid alignment (run_tum_loop.ate). Every frame counts, including lost ones, which keep
               the tracker's coasted pose, so losing frames cannot improve the number.
  ATE tracked  the same without the lost frames (what run_offline.py + evo_ape reports in docs/vo_benchmark.md)
  VO           the tracker's own poses, before loop closure and iSAM2
  SLAM         every frame placed on its keyframe's final iSAM2 pose
  fps          frames / wall time of the whole loop, image loading included, model loading and warm-up excluded
  cores        CPU time / wall time: how many CPU cores the process kept busy
Writes results.json, tables.md and each sequence's vo.txt / slam.txt to --out.
Needs torch, kornia, opencv, gtsam; XFeat is fetched with torch.hub on first use.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import contextmanager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slam_core"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import slam_core.frontend.pose_estimation as pose_estimation  # noqa: E402
import slam_core.frontend.tracker as tracker_module  # noqa: E402
from run_tum_loop import ate  # noqa: E402
from slam_core.backend.incremental import IncrementalBackend  # noqa: E402
from slam_core.frontend.features import FeatureExtractor, Features  # noqa: E402
from slam_core.io.tum import TUMDataset, load_groundtruth  # noqa: E402
from slam_core.loop_closure import BagOfWords, LoopClosureDetector, LoopParams, PnPVerifier  # noqa: E402
from slam_core.types.pose import inv_T, to_tum  # noqa: E402

SEQUENCES = {
    "fr1/desk": "rgbd_dataset_freiburg1_desk",
    "fr1/desk2": "rgbd_dataset_freiburg1_desk2",
    "fr1/room": "rgbd_dataset_freiburg1_room",
    "fr1/360": "rgbd_dataset_freiburg1_360",
    "fr2/desk": "rgbd_dataset_freiburg2_desk",
    "fr3/long_office": "rgbd_dataset_freiburg3_long_office_household",
}
VOCAB_KFS, VOCAB_WORDS = 40, 500    # train the loop vocabulary on the first keyframes, as prototype/vo.py does

# Top-level stages: they do not overlap, and what they leave of the wall time is "other"
STAGES = ["load", "xfeat", "lighterglue", "pnp", "loop search", "isam2"]
# Parts of "loop search"; what they leave of it is retrieval and the detector's own checks
LOOP_PARTS = ["loop: vocabulary", "loop: encode", "loop: lighterglue", "loop: pnp"]


# Wall and CPU seconds per stage. The GPU stages need no extra sync: extract() syncs, and match() ends in a copy to the CPU
class Timer:
    def __init__(self):
        self.wall, self.cpu, self.calls = defaultdict(float), defaultdict(float), defaultdict(int)

    @contextmanager
    def stage(self, name):
        w, c = time.perf_counter(), time.process_time()     # process_time adds up all threads
        try:
            yield
        finally:
            self.wall[name] += time.perf_counter() - w
            self.cpu[name] += time.process_time() - c
            self.calls[name] += 1

    def wrap(self, name, fn):
        def timed(*args, **kwargs):
            with self.stage(name):
                return fn(*args, **kwargs)
        return timed


# Keyframes in, loops out: bag of words -> PnP verification -> the detector's checks
class Loops:
    def __init__(self, match, frame, timer):
        self.match, self.K, self.dist, self.size, self.timer = match, frame.K, frame.dist, (frame.width, frame.height), timer
        self.encoder = BagOfWords(VOCAB_WORDS)
        self.detector = LoopClosureDetector(PnPVerifier(self._match, frame.K, self.size), LoopParams())
        self.kfs, self.backlog = {}, []

    def _match(self, old_id, new_id):
        old, new = self.kfs[old_id], self.kfs[new_id]
        a, b = (Features(k.keypoints, np.ones(len(k.keypoints), np.float32), k.descriptors) for k in (old, new))
        m = self.match(a, b, self.size)
        return old.points_3d[m.idx_a], tracker_module.undistort(new.keypoints[m.idx_b], self.K, self.dist)

    # Returns the LoopUpdates caused by this keyframe (several when the vocabulary has just been trained)
    def add(self, kf):
        self.kfs[kf.id] = kf
        self.backlog.append(kf)
        if self.encoder.centers is None:
            if len(self.backlog) < VOCAB_KFS:
                return []
            with self.timer.stage("loop: vocabulary"):
                self.encoder.fit([k.descriptors for k in self.backlog])
        todo, self.backlog = self.backlog, []
        updates = []
        for k in todo:
            with self.timer.stage("loop: encode"):
                desc = self.encoder.encode(k.descriptors)
            updates.append(self.detector.process(k, desc))
        return updates


# Average GPU utilisation (%) while the block runs, from nvidia-smi once per second. None without a GPU
class GpuMonitor:
    def __enter__(self):
        self.proc = None
        if torch.cuda.is_available():
            try:
                self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits",
                                              "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0], "-l", "1"],
                                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            except OSError:
                pass
        return self

    def __exit__(self, *exc):
        self.mean = None
        if self.proc:
            self.proc.terminate()
            vals = [float(v) for v in self.proc.communicate()[0].split() if v.replace(".", "").isdigit()]
            self.mean = float(np.mean(vals)) if vals else None


def write_traj(path, stamps, poses):
    rows = np.array([[t, *to_tum(T)] for t, T in zip(stamps, poses)])
    np.savetxt(path, rows, fmt="%.6f")
    return rows


def run_sequence(root, out, extractor, max_frames=0):
    data = TUMDataset(root)
    n = min(len(data), max_frames or len(data))
    timer = Timer()
    tr = tracker_module.Tracker(extractor)
    raw_match, raw_pnp = tr.matcher.match, pose_estimation.estimate_pose

    # Warm up outside the timing: the first calls load LighterGlue and compile GPU kernels
    first = data[0]
    for _ in range(3):
        f = extractor.extract(first.image)
        raw_match(f, f, (first.width, first.height))

    raw_extract = extractor.extract
    extractor.extract = timer.wrap("xfeat", raw_extract)
    tr.matcher.match = timer.wrap("lighterglue", raw_match)
    tracker_module.estimate_pose = timer.wrap("pnp", raw_pnp)               # the tracker's PnP
    pose_estimation.estimate_pose = timer.wrap("loop: pnp", raw_pnp)        # PnPVerifier's (it imports it at call time)
    loops = Loops(timer.wrap("loop: lighterglue", raw_match), first, timer)
    backend = IncrementalBackend()

    stamps, vo, ok, on_kf = [], [], [], []      # one entry per frame; on_kf = (keyframe id, pose in that keyframe)
    active = set()
    kf = None
    try:
        with GpuMonitor() as gpu:
            w0, c0 = time.perf_counter(), time.process_time()
            for i in range(n):
                with timer.stage("load"):
                    frame = data[i]
                r = tr.process(frame)
                if r.keyframe is not None:
                    kf = r.keyframe             # can be the frame before this one (the tracker promoted it)
                    with timer.stage("isam2"):
                        backend.add_keyframe(kf)
                    with timer.stage("loop search"):
                        updates = loops.add(kf)
                    with timer.stage("isam2"):
                        for u in updates:
                            bad = backend.apply(u)
                            active = (active | {L.id for L in u.added}) - set(u.retracted) - set(bad)
                stamps.append(frame.stamp)
                vo.append(r.T_odom_cur)
                ok.append(r.ok)
                on_kf.append((kf.id, inv_T(kf.T_odom_kf) @ r.T_odom_cur))
            wall, cpu = time.perf_counter() - w0, time.process_time() - c0
    finally:
        extractor.extract = raw_extract
        tracker_module.estimate_pose = pose_estimation.estimate_pose = raw_pnp

    poses = backend.poses()
    ok = np.array(ok)
    os.makedirs(out, exist_ok=True)
    traj = {"vo": write_traj(os.path.join(out, "vo.txt"), stamps, vo),
            "slam": write_traj(os.path.join(out, "slam.txt"), stamps, [poses[k] @ T for k, T in on_kf])}
    gt = load_groundtruth(root)
    res = {"frames": n, "partial": n < len(data), "lost": int((~ok).sum()), "tracked_pct": 100 * float(ok.mean()),
           "keyframes": len(poses), "loops": len(active), "fps": n / wall, "wall_s": wall, "cores": cpu / wall, "gpu_pct": gpu.mean}
    for name, t in traj.items():
        e, matched = ate(t, gt)
        res[f"ate_{name}_cm"], res["poses_scored"] = 100 * e, matched
        res[f"ate_{name}_tracked_cm"] = 100 * ate(t[ok], gt)[0]
    timer.wall["other"] = wall - sum(timer.wall[s] for s in STAGES)
    timer.cpu["other"] = cpu - sum(timer.cpu[s] for s in STAGES)
    timer.wall["loop: retrieval + checks"] = timer.wall["loop search"] - sum(timer.wall[s] for s in LOOP_PARTS)
    timer.cpu["loop: retrieval + checks"] = timer.cpu["loop search"] - sum(timer.cpu[s] for s in LOOP_PARTS)
    res["ms_per_frame"] = {s: 1000 * v / n for s, v in timer.wall.items()}
    res["stage_cores"] = {s: timer.cpu[s] / v if v > 0 else 0.0 for s, v in timer.wall.items()}
    res["calls_per_frame"] = {s: v / n for s, v in timer.calls.items()}
    return res


def table(header, rows):
    return "\n".join(["| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]])


def tables(results):
    names = list(results)
    acc = []
    for s in names:
        r = results[s]
        acc.append([s + (" (partial)" if r["partial"] else ""), f"{r['ate_slam_cm']:.1f}", f"{r['ate_slam_tracked_cm']:.1f}",
                    f"{r['ate_vo_cm']:.1f}", f"{r['ate_vo_tracked_cm']:.1f}", f"{r['tracked_pct']:.1f}% ({r['lost']} lost)",
                    f"{r['fps']:.1f}", str(r["frames"]), str(r["keyframes"]), str(r["loops"])])
    keys = ["ate_slam_cm", "ate_slam_tracked_cm", "ate_vo_cm", "ate_vo_tracked_cm"]
    acc.append(["**average**", *(f"{np.mean([results[s][k] for s in names]):.1f}" for k in keys),
                f"{np.mean([results[s]['tracked_pct'] for s in names]):.1f}%", f"{np.mean([results[s]['fps'] for s in names]):.1f}",
                "", "", ""])
    one = table(["sequence", "SLAM ATE (cm)", "SLAM ATE tracked", "VO ATE", "VO ATE tracked", "tracked", "fps", "frames",
                 "keyframes", "loops"], acc)

    prof = []
    for st in [*STAGES[:5], *LOOP_PARTS, "loop: retrieval + checks", "isam2", "other"]:
        ms = [results[s]["ms_per_frame"].get(st, 0.0) for s in names]
        total_ms = sum(results[s]["ms_per_frame"].get(st, 0.0) * results[s]["frames"] for s in names)
        cores = sum(results[s]["stage_cores"].get(st, 0.0) * results[s]["ms_per_frame"].get(st, 0.0) * results[s]["frames"]
                    for s in names) / max(total_ms, 1e-9)
        share = total_ms / 10 / sum(results[s]["wall_s"] for s in names)
        prof.append([("- " if st.startswith("loop:") else "") + st, *(f"{m:.1f}" for m in ms), f"{share:.0f}%", f"{cores:.1f}"])
    prof.append(["**total**", *(f"{1000 * results[s]['wall_s'] / results[s]['frames']:.1f}" for s in names), "100%",
                 f"{sum(results[s]['cores'] * results[s]['wall_s'] for s in names) / sum(results[s]['wall_s'] for s in names):.1f}"])
    gpu = [results[s]["gpu_pct"] for s in names]
    prof.append(["GPU utilisation", *("-" if g is None else f"{g:.0f}%" for g in gpu), "", ""])
    two = table(["ms per frame", *names, "share", "CPU cores"], prof)
    return f"{one}\n\n{two}\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with the unpacked TUM sequences")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", nargs="*", choices=list(SEQUENCES), default=list(SEQUENCES))
    ap.add_argument("--max-frames", type=int, default=0, help="stop early, for a quick check only (0 = all)")
    args = ap.parse_args()
    missing = [d for d in (SEQUENCES[s] for s in args.seq) if not os.path.isdir(os.path.join(args.data, d))]
    if missing:
        ap.error(f"not in {args.data}: {', '.join(missing)}")

    dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    machine = (f"{dev}, {len(os.sched_getaffinity(0))} CPU threads available; torch {torch.__version__} uses "
               f"{torch.get_num_threads()}, OpenCV {cv2.__version__} uses {cv2.getNumThreads()}, "
               f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS', 'not set')}")
    print(machine, flush=True)
    os.makedirs(args.out, exist_ok=True)
    extractor = FeatureExtractor()
    results = {}
    for s in args.seq:
        results[s] = r = run_sequence(os.path.join(args.data, SEQUENCES[s]), os.path.join(args.out, SEQUENCES[s]), extractor,
                                      args.max_frames)
        print(f"{s}: SLAM ATE {r['ate_slam_cm']:.1f} cm, VO {r['ate_vo_cm']:.1f} cm, {r['tracked_pct']:.1f}% tracked, "
              f"{r['fps']:.1f} fps, {r['loops']} loops", flush=True)
        with open(os.path.join(args.out, "results.json"), "w") as fh:      # after every sequence, so a crash loses little
            json.dump({"machine": machine, "sequences": results}, fh, indent=1)
    text = f"{machine}\n\n{tables(results)}"
    with open(os.path.join(args.out, "tables.md"), "w") as fh:
        fh.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()
