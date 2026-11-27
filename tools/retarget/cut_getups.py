"""Cut the individual get-ups out of the long retargeted LAFAN1 recordings (tools/retarget/postprocess.py output).

Each fallAndGetUp file is one 100-170 s take: walking, falling, lying, getting up, walking on. A get-up is cut from where the
actor has landed and settled on the floor to where they stand again (plus a short hold), one .npz per get-up with the same
fields as the source, so the motion library reads the directory unchanged (one segment per file when its length is <= segment_s).

    python tools/retarget/cut_getups.py [--src DIR] [--dst DIR]     (needs numpy: the GMR env python)
"""
import argparse
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "motions")
p = argparse.ArgumentParser()
p.add_argument("--src", default=os.path.join(OUT, "lafan1_getup_ref"))
p.add_argument("--dst", default=os.path.join(OUT, "lafan1_getups"))
p.add_argument("--down", type=float, default=0.45, help="base height below this = down (m)")
p.add_argument("--up", type=float, default=0.70, help="base height above this, held, = up again (m)")
p.add_argument("--min_down", type=float, default=0.8, help="a down period shorter than this is a stumble, not a get-up (s)")
p.add_argument("--merge", type=float, default=1.0, help="down periods closer than this are one get-up (s)")
p.add_argument("--settle_speed", type=float, default=0.4, help="the fall is over once the base moves slower than this (m/s)")
p.add_argument("--pre", type=float, default=0.3, help="lying before the get-up starts, after settling (s)")
p.add_argument("--post", type=float, default=0.5, help="standing held after the actor has settled (s)")
p.add_argument("--settle_joint", type=float, default=0.4, help="settled = mean |joint velocity| below this (rad/s)")
p.add_argument("--max_settle", type=float, default=3.0, help="wait at most this long for the actor to settle (s)")
p.add_argument("--full", type=float, default=0.78, help="full standing height (m)")
p.add_argument("--min_stand", type=float, default=0.5, help="stand at least this long after reaching full height (s)")
p.add_argument("--max_stand", type=float, default=1.5, help="...at most this long (s)")
p.add_argument("--hold_pad", type=float, default=1.0, help="then hold the last pose still for this long (s)")
p.add_argument("--walk_speed", type=float, default=0.6, help="end the get-up where the base moves away faster than this (m/s)")
p.add_argument("--max_len", type=float, default=11.0)
p.add_argument("--max_rise", type=float, default=9.0, help="skip if standing again takes longer than this after settling (s)")
args = p.parse_args()

TIME_KEYS = ("root_pos", "root_quat_wxyz", "root_lin_vel_w", "root_ang_vel_w", "dof_pos", "dof_vel", "contact", "contact_pos_w",
             "body_pos_w")


def runs(mask):
    """[start, end] (inclusive) of every True run"""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def main():
    os.makedirs(args.dst, exist_ok=True)
    for f in glob.glob(os.path.join(args.dst, "*.npz")):
        os.remove(f)
    total, lens = 0, []
    for path in sorted(glob.glob(os.path.join(args.src, "*.npz"))):
        d = np.load(path)
        fps = float(d["fps"])
        z = d["root_pos"][:, 2]
        speed = np.linalg.norm(d["root_lin_vel_w"], axis=1)
        T = len(z)
        down = runs(z < args.down)
        merged = []
        for a, b in down:
            if merged and a - merged[-1][1] < args.merge * fps:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        name = os.path.splitext(os.path.basename(path))[0]
        n = 0
        for a, b in merged:
            if (b - a) / fps < args.min_down:
                continue
            # up again: base above `up` for 0.3 s
            hold = int(0.3 * fps)
            e = next((t for t in range(b, T - hold) if (z[t:t + hold] > args.up).all()), None)
            if e is None:
                continue
            # settled: after the fall's impact, the base slows down (the first such frame in the down period)
            s = next((t for t in range(a, b + 1) if speed[t] < args.settle_speed), a)
            s = max(s - int(args.pre * fps), 0)
            if (e - s) / fps > args.max_rise + args.pre:
                continue
            # standing: the base is near full height (the up threshold is only "mostly up"); a get-up ends a moment after that,
            # or earlier if the actor is already walking off (never before min_stand after reaching full height)
            hold = int(0.3 * fps)
            full = next((t for t in range(e, T - hold) if (z[t:t + hold] > args.full).all()), e)
            xy = np.linalg.norm(d["root_lin_vel_w"][:, :2], axis=1)
            lo, hi = full + int(args.min_stand * fps), full + int(args.max_stand * fps)
            e_walk = next((t for t in range(lo, min(hi, T)) if xy[t] > args.walk_speed), min(hi, T))
            e = min(e_walk, T)
            if e - full < int(args.min_stand * fps) * 0.5:      # the take ends right after: no standing to show
                continue
            if (e - s) / fps > args.max_len:
                s = e - int(args.max_len * fps)
            out = {k: d[k][s:e] for k in TIME_KEYS}
            pad = int(args.hold_pad * fps)
            if pad:                      # hold the last pose still: the policy must stay standing, not just arrive
                for k in TIME_KEYS:
                    last = np.repeat(out[k][-1:], pad, axis=0)
                    if k in ("root_lin_vel_w", "root_ang_vel_w", "dof_vel"):
                        last[:] = 0.0
                    out[k] = np.concatenate([out[k], last])
            for k in d.files:
                if k not in TIME_KEYS:
                    out[k] = d[k]
            np.savez(os.path.join(args.dst, f"{name}_g{n:02d}.npz"), **out)
            lens.append((e - s) / fps + args.hold_pad)
            print(f"{name}_g{n:02d}  src {s / fps:6.1f}-{e / fps:6.1f} s  {(e - s) / fps:4.1f} s  base z {z[s:e].min():.2f}..{z[s:e].max():.2f}")
            n += 1
        total += n
    lens = np.array(lens)
    print(f"\n{total} get-ups -> {args.dst}; length mean {lens.mean():.1f} s, min {lens.min():.1f}, max {lens.max():.1f}; "
          f"{lens.sum():.0f} s in all")


if __name__ == "__main__":
    main()
