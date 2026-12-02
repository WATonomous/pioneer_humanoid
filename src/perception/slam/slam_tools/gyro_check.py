#!/usr/bin/env python3
"""Measure a gyro's scale, axis misalignment, bias and time offset against a reference that knows how the IMU turned.

    python slam_tools/gyro_check.py --run data/run1                      # reference: VO keyframe rotations
    python slam_tools/gyro_check.py --euroc ~/data/euroc/V1_01_easy      # reference: EuRoC's Vicon (independent)
    python slam_tools/gyro_check.py --run RUNS/euroc8_V1_01_easy         # reference: VO on EuRoC (run_tum_loop.py)

Model: the true rate is M (raw - b) at time stamp + td. M = I + D: D's diagonal is each axis's scale error, its
antisymmetric part is a rotation between the gyro and the frame the backend assumes (an error in T_cam_imu's rotation),
its symmetric off-diagonal part is axes that are not at right angles. Fitted so that integrating the corrected gyro over
each segment turns the IMU as much as the reference says it turned (Gauss-Newton on the 12 numbers, Huber weights so a
bad VO segment can't drag the fit; td by a grid search around it).

How the error grows tells the causes apart: a scale error grows with how far the IMU has turned (0.5% is 1.8 deg per full
turn), a time offset with how fast it turns, a bias with time. So a check, not just a fit: M and b are also fitted on
the first half of the segments only and scored on the second half, against a bias-only fit. If M is real, it predicts
the half it never saw better than the bias alone does.

Reference rotations:
  --run DIR    keyframes.txt (each keyframe's VO rotation from the keyframe before it; tracking gaps left out) and
               imu.txt in DIR; T_cam_imu from DIR/t_cam_imu.txt if there is one (EuRoC runs), else --t-cam-imu, else the
               D455 left IR calibration. Same files, frames and slicing (imu_between) as the backend.
  --euroc DIR  EuRoC's Vicon marker poses (mav0/vicon0, Vicon rooms only), every --segment seconds. The Vicon does not
               use the IMU, unlike state_groundtruth_estimate0 (fused with this IMU, so it would hide a scale error).
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slam_core"))

from slam_core.backend.imu_fusion.imu import imu_between, read_imu  # noqa: E402
from slam_core.backend.imu_fusion.preintegration import T_CAM_IMU  # noqa: E402
from slam_core.types.pose import from_tum, quat_to_rot  # noqa: E402

MAX_SEGMENT = 1.5         # s: longer keyframe gaps are left out (--euroc: 1.5 x --segment)
HUBER_K = 1.345           # Huber threshold, in robust standard deviations of the segment residual
TD_GRID = np.arange(-0.030, 0.0301, 0.0025)   # s, time offsets tried


# --- references: lists of (t0, t1, R) with R the IMU's rotation from t0 to t1, in the IMU frame ---

def vo_segments(run_dir, T_cam_imu):
    R_ci = T_cam_imu[:3, :3]
    stamps, segs = {}, []
    for line in open(os.path.join(run_dir, "keyframes.txt")):
        if not line.strip() or line.startswith("#"):
            continue
        v = line.split()
        kf, prev, t = int(v[0]), int(v[1]), float(v[2])
        stamps[kf] = t
        if prev < 0 or int(v[11]) or prev not in stamps:      # first keyframe, or a tracking gap: no VO rotation
            continue
        R_cam = from_tum(v[3:10])[:3, :3]                      # T_prev_kf: VO's own measurement, not the odom chain
        segs.append((stamps[prev], t, R_ci.T @ R_cam @ R_ci))
    return segs


def vicon_segments(seq_dir, step):
    from slam_core.io.euroc import _T_BS, _mav0, _rows, read_sensor_yaml
    mav = _mav0(seq_dir)
    if not os.path.isdir(os.path.join(mav, "vicon0")):
        raise SystemExit(f"{seq_dir}: no vicon0 (only the Vicon rooms V1_*, V2_* have one)")
    R_BS = _T_BS(read_sensor_yaml(os.path.join(mav, "vicon0", "sensor.yaml")))[:3, :3]   # marker frame in the body (IMU)
    rows = np.array(_rows(os.path.join(mav, "vicon0", "data.csv")), dtype=float)
    t = rows[:, 0] * 1e-9
    R_w_marker = [quat_to_rot([qx, qy, qz, qw]) for qw, qx, qy, qz in rows[:, 4:8]]
    picks = [0]
    for i in range(1, len(t)):
        if t[i] - t[picks[-1]] >= step - 1e-6:
            picks.append(i)
    segs = []
    for a, b in zip(picks[:-1], picks[1:]):
        if t[b] - t[a] > step * 1.5:            # a dropout in the Vicon
            continue
        R_marker = R_w_marker[a].T @ R_w_marker[b]
        segs.append((t[a], t[b], R_BS @ R_marker @ R_BS.T))   # R_w_B = R_w_marker R_BS^T
    return segs


def euroc_imu(seq_dir):
    from slam_core.io.euroc import load_imu
    return load_imu(seq_dir)


# --- the fit ---

# Gyro samples of every segment, padded to one length (padding has dt = 0, so it doesn't turn anything)
def slice_segments(imu, segs, td):
    stamp, gyro, accel = imu
    stamp = stamp + td                          # the reading stamped s happened at s + td on the reference's clock
    G, DT, keep = [], [], []
    for i, (t0, t1, _) in enumerate(segs):
        if t1 - t0 > MAX_SEGMENT or t0 < stamp[0] or t1 > stamp[-1]:
            continue
        g, _, dt = imu_between(stamp, gyro, accel, t0, t1)
        G.append(g)
        DT.append(dt)
        keep.append(i)
    n = max(len(d) for d in DT)
    Gp, DTp = np.zeros((len(G), n, 3)), np.zeros((len(G), n))
    for i, (g, d) in enumerate(zip(G, DT)):
        Gp[i, :len(d)], DTp[i, :len(d)] = g, d
    return Gp, DTp, np.array(keep)


# Residual per segment (S, 3), rad: rotation from what the corrected gyro says to what the reference says
def residuals(x, G, DT, R_ref_inv):
    M, b = np.eye(3) + x[:9].reshape(3, 3), x[9:]
    w = (G - b) @ M.T
    R = Rotation.identity(len(G))
    for n in range(G.shape[1]):
        R = R * Rotation.from_rotvec(w[:, n] * DT[:, n, None])
    return (R_ref_inv * R).as_rotvec()


def robust_weights(r):
    norm = np.linalg.norm(r, axis=1)
    sigma = 1.4826 * np.median(norm) + 1e-12
    return np.minimum(1.0, HUBER_K * sigma / np.maximum(norm, 1e-12)), sigma


# Gauss-Newton with Huber weights on the free parameters (mask) of x = [D (9, row-major), b (3)]
def fit(G, DT, R_ref_inv, mask, x0=None, iters=8, eps=1e-6):
    x = np.zeros(12) if x0 is None else x0.copy()
    free = np.flatnonzero(mask)
    for _ in range(iters):
        r = residuals(x, G, DT, R_ref_inv)
        w, _ = robust_weights(r)
        J = np.empty((r.size, len(free)))
        for j, k in enumerate(free):
            xp, xm = x.copy(), x.copy()
            xp[k] += eps
            xm[k] -= eps
            J[:, j] = (residuals(xp, G, DT, R_ref_inv) - residuals(xm, G, DT, R_ref_inv)).ravel() / (2 * eps)
        W = np.repeat(w, 3)
        H = J.T @ (J * W[:, None])
        step = np.linalg.solve(H, -J.T @ (W * r.ravel()))
        x[free] += step
        if np.abs(step).max() < 1e-7:
            break
    r = residuals(x, G, DT, R_ref_inv)
    w, _ = robust_weights(r)
    W = np.repeat(w, 3)
    dof = max(r.size - len(free), 1)
    s2 = (W * r.ravel() ** 2).sum() / dof
    cov = np.zeros((12, 12))
    cov[np.ix_(free, free)] = s2 * np.linalg.inv(H)
    return x, r, cov


def rms_deg(r):
    return np.degrees(np.sqrt(np.mean(np.sum(r ** 2, axis=1))))


def robust_rms_deg(r):          # leaves out the worst 5% (VO failures), so one bad segment doesn't decide a comparison
    n = np.linalg.norm(r, axis=1)
    return np.degrees(np.sqrt(np.mean(np.sort(n)[:max(1, int(0.95 * len(n)))] ** 2)))


BIAS_ONLY = np.r_[np.zeros(9, bool), np.ones(3, bool)]
FULL = np.ones(12, bool)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="VO output folder (keyframes.txt, imu.txt)")
    src.add_argument("--euroc", help="EuRoC sequence folder with mav0/vicon0")
    ap.add_argument("--t-cam-imu", help="4x4 text file; default DIR/t_cam_imu.txt, else the D455 left IR calibration")
    ap.add_argument("--segment", type=float, default=0.5, help="--euroc: seconds per Vicon segment")
    ap.add_argument("--td", type=float, help="use this time offset (s) instead of searching for one")
    args = ap.parse_args()

    if args.run:
        tci_path = args.t_cam_imu or os.path.join(args.run, "t_cam_imu.txt")
        T_cam_imu = np.loadtxt(tci_path) if os.path.exists(tci_path) else T_CAM_IMU
        segs = vo_segments(args.run, T_cam_imu)
        imu = read_imu(os.path.join(args.run, "imu.txt"))
        print(f"reference: VO keyframe rotations, {args.run} (T_cam_imu: "
              f"{tci_path if os.path.exists(tci_path) else 'D455 left IR default'})")
    else:
        global MAX_SEGMENT
        MAX_SEGMENT = max(MAX_SEGMENT, 1.5 * args.segment)
        segs = vicon_segments(os.path.expanduser(args.euroc), args.segment)
        imu = euroc_imu(os.path.expanduser(args.euroc))
        print(f"reference: Vicon, {args.euroc}, {args.segment} s segments")

    def prepare(td):
        G, DT, keep = slice_segments(imu, segs, td)
        R_ref_inv = Rotation.from_matrix(np.array([segs[i][2] for i in keep])).inv()
        return G, DT, R_ref_inv, keep

    # Time offset: full fit at each td of the grid (bias-only at each td would let a scale error pull td around)
    if args.td is None:
        scores = []
        for td in TD_GRID:
            G, DT, R_ref_inv, _ = prepare(td)
            _, r, _ = fit(G, DT, R_ref_inv, FULL, iters=4)
            scores.append(robust_rms_deg(r))
        k = int(np.argmin(scores))
        if 0 < k < len(TD_GRID) - 1:                        # parabola through the best grid point and its neighbours
            a, b, c = scores[k - 1], scores[k], scores[k + 1]
            h = TD_GRID[1] - TD_GRID[0]
            td = TD_GRID[k] + 0.5 * h * (a - c) / (a - 2 * b + c) if a - 2 * b + c > 0 else TD_GRID[k]
        else:
            td = TD_GRID[k]
            print(f"warning: best time offset is at the edge of the search ({td * 1e3:+.1f} ms)")
        print("\ntime offset (IMU stamp + td = reference time): residual RMS (deg) per td")
        print("  " + "  ".join(f"{t * 1e3:+.1f}ms {s:.4f}" for t, s in zip(TD_GRID, scores) if abs(t) <= 0.0101))
    else:
        td = args.td
    G, DT, R_ref_inv, keep = prepare(td)
    durations = np.array([segs[i][1] - segs[i][0] for i in keep])
    turned = np.degrees(np.abs(np.array([Rotation.from_matrix(segs[i][2]).as_rotvec() for i in keep])).sum(axis=0))
    print(f"\n{len(keep)} segments ({len(segs) - len(keep)} left out: longer than {MAX_SEGMENT} s or outside the IMU), "
          f"{durations.sum():.0f} s; total turning per IMU axis x/y/z: " + " / ".join(f"{d:.0f}" for d in turned) + " deg")

    r0 = residuals(np.zeros(12), G, DT, R_ref_inv)                         # raw gyro, no correction
    xb, rb, _ = fit(G, DT, R_ref_inv, BIAS_ONLY)
    xf, rf, cov = fit(G, DT, R_ref_inv, FULL, x0=xb)
    sd = np.sqrt(np.diag(cov))

    D = xf[:9].reshape(3, 3)
    Dsd = sd[:9].reshape(3, 3)
    skew = 0.5 * (D - D.T)
    sym_off = 0.5 * (D + D.T) - np.diag(np.diag(D))
    print(f"\ntime offset td: {td * 1e3:+.2f} ms")
    print("\nfit                residual RMS (deg/segment)   robust (best 95%)")
    for name, r in (("raw gyro", r0), ("bias only", rb), ("bias + M", rf)):
        print(f"  {name:16s} {rms_deg(r):10.4f}                 {robust_rms_deg(r):10.4f}")
    print(f"\nbias b (rad/s):        {np.array2string(xf[9:], precision=5)}  +- {np.array2string(sd[9:], precision=5)}")
    print(f"  (bias-only fit:      {np.array2string(xb[9:], precision=5)})")
    print("scale error per axis (%): " + "   ".join(f"{a}: {100 * D[i, i]:+.3f} +- {100 * Dsd[i, i]:.3f}"
                                                   for i, a in enumerate("xyz")))
    print("  heading error per 360 deg turn about that axis (deg): "
          + "   ".join(f"{a}: {360 * D[i, i]:+.2f}" for i, a in enumerate("xyz")))
    theta = np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    print(f"frame rotation (antisymmetric part; a T_cam_imu rotation error), mrad: {np.array2string(1e3 * theta, precision=2)}"
          f"  = {np.degrees(np.linalg.norm(theta)):.3f} deg")
    print(f"non-orthogonality (symmetric off-diagonal), mrad: xy {1e3 * sym_off[0, 1]:+.2f}  "
          f"xz {1e3 * sym_off[0, 2]:+.2f}  yz {1e3 * sym_off[1, 2]:+.2f}")
    print("M = I + D:\n" + np.array2string(np.eye(3) + D, precision=6, suppress_small=True))

    # Hold-out check: fit on the first half of the segments, score on the second half
    h = len(keep) // 2
    first = (G[:h], DT[:h], R_ref_inv[:h])
    second = (G[h:], DT[h:], R_ref_inv[h:])
    xb1, _, _ = fit(*first, BIAS_ONLY)
    xf1, _, _ = fit(*first, FULL, x0=xb1)
    rb2, rf2 = residuals(xb1, *second), residuals(xf1, *second)
    print(f"\nhold-out (fit on first {h} segments, scored on the other {len(keep) - h}), robust RMS deg: "
          f"bias only {robust_rms_deg(rb2):.4f}, bias + M {robust_rms_deg(rf2):.4f} "
          f"({100 * (1 - robust_rms_deg(rf2) / robust_rms_deg(rb2)):+.1f}% better)")
    print("scale fitted on the first half (%): " + "  ".join(f"{a}: {100 * xf1[4 * i]:+.3f}" for i, a in enumerate("xyz")))


if __name__ == "__main__":
    main()
