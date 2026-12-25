# Demo video for a bag with a LiDAR map (/map): the camera on the left, the trajectory drawing itself on the
# floor map on the right, with a heading arrow and a flash when loop closure fires.
# The trajectory is aligned to the map with a rigid fit on the first --align-sec seconds against the ground truth
# (the car's LiDAR localization), the same way eval_vs_map.py does.
# usage: make_map_video.py <bag> <traj.txt> <gt_clean.txt> <out.mp4> [--run-dir DIR (for loops)] [--start-sec 100]
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from slam_core.io.ros2bag import _BagReader, _TS
from eval_vs_map import rigid

COLOR_TOPIC = "/camera/camera/color/image_raw/compressed"
H_OUT = 540                                    # output height; the camera panel is 4:3 at this height


def read_map(bag):
    with _BagReader(Path(bag)) as r:
        c = [c for c in r.connections if c.topic == "/map"]
        _, _, raw = next(r.messages(connections=c))
        m = _TS.deserialize_cdr(raw, c[0].msgtype)
    g = np.array(m.data, np.int8).reshape(m.info.height, m.info.width)
    img = np.full(g.shape + (3,), 60, np.uint8)            # unknown: dark grey
    img[g == 0] = (235, 235, 235)                           # free: light
    img[g > 50] = (20, 20, 20)                              # walls: black
    return img[::-1].copy(), m.info.resolution, m.info.origin.position.x, m.info.origin.position.y


def nearest(stamps, t):
    k = np.searchsorted(stamps, t).clip(1, len(stamps) - 1)
    return k - (np.abs(stamps[k - 1] - t) < np.abs(stamps[k] - t))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("traj")
    p.add_argument("gt")
    p.add_argument("out")
    p.add_argument("--run-dir", help="folder with keyframes.txt + loops.txt, to show loop closures")
    p.add_argument("--start-sec", type=float, default=100.0)
    p.add_argument("--align-sec", type=float, default=180.0,
                   help="fit the path to the map on this many seconds (the ground truth is only good to ~180 s)")
    p.add_argument("--stride", type=int, default=2, help="use every Nth camera frame (2 = 2x speed at 30 fps)")
    a = p.parse_args()

    traj, gt = np.loadtxt(a.traj, comments="#"), np.loadtxt(a.gt, comments="#")
    k = nearest(gt[:, 0], traj[:, 0])
    ok = (np.abs(gt[k, 0] - traj[:, 0]) < 0.02) & (traj[:, 0] < traj[0, 0] + a.align_sec)
    R, t = rigid(traj[ok, 1:4], gt[k[ok], 1:4])
    P = (R @ traj[:, 1:4].T).T + t                                       # positions in the map frame
    fwd = (R @ Rot.from_quat(traj[:, 4:8]).as_matrix()[:, :, 2].T).T     # camera look direction in the map frame

    # loops: positions of both keyframes, shown from the moment the loop is found
    loops = []
    if a.run_dir and (Path(a.run_dir) / "loops.txt").exists():
        kf = np.loadtxt(Path(a.run_dir) / "keyframes.txt", comments="#")
        kf_stamp = dict(zip(kf[:, 0].astype(int), kf[:, 2]))
        L = np.loadtxt(Path(a.run_dir) / "loops.txt", comments="#", ndmin=2)
        for new_id, old_id, s in L[:, :3]:
            i_new, i_old = nearest(traj[:, 0], s), nearest(traj[:, 0], kf_stamp[int(old_id)])
            loops.append((s, P[i_new, :2], P[i_old, :2]))

    # map panel: crop to the trajectory, scale to the output height
    base, res, ox, oy = read_map(a.bag)
    H = base.shape[0]
    px = np.stack([(P[:, 0] - ox) / res, H - 1 - (P[:, 1] - oy) / res], 1)
    lo, hi = px.min(0) - 60, px.max(0) + 60
    x0, y0 = np.maximum(lo, 0).astype(int)
    x1, y1 = np.minimum(hi, [base.shape[1] + 400, H + 400]).astype(int)
    pad = np.full((max(y1, H), max(x1, base.shape[1]), 3), 60, np.uint8)   # room for driving off the map
    pad[:H, :base.shape[1]] = base
    crop = pad[y0:y1, x0:x1]
    s = H_OUT / crop.shape[0]
    panel0 = cv2.resize(crop, (int(crop.shape[1] * s), H_OUT), interpolation=cv2.INTER_AREA)
    pts = ((px - [x0, y0]) * s).astype(np.int32)

    def to_px(xy):                                                          # map metres -> panel pixel
        return ((np.array([(xy[0] - ox) / res, H - 1 - (xy[1] - oy) / res]) - [x0, y0]) * s).astype(int)

    loops = [(st, tuple(to_px(n)), tuple(to_px(o))) for st, n, o in loops]
    cv2.putText(panel0, "LiDAR floor map", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    m10 = int(10 / res * s)                                               # 10 m scale bar
    cv2.line(panel0, (15, H_OUT - 18), (15 + m10, H_OUT - 18), (255, 255, 255), 3)
    cv2.putText(panel0, "10 m", (22 + m10, H_OUT - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    W_CAM = H_OUT * 4 // 3
    W = W_CAM + panel0.shape[1]
    W += W % 2
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H_OUT}", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)

    stamps = traj[:, 0]
    tracked = set(np.round(stamps, 3))
    t_first, n_in = None, 0
    with _BagReader(Path(a.bag)) as r:
        conns = [c for c in r.connections if c.topic == COLOR_TOPIC]
        for c, _, raw in r.messages(connections=conns):
            msg = _TS.deserialize_cdr(raw, c.msgtype)
            st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            t_first = st if t_first is None else t_first
            if st < t_first + a.start_sec or st > stamps[-1] + 1.0:
                continue
            n_in += 1
            if (n_in - 1) % a.stride:
                continue
            cam = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
            cam = cv2.resize(cam, (W_CAM, H_OUT), interpolation=cv2.INTER_AREA)
            ok = round(st, 3) in tracked
            cv2.putText(cam, "TRACKING" if ok else "LOST", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
                        (60, 220, 60) if ok else (40, 40, 230), 3)

            panel = panel0.copy()
            j = int(np.searchsorted(stamps, st))
            if j > 1:
                cv2.polylines(panel, [pts[:j]], False, (40, 40, 220), 2, cv2.LINE_AA)
            for ls, pn, po in loops:
                if ls <= st:
                    cv2.line(panel, pn, po, (0, 215, 255), 2, cv2.LINE_AA)
                    cv2.circle(panel, pn, 7, (0, 215, 255), 2, cv2.LINE_AA)
                    if st - ls < 1.5:
                        cv2.putText(panel, "LOOP CLOSED", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 215, 255), 2)
            jj = min(j, len(pts) - 1)
            d = fwd[jj, :2] * [1, -1]
            d = d / (np.linalg.norm(d) + 1e-9)
            pos = tuple(int(v) for v in pts[jj])
            cv2.arrowedLine(panel, pos, tuple(int(v) for v in pts[jj] + d * 22), (255, 120, 0), 3, tipLength=0.4)
            cv2.circle(panel, pos, 6, (255, 120, 0), -1)

            frame = np.zeros((H_OUT, W, 3), np.uint8)
            frame[:, :W_CAM] = cam
            frame[:, W_CAM:W_CAM + panel.shape[1]] = panel
            enc.stdin.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())
    enc.stdin.close()
    enc.wait()
    print("->", a.out)


if __name__ == "__main__":
    main()
