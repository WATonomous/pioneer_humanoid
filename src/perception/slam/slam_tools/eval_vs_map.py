# Evaluate a VO trajectory against a bag's LiDAR localization and occupancy map (/map).
# Prints ATE (2D, rigid alignment) over growing time windows, so a localization failure late in the run
# (e.g. the robot driving off the mapped area) doesn't hide how the VO did before it, and draws both paths
# on the map (VO aligned on the first --align-sec seconds only).
# usage: eval_vs_map.py <bag> <gt.txt> <vo.txt> <out.png> [--align-sec 60]
import argparse
from pathlib import Path
import numpy as np
import cv2
from slam_core.io.ros2bag import _BagReader, _TS


def rigid(a, b):
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, mb - R @ ma


def main():
    p = argparse.ArgumentParser()
    p.add_argument("bag")
    p.add_argument("gt")
    p.add_argument("vo")
    p.add_argument("out")
    p.add_argument("--align-sec", type=float, default=60.0)
    a = p.parse_args()

    with _BagReader(Path(a.bag)) as r:
        c = [c for c in r.connections if c.topic == "/map"]
        _, _, raw = next(r.messages(connections=c))
        m = _TS.deserialize_cdr(raw, c[0].msgtype)
    W, H, res = m.info.width, m.info.height, m.info.resolution
    ox, oy = m.info.origin.position.x, m.info.origin.position.y
    grid = np.array(m.data, np.int8).reshape(H, W)

    gt, vo = np.loadtxt(a.gt, comments="#"), np.loadtxt(a.vo, comments="#")
    k = np.searchsorted(gt[:, 0], vo[:, 0]).clip(1, len(gt) - 1)
    k -= (np.abs(gt[k - 1, 0] - vo[:, 0]) < np.abs(gt[k, 0] - vo[:, 0]))
    ok = np.abs(gt[k, 0] - vo[:, 0]) < 0.02
    t, A, B = vo[ok, 0] - vo[0, 0], vo[ok, 1:4], gt[k[ok], 1:4]

    # ATE over growing windows
    cx = ((B[:, 0] - ox) / res).astype(int).clip(0, W - 1)
    cy = ((B[:, 1] - oy) / res).astype(int).clip(0, H - 1)
    on_map = grid[cy, cx] == 0
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(B[:, :2], axis=0), axis=1))]
    print(" window    GT on map   driven   ATE (2D)   % of dist")
    for w in range(60, int(t[-1]) + 60, 60):
        sel = t < w
        if sel.sum() < 50:
            continue
        R, tr = rigid(A[sel], B[sel])
        e = ((R @ A[sel].T).T + tr - B[sel])[:, :2]
        ate = np.sqrt((e ** 2).sum(1).mean())
        print(f" 0-{w:3d}s   {on_map[sel].mean():6.0%}    {dist[sel][-1]:6.0f} m   {ate:6.2f} m    "
              f"{100 * ate / dist[sel][-1]:5.1f}%")

    # both paths on the map, VO aligned on the first align-sec only
    R, tr = rigid(A[t < a.align_sec], B[t < a.align_sec])
    V = (R @ vo[:, 1:4].T).T + tr
    img = np.full((H, W, 3), 205, np.uint8)
    img[grid == 0] = 255
    img[grid > 50] = 0
    img = img[::-1].copy()

    def px(x, y):
        return np.stack([(x - ox) / res, H - 1 - (y - oy) / res], 1).astype(np.int32)

    cv2.polylines(img, [px(gt[:, 1], gt[:, 2])], False, (200, 120, 0), 1)   # GT: blue
    cv2.polylines(img, [px(V[:, 0], V[:, 1])], False, (0, 0, 220), 2)       # VO: red
    P = np.vstack([px(gt[:, 1], gt[:, 2]), px(V[:, 0], V[:, 1])])
    x0, y0 = np.maximum(P.min(0) - 40, 0)
    x1, y1 = P.max(0) + 40
    cv2.imwrite(a.out, cv2.resize(img[y0:y1, x0:x1], None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    print("->", a.out)


if __name__ == "__main__":
    main()
