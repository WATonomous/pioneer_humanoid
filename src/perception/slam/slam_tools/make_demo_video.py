# Demo video: camera feed + XFeat keypoints + tracked/lost label, next to a live top-down trajectory.
# usage: make_demo_video.py <bag> <traj.txt (path to draw)> <vo.txt (tracked frames)> <out.mp4>
from scipy.spatial.transform import Rotation as Rot
import sys
import numpy as np
import cv2
from slam_core.io.ros2bag import Ros2BagDataset
from slam_core.frontend.features import FeatureExtractor

bag, traj_path, vo_path, out = sys.argv[1:5]
tracked = set(np.round(np.loadtxt(vo_path, comments="#")[:, 0], 6))   # stamps the tracker kept
traj = np.loadtxt(traj_path, comments="#")

# top-down view: project the path onto its 2 biggest directions of motion
P = traj[:, 1:4] - traj[:, 1:4].mean(0)
_, _, Vt = np.linalg.svd(P, full_matrices=False)
xy = P @ Vt[:2].T
S, M = 540, 40                                                         # panel size, margin
scale = (S - 2 * M) / np.ptp(xy, axis=0).max()
px = ((xy - xy.min(0)) * scale + M).astype(int)
fwd = Rot.from_quat(traj[:, 4:8]).as_matrix()[:, :, 2] @ Vt[:2].T   # camera's look direction, in the panel plane
fwd /= np.linalg.norm(fwd, axis=1, keepdims=True) + 1e-9

fx = FeatureExtractor()
W, H = 960, 540
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W + S, H))

for frame in Ros2BagDataset(bag):
    img = frame.image
    feats = fx.extract(img)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    for u, v in feats.keypoints.astype(int):
        cv2.circle(vis, (u, v), 3, (0, 255, 0), -1)
    ok = round(frame.stamp, 6) in tracked
    cv2.putText(vis, "TRACKED" if ok else "LOST - IMU bridging", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0) if ok else (0, 0, 255), 3)
    cv2.putText(vis, f"{len(feats.keypoints)} keypoints", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    vis = cv2.resize(vis, (W, H))

    panel = np.full((S, S, 3), 30, np.uint8)
    cv2.polylines(panel, [px], False, (80, 80, 80), 1)                 # whole path, faint
    cv2.circle(panel, tuple(px[0].tolist()), 9, (0, 255, 0), 2)       # start marker
    cv2.putText(panel, "start", (int(px[0][0]) + 12, int(px[0][1]) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    k = np.searchsorted(traj[:, 0], frame.stamp)
    if k > 1:
        cv2.polylines(panel, [px[:k]], False, (0, 220, 255), 2)        # path so far
    j = min(k, len(px) - 1)
    pos = tuple(px[j].tolist())
    tip = tuple((px[j] + fwd[j] * 35).astype(int).tolist())
    cv2.arrowedLine(panel, pos, tip, (0, 0, 255), 3, tipLength=0.35)  # where the camera is looking
    cv2.circle(panel, pos, 6, (0, 0, 255), -1)
    cv2.line(panel, (M, S - 20), (M + int(scale), S - 20), (255, 255, 255), 2)   # 1 m scale bar
    cv2.putText(panel, "1 m", (M + int(scale) + 8, S - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(panel, "VIO trajectory (top-down)", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    vw.write(np.hstack([vis, panel]))
vw.release()
print("->", out)
