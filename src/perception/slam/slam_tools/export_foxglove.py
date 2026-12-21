# Foxglove MCAP of a bag run: camera image, VO path, keyframes and live map (via prototype/viz.py),
# plus the backend+IMU (VIO) trajectory in green for comparison.
# usage: PYTHONPATH=slam_core:prototype python slam_tools/export_foxglove.py <bag> <vio_frames.txt> <out.mcap>
import sys
from types import SimpleNamespace as NS
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot
from slam_core.frontend.features import FeatureExtractor
from slam_core.frontend.tracker import Tracker
from slam_core.io.ros2bag import Ros2BagDataset
from viz import FoxgloveViz

bag, vio_path, out = sys.argv[1:4]
ds = Ros2BagDataset(bag)
fx = FeatureExtractor()
tr = Tracker()
viz = FoxgloveViz(server=False, mcap=out, cloud_every=6, cloud_step=8, map_voxel=0.08)  # lighter file
m, fg = viz.m, viz.fg

# VIO poses as 4x4s
vio = np.loadtxt(vio_path, comments="#")
T_vio = np.repeat(np.eye(4)[None], len(vio), axis=0)
T_vio[:, :3, :3] = Rot.from_quat(vio[:, 4:8]).as_matrix()
T_vio[:, :3, 3] = vio[:, 1:4]
align = None                      # maps VIO's (gravity-leveled) frame onto VO's odom frame, set at the first frame

vo = NS(keyframes=[], refs=[], loops=[])
lost_since_kf = 0
for i, f in enumerate(ds):
    r = tr.process(f)
    if not r.ok:
        lost_since_kf += 1
    if r.keyframe is not None:                       # what viz.py expects per keyframe
        kf = NS(T_odom_kf=r.T_odom_cur.copy(), tracking_gap=lost_since_kf > 0)
        vo.keyframes.append(kf)
        vo.refs.append(NS(image=f.image, depth=f.depth, kf=kf))
        lost_since_kf = 0
    res = NS(pose_w=r.T_odom_cur, state="ok" if r.ok else "lost")
    fv = NS(stamp=f.stamp, image=f.image, depth=f.depth, K=getattr(f, "K", ds.K))

    # debug image: keypoints + tracked/lost
    vis = cv2.cvtColor(f.image, cv2.COLOR_GRAY2BGR) if f.image.ndim == 2 else f.image.copy()
    for u, v in fx.extract(f.image).keypoints.astype(int):
        cv2.circle(vis, (int(u), int(v)), 3, (0, 255, 0), -1)
    cv2.putText(vis, "TRACKED" if r.ok else "LOST - IMU bridging", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                1.4, (0, 255, 0) if r.ok else (0, 0, 255), 3)

    # VIO path so far, green, in the odom frame
    k = np.searchsorted(vio[:, 0], f.stamp)
    if align is None and r.ok and k < len(vio) and abs(vio[k, 0] - f.stamp) < 1e-3:
        align = r.T_odom_cur @ np.linalg.inv(T_vio[k])
    if align is not None and k > 1 and i % 3 == 0:
        P = (align @ T_vio[:k])[:, :3, 3]
        line = m.LinePrimitive(type=m.LinePrimitiveLineType.LineStrip, thickness=3, scale_invariant=True,
                               points=[m.Point3(x=float(a), y=float(b), z=float(c)) for a, b, c in P],
                               color=m.Color(r=0.2, g=1.0, b=0.3, a=1.0))
        fg.log("/vio/trajectory", m.SceneUpdate(entities=[m.SceneEntity(
            timestamp=m.Timestamp.from_epoch_secs(f.stamp), frame_id="odom", id="vio", lines=[line])]),
            log_time=int(f.stamp * 1e9))

    viz.update(fv, res, vo, vis)
viz.close()
print("->", out)
