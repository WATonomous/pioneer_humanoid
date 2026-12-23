# Build T_color_imu (IMU pose in the color optical frame) for --t-cam-imu,
# by removing the factory IR->color transform from the backend's IR T_CAM_IMU.
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from slam_core.io.ros2bag import _BagReader, _TS
from slam_core.backend.imu_fusion.preintegration import T_CAM_IMU

bag, out = Path(sys.argv[1]), sys.argv[2]

# 1. every static transform in the bag: child -> (parent, T_parent_child)
tf = {}
with _BagReader(bag) as r:
    conns = [c for c in r.connections if c.topic == "/tf_static"]
    for c, _, raw in r.messages(connections=conns):
        for t in _TS.deserialize_cdr(raw, c.msgtype).transforms:
            T = np.eye(4)
            q, p = t.transform.rotation, t.transform.translation
            T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
            T[:3, 3] = [p.x, p.y, p.z]
            tf[t.child_frame_id] = (t.header.frame_id, T)

# 2. chain a frame up to the root: T_root_frame


def to_root(frame):
    T = np.eye(4)
    while frame in tf:
        parent, T_pc = tf[frame]
        T, frame = T_pc @ T, parent
    return T


print("frames:", sorted(tf))
T_ir_color = np.linalg.inv(to_root("camera_infra1_optical_frame")) @ to_root("camera_color_optical_frame")
T_color_imu = np.linalg.inv(T_ir_color) @ T_CAM_IMU

print("T_infra1_color translation (m):", np.round(T_ir_color[:3, 3], 4))
print("T_color_imu translation (m):   ", np.round(T_color_imu[:3, 3], 4))
print("T_color_imu rotation (deg):     ", round(np.degrees(R.from_matrix(T_color_imu[:3, :3]).magnitude()), 3))
np.savetxt(out, T_color_imu, header="T_color_imu: IMU pose in the color optical frame (p_color = T @ p_imu)")
print("->", out)
