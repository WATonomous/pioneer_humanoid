# For a RealSense stereo bag with a unified IMU topic: write imu.txt (backend format) and
# T_cam_imu.txt (IMU pose in the left IR optical frame, from /tf_static).
# usage: prep_stereo_imu.py <bag> <out_dir> [imu_topic] [cam_frame]
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from slam_core.io.ros2bag import _BagReader, _TS

bag, out = Path(sys.argv[1]), Path(sys.argv[2])
imu_topic = sys.argv[3] if len(sys.argv) > 3 else "/hal/imu"
cam_frame = sys.argv[4] if len(sys.argv) > 4 else "camera_infra1_optical_frame"
out.mkdir(parents=True, exist_ok=True)

tf, imu_frame, n = {}, None, 0
with _BagReader(bag) as r, open(out / "imu.txt", "w") as f:
    f.write("# stamp gx gy gz ax ay az  (s, rad/s, m/s^2)\n")
    conns = [c for c in r.connections if c.topic in (imu_topic, "/tf_static")]
    for c, _, raw in r.messages(connections=conns):
        m = _TS.deserialize_cdr(raw, c.msgtype)
        if c.topic == "/tf_static":
            for t in m.transforms:
                T = np.eye(4)
                q, p = t.transform.rotation, t.transform.translation
                T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                T[:3, 3] = [p.x, p.y, p.z]
                tf[t.child_frame_id] = (t.header.frame_id, T)
            continue
        imu_frame = imu_frame or m.header.frame_id
        s, w, a = m.header.stamp, m.angular_velocity, m.linear_acceleration
        f.write(f"{s.sec + s.nanosec * 1e-9:.6f} {w.x:.6f} {w.y:.6f} {w.z:.6f} {a.x:.6f} {a.y:.6f} {a.z:.6f}\n")
        n += 1


def to_root(frame):
    T = np.eye(4)
    while frame in tf:
        parent, T_pc = tf[frame]
        T, frame = T_pc @ T, parent
    return T


T_cam_imu = np.linalg.inv(to_root(cam_frame)) @ to_root(imu_frame)
np.savetxt(out / "T_cam_imu.txt", T_cam_imu, header=f"IMU ({imu_frame}) pose in {cam_frame}")
print(f"{n} IMU samples -> {out / 'imu.txt'}")
print(f"T_cam_imu: translation {np.round(T_cam_imu[:3, 3] * 100, 2)} cm, "
      f"rotation {np.degrees(R.from_matrix(T_cam_imu[:3, :3]).magnitude()):.2f} deg -> {out / 'T_cam_imu.txt'}")
