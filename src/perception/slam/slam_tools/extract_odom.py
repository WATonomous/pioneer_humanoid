# Pull a nav_msgs/Odometry topic out of a ROS 2 bag as a TUM trajectory (stamp tx ty tz qx qy qz qw).
# Used for the micro bags' LiDAR localization (/hal/localization/odom) as ground truth.
import sys
from pathlib import Path
from slam_core.io.ros2bag import _BagReader, _TS

bag, topic, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
n = 0
with _BagReader(bag) as r, open(out, "w") as f:
    conns = [c for c in r.connections if c.topic == topic]
    for c, _, raw in r.messages(connections=conns):
        m = _TS.deserialize_cdr(raw, c.msgtype)
        s, p, q = m.header.stamp, m.pose.pose.position, m.pose.pose.orientation
        f.write(f"{s.sec + s.nanosec * 1e-9:.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.6f} {q.y:.6f} {q.z:.6f} {q.w:.6f}\n")
        n += 1
print(f"{n} poses -> {out}")
