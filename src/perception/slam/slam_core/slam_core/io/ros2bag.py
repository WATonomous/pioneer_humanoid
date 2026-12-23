"""ROS 2 bag loader (realsense2_camera recordings): left IR + depth -> Frames."""
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
from slam_core.types.frame import Frame
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore
import cv2

STREAMS = {  # image topic, camera_info topic, depth topic registered to that image
    "ir": ("/camera/camera/infra1/image_rect_raw", "/camera/camera/infra1/camera_info",
           "/camera/camera/depth/image_rect_raw"),
    "color": ("/camera/camera/color/image_raw", "/camera/camera/color/camera_info",
              "/camera/camera/aligned_depth_to_color/image_raw"),
}

_TS = get_typestore(Stores.ROS2_JAZZY)


class _BagReader(Reader):
    """rosbag2 Reader that skips the bag's embedded msg defs (the RealSense
    Metadata def has \\r\\n endings that break AnyReader) and decodes with
    the built-in Jazzy types instead."""

    def deserialize(self, raw, msgtype):
        return _TS.deserialize_cdr(raw, msgtype)


class Ros2BagDataset:
    """Iterate a realsense2_camera bag as Frames (left IR + depth with the same stamp).

    On the D455, depth/image_rect_raw is already in the left-IR frame when both streams
    have the same resolution, so no alignment step is needed.
    """

    def __init__(self, path, stream="color", depth_scale=0.001, max_depth=6.0):
        self.path = Path(path)
        self.img_topic, self.info_topic, self.depth_topic = STREAMS[stream]
        self.depth_scale = depth_scale
        self.max_depth = max_depth
        self.typestore = get_typestore(Stores.ROS2_HUMBLE)
        self.K, self.dist = self._read_info()

    def _reader(self):
        return _BagReader(Path(self.path))

    def _read_info(self):
        with self._reader() as r:
            conns = [c for c in r.connections if c.topic == self.info_topic]
            for c, _, raw in r.messages(connections=conns):
                msg = r.deserialize(raw, c.msgtype)
                return np.array(msg.k, dtype=np.float64).reshape(3, 3), np.array(msg.d, dtype=np.float64)
        raise ValueError(f"{self.info_topic} not found in {self.path}")

    def __iter__(self):
        with self._reader() as r:
            conns = [c for c in r.connections
                     if c.topic in (self.img_topic, self.depth_topic)]           # changed
            pending = {}  # header stamp -> {"ir": image, "depth": depth}
            seq = 0
            for c, _, raw in r.messages(connections=conns):
                msg = r.deserialize(raw, c.msgtype)
                key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                slot = pending.setdefault(key, {})
                if c.topic == self.img_topic:                                   # changed
                    img = msg.data.reshape(msg.height, msg.width, -1)           # changed:
                    if msg.encoding == "rgb8":  # color -> gray
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
                    elif msg.encoding == "bgr8":
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    else:  # mono8 (IR)
                        img = img[:, :, 0]
                    slot["ir"] = np.ascontiguousarray(img)
                else:
                    d = msg.data.view(np.uint16).reshape(msg.height, msg.width).astype(np.float32)
                    d *= self.depth_scale
                    d[d > self.max_depth] = 0.0
                    slot["depth"] = d
                if len(slot) == 2:  # both halves of this frame arrived
                    del pending[key]
                    yield Frame(stamp=key[0] + key[1] * 1e-9, image=slot["ir"], depth=slot["depth"],
                                K=self.K, dist=self.dist, seq=seq)
                    seq += 1
                if len(pending) > 30:  # drop halves that never found a partner
                    pending.pop(next(iter(pending)))
