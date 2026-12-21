# ROS 2 bag of a rectified stereo pair (no depth topic) -> RGB-D-style Frames for the tracker.
# Depth comes from OpenCV SGBM on the left/right pair: Z = fx * baseline / disparity.
# Built for the micro team's F1TENTH bags (RealSense D435 IR pair, 640x360, ~60 Hz), whose /zstd image
# topics actually carry: u32 height | u32 width | u8 bigendian | u32 step | u32 len(enc) | enc | gzip(pixels)
import gzip
import struct
from pathlib import Path

import cv2
import numpy as np

from slam_core.io.ros2bag import _BagReader, _TS
from slam_core.types.frame import Frame

MICRO_TOPICS = {
    "left": "/camera/camera/infra1/image_rect_raw/zstd",
    "right": "/camera/camera/infra2/image_rect_raw/zstd",
    "left_info": "/camera/camera/infra1/camera_info",
    "right_info": "/camera/camera/infra2/camera_info",
}


def decode_image(buf):
    # header + gzip pixels -> HxW uint8
    h, w = struct.unpack_from("<II", buf, 0)
    n_enc = struct.unpack_from("<I", buf, 13)[0]
    return np.frombuffer(gzip.decompress(buf[17 + n_enc:]), np.uint8).reshape(h, w)


class Ros2StereoDataset:
    def __init__(self, path, topics=MICRO_TOPICS, stride=2, min_depth=0.2, max_depth=4.0, num_disp=64):
        self.path, self.topics, self.stride = Path(path), topics, stride
        self.min_depth, self.max_depth = min_depth, max_depth
        self.K, self.baseline = self._read_info()
        self.dist = np.zeros(5)                                   # images are already rectified
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=num_disp, blockSize=5,
            P1=8 * 5 * 5, P2=32 * 5 * 5, disp12MaxDiff=1, uniquenessRatio=10,
            speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def _read_info(self):
        # K from the left camera, baseline from the right camera's P (P[3] = -fx * baseline)
        want = {self.topics["left_info"]: "left", self.topics["right_info"]: "right"}
        info = {}
        with _BagReader(self.path) as r:
            conns = [c for c in r.connections if c.topic in want]
            for c, _, raw in r.messages(connections=conns):
                info.setdefault(want[c.topic], _TS.deserialize_cdr(raw, c.msgtype))
                if len(info) == 2:
                    break
        K = np.array(info["left"].k, dtype=float).reshape(3, 3)
        P = info["right"].p
        return K, -P[3] / P[0]

    def depth(self, left, right):
        disp = self.sgbm.compute(left, right).astype(np.float32) / 16.0
        depth = np.zeros_like(disp)
        ok = disp > 0.5
        depth[ok] = self.K[0, 0] * self.baseline / disp[ok]
        depth[(depth < self.min_depth) | (depth > self.max_depth)] = 0.0   # 0 = no depth, like the D455 loader
        return depth

    def __iter__(self):
        want = {self.topics["left"]: "left", self.topics["right"]: "right"}
        pending, n_pairs, seq = {}, 0, 0
        with _BagReader(self.path) as r:
            conns = [c for c in r.connections if c.topic in want]
            for c, _, raw in r.messages(connections=conns):
                msg = _TS.deserialize_cdr(raw, c.msgtype)
                key = (msg.header.stamp.sec, msg.header.stamp.nanosec)
                slot = pending.setdefault(key, {})
                slot[want[c.topic]] = bytes(msg.data)
                if len(slot) < 2:
                    continue
                del pending[key]
                n_pairs += 1
                if (n_pairs - 1) % self.stride:                    # keep every stride-th pair (60 -> 30 Hz)
                    continue
                left, right = decode_image(slot["left"]), decode_image(slot["right"])
                yield Frame(stamp=key[0] + key[1] * 1e-9, image=left, depth=self.depth(left, right),
                            K=self.K, dist=self.dist, seq=seq)
                seq += 1
                if len(pending) > 100:                             # drop unmatched halves so memory stays flat
                    pending.clear()
