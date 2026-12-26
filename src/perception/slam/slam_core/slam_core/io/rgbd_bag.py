# ROS 2 bag with colour + UNALIGNED depth (RealSense) -> Frames with depth aligned to the colour image.
# Built for the micro team's F1TENTH bags (D435i: colour JPEG 640x480, depth 848x480 16UC1 mm, ~30 Hz each,
# not hardware-synced -> paired by nearest stamp within max_dt).
# Depth payload (zstd_image_transport): <IIBII header (h, w, bigendian, step, len(enc)) | enc | gzip or zstd pixels
import gzip
import struct
from pathlib import Path

import cv2
import numpy as np
import zstandard
from scipy.spatial.transform import Rotation as R

from slam_core.io.ros2bag import _BagReader, _TS
from slam_core.types.frame import Frame

MICRO_RGBD = {
    "color": "/camera/camera/color/image_raw/compressed",
    "depth": "/camera/camera/depth/image_rect_raw/zstd",
    "color_info": "/camera/camera/color/camera_info",
    "depth_info": "/camera/camera/depth/camera_info",
    "color_frame": "camera_color_optical_frame",
    "depth_frame": "camera_depth_optical_frame",
}


def decode_depth(buf):
    h, w, _, step, n_enc = struct.unpack_from("<IIBII", buf, 0)
    payload = buf[17 + n_enc:]
    raw = gzip.decompress(payload) if payload[:2] == b"\x1f\x8b" else \
        zstandard.ZstdDecompressor().decompressobj().decompress(payload)
    return np.frombuffer(raw, np.uint16).reshape(h, step // 2)[:, :w]


class Ros2RgbdUnalignedDataset:
    def __init__(self, path, topics=MICRO_RGBD, max_dt=0.015, max_depth=5.0, stride=1, start_sec=0.0):
        self.path, self.topics, self.max_dt, self.max_depth, self.stride = Path(path), topics, max_dt, max_depth, stride
        self.start_sec = start_sec
        self.K, self.K_d, self.size, self.T_c_d = self._read_calib()
        self.dist = np.zeros(5)                                    # colour and depth are both undistorted

    def _read_calib(self):
        t = self.topics
        info, tf = {}, {}
        with _BagReader(self.path) as r:
            conns = [c for c in r.connections if c.topic in (t["color_info"], t["depth_info"], "/tf_static")]
            for c, _, raw in r.messages(connections=conns):
                m = _TS.deserialize_cdr(raw, c.msgtype)
                if c.topic == "/tf_static":
                    for x in m.transforms:
                        T = np.eye(4)
                        q, p = x.transform.rotation, x.transform.translation
                        T[:3, :3] = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
                        T[:3, 3] = [p.x, p.y, p.z]
                        tf[x.child_frame_id] = (x.header.frame_id, T)
                else:
                    info.setdefault(c.topic, m)
                if len(info) == 2 and t["color_frame"] in tf and t["depth_frame"] in tf:
                    break

        def to_root(frame):
            T = np.eye(4)
            while frame in tf:
                parent, T_pc = tf[frame]
                T, frame = T_pc @ T, parent
            return T

        ci, di = info[t["color_info"]], info[t["depth_info"]]
        K = np.array(ci.k, float).reshape(3, 3)
        K_d = np.array(di.k, float).reshape(3, 3)
        T_c_d = np.linalg.inv(to_root(t["color_frame"])) @ to_root(t["depth_frame"])   # depth point -> colour frame
        return K, K_d, (ci.height, ci.width), T_c_d

    def align(self, depth_mm):
        # depth pixels -> 3D (depth frame) -> colour frame -> colour pixels; nearest wins; 2x2 splat fills the gaps
        h, w = self.size
        v, u = np.nonzero(depth_mm)
        z = depth_mm[v, u].astype(np.float32) / 1000.0
        K_d, K = self.K_d, self.K
        P = np.stack([(u - K_d[0, 2]) / K_d[0, 0] * z, (v - K_d[1, 2]) / K_d[1, 1] * z, z])
        P = self.T_c_d[:3, :3] @ P + self.T_c_d[:3, 3:4]
        ok = (P[2] > 0.1) & (P[2] < self.max_depth)
        X, Y, Z = P[0, ok], P[1, ok], P[2, ok]
        uc = np.floor(K[0, 0] * X / Z + K[0, 2]).astype(np.int32)
        vc = np.floor(K[1, 1] * Y / Z + K[1, 2]).astype(np.int32)
        idx, val = [], []
        for du in (0, 1):
            for dv in (0, 1):
                uu, vv = uc + du, vc + dv
                m = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                idx.append(vv[m] * w + uu[m])
                val.append(Z[m])
        out = np.full(h * w, np.inf, np.float32)
        np.minimum.at(out, np.concatenate(idx), np.concatenate(val))   # nearest point wins
        out[np.isinf(out)] = 0.0
        return out.reshape(h, w)

    def __iter__(self):
        t = self.topics
        depths, pending, n, seq, t_first = [], [], 0, 0, None                     # recent (stamp, bytes) / colour waiting for depth
        with _BagReader(self.path) as r:
            conns = [c for c in r.connections if c.topic in (t["color"], t["depth"])]
            for c, _, raw in r.messages(connections=conns):
                m = _TS.deserialize_cdr(raw, c.msgtype)
                s = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
                if c.topic == t["depth"]:
                    depths.append((s, bytes(m.data)))
                    depths = depths[-10:]
                else:
                    pending.append((s, bytes(m.data)))
                # a colour frame is ready once a depth newer than it (+ max_dt) has arrived
                newest = depths[-1][0] if depths else -1
                while pending and newest >= pending[0][0] + self.max_dt:
                    cs, cbuf = pending.pop(0)
                    ds, dbuf = min(depths, key=lambda d: abs(d[0] - cs))
                    if abs(ds - cs) > self.max_dt:
                        continue
                    t_first = cs if t_first is None else t_first
                    if cs < t_first + self.start_sec:
                        continue
                    n += 1
                    if (n - 1) % self.stride:
                        continue
                    gray = cv2.imdecode(np.frombuffer(cbuf, np.uint8), cv2.IMREAD_GRAYSCALE)
                    yield Frame(stamp=cs, image=gray, depth=self.align(decode_depth(dbuf)),
                                K=self.K, dist=self.dist, seq=seq)
                    seq += 1
