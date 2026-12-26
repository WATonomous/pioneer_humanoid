# Peek at the micro team's stereo bag: decode a few left/right IR frames and save them as PNGs.
# Image payload (despite the /zstd topic name): small header + gzip-compressed pixels
#   u32 height | u32 width | u8 bigendian | u32 step | u32 len(enc) | enc ("mono8") | gzip data
import sys
import gzip
import struct
from pathlib import Path
import numpy as np
import cv2
from slam_core.io.ros2bag import _BagReader, _TS

bag, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
want = {"/camera/camera/infra1/image_rect_raw/zstd": "left",
        "/camera/camera/infra2/image_rect_raw/zstd": "right",
        "/camera/camera/infra1/camera_info": "info_left",
        "/camera/camera/infra2/camera_info": "info_right"}


def decode(buf):
    h, w = struct.unpack_from("<II", buf, 0)
    n_enc = struct.unpack_from("<I", buf, 13)[0]
    enc = buf[17:17 + n_enc].decode()
    data = gzip.decompress(buf[17 + n_enc:])
    return np.frombuffer(data, np.uint8).reshape(h, w), enc


saved, infos, n_seen = {"left": 0, "right": 0}, {}, {"left": 0, "right": 0}
with _BagReader(bag) as r:
    conns = [c for c in r.connections if c.topic in want]
    for c, _, raw in r.messages(connections=conns):
        kind = want[c.topic]
        msg = _TS.deserialize_cdr(raw, c.msgtype)

        if kind.startswith("info"):
            if kind not in infos:
                infos[kind] = msg
                print(f"{kind}: {msg.width}x{msg.height}  fx={msg.k[0]:.2f}  P={np.round(msg.p, 3)}")
            continue

        n_seen[kind] += 1
        if saved[kind] < 3 and n_seen[kind] % 1000 == 1:          # frames 1, 1001, 2001
            img, enc = decode(bytes(msg.data))
            cv2.imwrite(str(out / f"{kind}_{saved[kind]}.png"), img)
            print(f"{kind} frame {n_seen[kind]}: {img.shape[1]}x{img.shape[0]} {enc}, mean brightness {img.mean():.0f}")
            saved[kind] += 1
        if min(saved.values()) >= 3 and len(infos) == 2:
            break

if "info_right" in infos:
    P = infos["info_right"].p
    print(f"stereo baseline: {-P[3] / P[0] * 100:.2f} cm")
print("->", out)
