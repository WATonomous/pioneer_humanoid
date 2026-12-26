#!/usr/bin/env python3
"""Does masking the robot's arms help the tracker? The full-body humanoid waves its arms in front of its head camera in MuJoCo.

    MUJOCO_GL=egl PYTHONPATH=slam_core python slam_tools/sim_arm_masking.py --out data/arm_masking

Rooms: `busy` (texture everywhere) and `plain` (mostly flat walls). Scenes: `still` (the camera does not move at all, so any motion the tracker reports is error) and `moving` (neck and
waist turn and the robot slides through the room). Each runs with the arms hidden (the best we can hope for), with the
arms and no mask, with the mask, and with the mask made wrong on purpose: camera calibration off by 2 deg and 1 cm, and
joint angles 33 ms old. The robot is posed directly, without physics, and the room is a textured box: this tests the
geometry and the tracker, not the real camera. T_HEAD_CAM is a guess, because the camera mount is not in the URDF.
Needs mujoco and a GPU or software OpenGL.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slam_core"))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from slam_core.frontend.features import FeatureExtractor  # noqa: E402
from slam_core.frontend.masking import RobotMask  # noqa: E402
from slam_core.frontend.tracker import Tracker  # noqa: E402
from slam_core.types.frame import Frame  # noqa: E402

ROBOT = os.path.join(HERE, "..", "..", "..", "..", "assets", "pioneer_whole_body_humanoid", "pioneer_whole_body_humanoid")
W, H, FOVY, FPS = 640, 480, 58.0, 30        # about the D455's colour camera
F = H / 2 / np.tan(np.radians(FOVY) / 2)
K = np.array([[F, 0, (W - 1) / 2], [0, F, (H - 1) / 2], [0, 0, 1]])
TILT = np.radians(25)                       # the camera looks this far down
# camera (x right, y down, z forward) in the head link, which faces -y with z up
T_HEAD_CAM = np.eye(4)
T_HEAD_CAM[:3, :3] = np.array([[-1, 0, 0], [0, np.sin(TILT), -np.cos(TILT)], [0, -np.cos(TILT), -np.sin(TILT)]])
T_HEAD_CAM[:3, 3] = [0, -0.13, 0.05]


# Random rectangles, circles and lines: something for the feature detector to find. A plain room has flat walls and few
def texture(rng, plain, size=1024):
    lo, hi = (165, 180) if plain else (60, 200)
    img = cv2.resize(rng.integers(lo, hi, (32, 32, 3), np.uint8), (size, size), interpolation=cv2.INTER_CUBIC)
    for _ in range(12 if plain else 260):
        c, p = [int(v) for v in rng.integers(0, 256, 3)], rng.integers(0, size, 2)
        q = p + rng.integers(-90, 90, 2)
        kind = rng.integers(3)
        if kind == 0:
            cv2.rectangle(img, [int(v) for v in p], [int(v) for v in q], c, -1)
        elif kind == 1:
            cv2.circle(img, [int(v) for v in p], int(rng.integers(5, 45)), c, -1)
        else:
            cv2.line(img, [int(v) for v in p], [int(v) for v in q], c, int(rng.integers(2, 9)))
    return img


def build(rng, plain):
    spec = mujoco.MjSpec.from_file(ROBOT + ".xml")
    spec.visual.map.znear = 0.005
    for g in list(spec.geoms):
        if g.name == "floor":
            spec.delete(g)
    room = spec.worldbody.add_body(name="room", mocap=True)     # sliding the room = sliding the robot
    walls = [([0, 0, -0.05], [3, 3, 0.05]), ([0, -2.6, 1.5], [3, 0.05, 1.6]), ([2.4, 0, 1.5], [0.05, 3, 1.6]),
             ([-2.4, 0, 1.5], [0.05, 3, 1.6])]
    boxes = [([x, y, s[2]], s) for x, y, s in ((0.1, -1.15, [0.6, 0.3, 0.4]), (-1.2, -1.8, [0.3, 0.3, 0.7]),
                                               (1.3, -1.7, [0.35, 0.25, 0.55]), (0.5, -2.1, [0.2, 0.2, 0.8]))]
    for i, (pos, half) in enumerate(walls + boxes):
        tex = texture(rng, plain)
        t = spec.add_texture(name=f"t{i}", type=mujoco.mjtTexture.mjTEXTURE_CUBE, width=1024, height=6144, nchannel=3)
        t.data = np.concatenate([tex] * 6).tobytes()
        m = spec.add_material(name=f"m{i}", specular=0, shininess=0)
        m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"t{i}"
        room.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos, material=f"m{i}", contype=0, conaffinity=0)
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.45] * 3, [0.4] * 3
    head = next(b for b in spec.bodies if b.name == "head")
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, (T_HEAD_CAM[:3, :3] @ np.diag([1, -1, -1])).ravel())  # MuJoCo cameras look along -z
    head.add_camera(name="cam", pos=T_HEAD_CAM[:3, 3], quat=quat, fovy=FOVY)
    return spec.compile()


# Joint angles (rad) at time t, and how far the robot has slid (m)
def motion(t, moving):
    s = np.sin
    ease = min(t / 1.0, 1.0)
    q = {"r_shoulder_pitch": -0.75 + 0.35 * s(1.7 * t), "l_shoulder_pitch": -0.75 + 0.35 * s(1.3 * t + 1),
         "r_shoulder_roll": 0.25 * s(1.1 * t), "l_shoulder_roll": 0.25 * s(0.9 * t + 2),
         "r_upper_arm_yaw": 0.5 * s(0.8 * t), "l_upper_arm_yaw": 0.5 * s(1.0 * t + 1),
         "r_elbow": -1.1 + 0.4 * s(2.1 * t), "l_elbow": -1.1 + 0.4 * s(1.9 * t + 0.5),
         "r_wrist_flex": 0.4 * s(2.5 * t), "l_wrist_flex": 0.4 * s(2.2 * t)}
    if not moving:
        return q, np.zeros(3)
    q.update(waist_yaw=ease * 0.25 * s(0.6 * t), neck_yaw=ease * 0.3 * s(0.9 * t), neck_pitch=ease * 0.12 * s(0.7 * t))
    return q, ease * np.array([0.35 * s(0.5 * t), 0.15 * s(0.8 * t), 0])


def render(model, seconds, moving, arms, rng):
    data, rgb, dep = mujoco.MjData(model), mujoco.Renderer(model, H, W), mujoco.Renderer(model, H, W)
    dep.enable_depth_rendering()
    opt = mujoco.MjvOption()
    if not arms:
        opt.geomgroup[1] = 0
    names = {model.joint(i).name: model.jnt_qposadr[i] for i in range(model.njnt)}
    frames = []
    for i in range(int(seconds * FPS)):
        q, slide = motion(i / FPS, moving)
        for n, v in q.items():
            data.qpos[names[n]] = v
        data.mocap_pos[0] = -slide
        mujoco.mj_forward(model, data)
        rgb.update_scene(data, "cam", opt)
        dep.update_scene(data, "cam", opt)
        img = cv2.cvtColor(rgb.render(), cv2.COLOR_RGB2GRAY).astype(float) + rng.normal(0, 2, (H, W))
        z = dep.render().astype(float)
        z = np.where((z > 0.3) & (z < 8), 40 / (40 / np.maximum(z, 0.01) + rng.normal(0, 0.15, (H, W))), 0)   # stereo-like noise
        T = np.eye(4)
        T[:3, :3] = data.cam("cam").xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        T[:3, 3] = data.cam("cam").xpos + slide
        joints = {n: float(data.qpos[a]) for n, a in names.items()}
        frames.append((i / FPS, np.clip(img, 0, 255).astype(np.uint8), np.maximum(z, 0).astype(np.float32), T, joints))
    rgb.close()
    dep.close()
    return frames


# Errors relative to the first frame: how far off the tracker's pose is, in cm and deg
def track(frames, extractor, mask, delay=0):
    tr, err, lost, used = Tracker(extractor), [], 0, []
    for i, (t, img, z, T, _) in enumerate(frames):
        m = mask(frames[max(i - delay, 0)][4], K, (W, H)) if mask else None
        r = tr.process(Frame(t, img, z, K, mask=m, seq=i))
        lost += not r.ok
        used.append(1 - m.mean() if mask else 0)
        E = np.linalg.inv(np.linalg.inv(frames[0][3]) @ T) @ r.T_odom_cur
        err.append((100 * np.linalg.norm(E[:3, 3]), np.degrees(np.linalg.norm(cv2.Rodrigues(E[:3, :3])[0]))))
    err = np.array(err)
    rms = np.sqrt((err ** 2).mean(0))
    return dict(rms_cm=rms[0], rms_deg=rms[1], max_cm=err[:, 0].max(), lost=lost, frames=len(frames), masked_pct=100 * np.mean(used))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0, help="room textures and noise")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    extractor = FeatureExtractor()
    good = RobotMask(ROBOT + ".urdf", "head", T_HEAD_CAM)
    off = np.eye(4)
    off[:3, :3], off[:3, 3] = cv2.Rodrigues(np.radians([1.2, -1.2, 1.1]))[0], [0.006, -0.006, 0.005]      # 2 deg, 1 cm
    bad = RobotMask(ROBOT + ".urdf", "head", T_HEAD_CAM @ off)
    results = {}
    for room in ("busy", "plain"):
        model = build(np.random.default_rng(args.seed), room == "plain")
        for scene in ("still", "moving"):
            noise = np.random.default_rng(args.seed + 1)
            with_arms = render(model, args.seconds, scene == "moving", True, noise)
            without = render(model, args.seconds, scene == "moving", False, noise)
            runs = {"no arms in view": (without, None, 0), "arms, no mask": (with_arms, None, 0),
                    "arms + mask": (with_arms, good, 0), "mask, calibration off": (with_arms, bad, 0),
                    "mask, joints 33 ms late": (with_arms, good, 1)}
            for name, (frames, mask, delay) in runs.items():
                results[f"{room} {scene}: {name}"] = r = track(frames, extractor, mask, delay)
                print(f"{room:5s} {scene:6s} {name:24s} RMS {r['rms_cm']:6.2f} cm {r['rms_deg']:5.2f} deg, max {r['max_cm']:6.2f} "
                      f"cm, {r['lost']}/{r['frames']} lost, {r['masked_pct']:.0f}% masked", flush=True)
            for i in range(0, len(with_arms), len(with_arms) // 4):
                _, img, _, _, joints = with_arms[i]
                shown, on = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), ~good(joints, K, (W, H))
                shown[on] = shown[on] // 2 + np.array([0, 0, 110], np.uint8)
                cv2.imwrite(os.path.join(args.out, f"{room}_{scene}_{i:04d}.png"), np.hstack([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), shown]))
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
