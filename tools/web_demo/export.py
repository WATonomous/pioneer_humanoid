"""Build the browser demo's static site (outputs/web_demo/site): the page, the get-up robot's MuJoCo model, the policies
and the get-up table.

    python tools/web_demo/export.py            # the site, with the checked-in get-up table
    python tools/web_demo/export.py --table    # rebuild that table from the motion clips first
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile

import mujoco
import numpy as np
import torch
import trimesh

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "pioneer_humanoid"))
from pioneer_humanoid.getup_urdf import CONTACT_GROUPS, MOTORS, SIM_MOTOR_GROUPS, getup_urdf_text  # noqa: E402

# the get-up task's joint order (Isaac's robot.joint_names): the order of its observations and actions
JOINTS = """Hip_F_L Hip_F_R waist_yaw Hip_A_L Hip_A_R l_shoulder_pitch neck_yaw r_shoulder_pitch Hip_R_L Hip_R_R
l_shoulder_roll neck_pitch r_shoulder_roll Knee_L Knee_R l_upper_arm_yaw r_upper_arm_yaw Ankle_P_L Ankle_P_R l_elbow r_elbow
Ankle_R_L Ankle_R_R l_forearm_roll r_forearm_roll l_wrist_dev r_wrist_dev l_wrist_flex r_wrist_flex""".split()
STAND = {"Hip_F": 0.25, "Knee": -0.5, "Ankle_P": -0.25}               # the default pose (leg_only.py); zero elsewhere
# the flat walker's: its 12 leg joints in its own order, and the torque limits it was trained with (as tools/demo/walkers.py)
LEGS = "Hip_F_L Hip_F_R Hip_A_L Hip_A_R Hip_R_L Hip_R_R Knee_L Knee_R Ankle_P_L Ankle_P_R Ankle_R_L Ankle_R_R".split()
LEG_EFFORT = {"Hip_F": 222.0, "Hip_A": 120.0, "Hip_R": 60.0, "Knee": 222.0, "Ankle_P": 60.0, "Ankle_R": 60.0}
POLICIES = {"walk": "models/pioneer_whole_body_flat/model_2299.pt", "getup": "models/pioneer_humanoid_getup/model_8398.pt",
            "foothold": "models/pioneer_whole_body_rough_foothold/model_4500.pt",
            "stairs": "models/pioneer_humanoid_stairs_foothold/model_599.pt"}
FOOT_PREDICTORS = {"foothold": "models/pioneer_whole_body_rough_foothold/foot_model_3505.pt",
                   "stairs": "models/pioneer_humanoid_stairs_foothold/foot_model_2505.pt"}
TORQUE_MARGIN, SPEED_MARGIN = 0.8, 0.85      # the get-up policy's safety margin
SUBSTEPS = 8                                 # physics steps per 20 ms policy step
BALLS, BALL_RADIUS, BALL_MASS = 15, 0.22, 5.0
FACES = 2500                                 # target per visual mesh
GREY, ICE = [0.34, 0.36, 0.40, 1.0], [0.68, 0.87, 0.96, 1.0]       # terrain colours
# the middle of each terrain patch, one per quadrant, 1.2 m off both axes
PATCHES = {"blocks": (3.2, 3.2), "steps": (2.95, -3.2), "stairs": (-3.44, -2.4), "ice": (-2.95, 2.95)}
# where the page can put the robot: x, y, heading
PLACES = {"start": (0.0, 0.0, 0.0), "blocks": (0.45, 3.2, 0.0), "steps": (0.45, -3.2, 0.0), "stairs": (-0.45, -2.4, math.pi),
          "ice": (-0.45, 2.95, math.pi)}


def thin(path: str) -> trimesh.Trimesh:
    """the mesh at about FACES triangles at most: edge collapse and, where that gets stuck (CAD exports are soups of
    small parts), vertices merged on a grid, coarser until it fits"""
    full = trimesh.load(path, force="mesh")
    if len(full.faces) > FACES:
        full = full.simplify_quadric_decimation(face_count=FACES)
    cell, vertices, faces = 0.001, full.vertices, full.faces
    while len(faces) > 2 * FACES:
        keys, inverse = np.unique(np.round(full.vertices / cell).astype(np.int64), axis=0, return_inverse=True)
        faces = inverse.reshape(-1)[full.faces]
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
        faces = faces[np.unique(np.sort(faces, axis=1), axis=0, return_index=True)[1]]
        vertices, cell = keys * cell, cell * 1.25
    return trimesh.Trimesh(vertices, faces, process=False)


def flight(x: float, y: float, rise: float, steps: int, half_width: float, spacing: float, tread: float, top: float) -> list:
    """boxes (x, y, half x, half y, height) of a staircase along x up to a landing ``top`` long and down again"""
    return [(x, y, top / 2 + (steps - k) * tread, half_width - k * spacing, rise * (k + 1)) for k in range(steps)]


def terrain() -> dict:
    """one patch in each quadrant around the start, flat lanes between: 1-5 cm blocks, three 6 cm steps up and down,
    six 18 cm stairs up and down, and the ice rink"""
    rng = np.random.default_rng(3)
    x, y = PATCHES["blocks"]
    blocks = [(x - 1.8 + 0.4 * i, y - 1.8 + 0.4 * j, 0.2, 0.2, float(rng.uniform(0.01, 0.05))) for i in range(10) for j in range(10)]
    return {"blocks": blocks,
            "steps": flight(*PATCHES["steps"], rise=0.06, steps=3, half_width=2.0, spacing=0.3, tread=0.35, top=1.4),
            "stairs": flight(*PATCHES["stairs"], rise=0.18, steps=6, half_width=1.2, spacing=0.0, tread=0.28, top=1.12),
            "ice": [(*PATCHES["ice"], 1.75, 1.75, 0.008)]}


def build_model(folder: str) -> dict:
    """{file name: bytes} of the MJCF (robot.xml) and its meshes: the get-up robot as Isaac Lab trains it (box
    collisions, no self-collision, torque motors), the floor and the balls"""
    src = re.sub(r"<mujoco>.*?</mujoco>", '<mujoco><compiler balanceinertia="true" discardvisual="false"/></mujoco>',
                 getup_urdf_text(), flags=re.S)
    spec = mujoco.MjSpec.from_string(src)
    for geom in spec.geoms:
        visual = geom.type == mujoco.mjtGeom.mjGEOM_MESH
        geom.contype, geom.conaffinity, geom.group = 0, 0 if visual else 1, 1 if visual else 3
        geom.friction = [1.0, 0.005, 0.0001]
    for mesh in spec.meshes:
        thinned = thin(mesh.file)
        mesh.file = os.path.join(folder, f"{mesh.name}.stl")
        thinned.export(mesh.file)
    spec.option.timestep = 0.02 / SUBSTEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.worldbody.first_body().add_freejoint()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=0, group=2,
                            friction=[1.0, 0.005, 0.0001])
    for kind, boxes in terrain().items():
        for x, y, half_x, half_y, height in boxes:
            ice = kind == "ice"          # priority: its low friction counts, not the larger one of the foot on it
            spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[half_x, half_y, height / 2], pos=[x, y, height / 2],
                                    contype=1, conaffinity=0, group=2, priority=2 if ice else 0, rgba=ICE if ice else GREY,
                                    friction=[0.1 if ice else 1.0, 0.005, 0.0001])
    for name in JOINTS:
        joint = spec.joint(name)
        joint.armature, joint.damping, joint.frictionloss = 0.01, [0.0, 0.0, 0.0], 0.0
        spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    for i in range(BALLS):
        ball = spec.worldbody.add_body(name=f"ball_{i}", pos=[14.0 + 0.6 * i, -14.0, BALL_RADIUS])
        ball.add_freejoint()
        # priority: its soft, barely damped contact (a bouncy ball) also against the floor
        ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_RADIUS, 0, 0], mass=BALL_MASS, contype=1, conaffinity=1,
                      priority=1, solref=[-6000.0, -12.0], rgba=[1.0, 0.15, 0.55, 1.0], group=1)
    spec.compile()
    files = {os.path.basename(p): open(p, "rb").read() for p in glob.glob(os.path.join(folder, "*.stl"))}
    files["robot.xml"] = spec.to_xml().replace(folder + os.sep, "").encode()
    return files


def write_bundle(path: str, arrays: dict, meta: dict):
    """[uint32 header length][JSON header: meta, array name -> dtype, shape, offset][array data, 4-byte aligned]"""
    header, blobs, offset = {"meta": meta, "arrays": {}}, [], 0
    for name, a in arrays.items():
        a = np.ascontiguousarray(a)
        header["arrays"][name] = {"dtype": a.dtype.name, "shape": a.shape, "offset": offset}
        blobs.append(a.tobytes() + b"\0" * (-a.nbytes % 4))
        offset += len(blobs[-1])
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(text)) + text + b"".join(blobs))
    print(f"{path}  {os.path.getsize(path) / 1e6:.1f} MB")


def motors() -> dict:
    """per policy, per joint in JOINTS order: (kp, kd, peak torque, stall torque, no-load speed)"""
    table = {"getup": [], "walk": []}
    for joint in JOINTS:
        group, (_, motor, kp, kd) = next((g, v) for g, v in SIM_MOTOR_GROUPS.items() if any(re.fullmatch(e, joint) for e in v[0]))
        m, kind = MOTORS[motor], joint.rsplit("_", 1)[0]
        getup = (kp, kd, TORQUE_MARGIN * m.peak, TORQUE_MARGIN * m.stall, SPEED_MARGIN * m.no_load)
        stiffer = 3 if group == "waist" else 1           # rigid in the walking model
        walk = (stiffer * kp, stiffer * kd, *getup[2:])
        if kind in LEG_EFFORT:                           # a flat torque cap
            walk = (kp, kd, LEG_EFFORT[kind], 1.0e9, 1.0e9)
        table["getup"].append(getup)
        table["walk"].append(walk)
    return table


def policy_arrays() -> dict:
    arrays = {}
    for name, path in POLICIES.items():
        state = torch.load(os.path.join(REPO, path), map_location="cpu", weights_only=False)["model_state_dict"]
        for i, key in enumerate(sorted((k for k in state if re.fullmatch(r"actor\.\d+\.weight", k)), key=lambda k: int(k.split(".")[1]))):
            arrays[f"{name}.{i}.weight"] = state[key].numpy()
            arrays[f"{name}.{i}.bias"] = state[key.replace("weight", "bias")].numpy()
        if "actor_obs_normalizer._mean" in state:
            arrays[f"{name}.mean"] = state["actor_obs_normalizer._mean"][0].numpy()
            arrays[f"{name}.scale"] = state["actor_obs_normalizer._std"][0].numpy() + 1.0e-2      # rsl_rl's epsilon
    for name, path in FOOT_PREDICTORS.items():                # linear, layer norm, leaky ReLU, twice, then linear
        predictor = torch.jit.load(os.path.join(REPO, path), map_location="cpu")
        for key, value in predictor.named_parameters():
            arrays[key.replace("model.net.", f"foot.{name}.")] = value.detach().numpy()
        arrays[f"foot.{name}.mean"], arrays[f"foot.{name}.scale"] = predictor.in_mean.numpy(), predictor.in_std.numpy()
    return arrays


def rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, xyz = q[..., :1], q[..., 1:]
    t = 2 * np.cross(xyz, v)
    return v - w * t + np.cross(xyz, t)


def table_arrays(motion_dir: str, horizon: int = 75) -> dict:
    """the retrieval planner's table (getup/mdp/recover_command.py), per clip frame: the feature that picks it (joints,
    gravity in the base frame, base height), its contact targets in its own base yaw frame, their flags, its clip's end"""
    files = sorted(glob.glob(os.path.join(motion_dir, "*.npz")))
    if not files:
        raise SystemExit(f"no motion clips in {motion_dir} (see getup/TRAINING_NOTES.md)")
    out = {k: [] for k in ("feature", "target", "flag", "end")}
    frames = 0
    for path in files:
        z = np.load(path)
        order = [list(z["joint_names"]).index(j) for j in JOINTS]
        contact, point, quat = z["contact"], z["contact_pos_w"], z["root_quat_wxyz"]
        length = len(contact)
        soon, onset = np.zeros_like(contact), np.zeros_like(point)
        for body in range(contact.shape[1]):
            starts = np.where(contact[1:, body] & ~contact[:-1, body])[0] + 1
            for t in range(length):
                later = starts[starts > t]
                if len(later) and later[0] - t <= horizon:
                    soon[t, body], onset[t, body] = True, point[later[0], body]
        yaw = np.arctan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        heading = np.stack([np.cos(yaw / 2), 0 * yaw, 0 * yaw, np.sin(yaw / 2)], -1)
        valid = contact | soon
        target = rotate_inverse(heading[:, None], np.where(contact[..., None], point, onset) - z["root_pos"][:, None])
        gravity = rotate_inverse(quat, np.broadcast_to([0.0, 0.0, -1.0], (length, 3)))
        out["feature"].append(np.concatenate([z["dof_pos"][:, order], 2 * gravity, 2 * z["root_pos"][:, 2:3]], -1))
        out["target"].append((target * valid[..., None]).reshape(length, -1))
        out["flag"].append(valid)
        frames += length
        out["end"].append(np.full(length, frames - 1))
    dtypes = {"feature": np.float32, "target": np.float32, "flag": np.uint8, "end": np.int32}
    return {k: np.concatenate(v).astype(dtypes[k]) for k, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--table", action="store_true", help="rebuild the get-up table from the motion clips")
    args = p.parse_args()
    if args.table:
        clips = os.path.join(REPO, "outputs", "fall_recovery", "motions", "lafan1_getups")
        write_bundle(os.path.join(os.path.dirname(__file__), "getup_table.bin"), table_arrays(clips), {"joints": JOINTS})
    out = os.path.join(REPO, "outputs", "web_demo", "site")
    os.makedirs(out, exist_ok=True)
    for name in ("index.html", "app.js", "sim.js", "view.js", "viz.js", "getup_table.bin"):
        shutil.copy(os.path.join(os.path.dirname(__file__), name), out)
    with tempfile.TemporaryDirectory() as folder:
        files = build_model(folder)
    write_bundle(os.path.join(out, "robot.bin"), {k: np.frombuffer(v, np.uint8) for k, v in files.items()}, {})
    x, y, half_x, half_y, _ = terrain()["stairs"][0]          # the lowest step: the staircase's footprint
    meta = {"joints": JOINTS, "legs": LEGS, "default": [STAND.get(j.rsplit("_", 1)[0], 0.0) for j in JOINTS], "substeps": SUBSTEPS,
            "balls": BALLS, "ball_radius": BALL_RADIUS, "motors": motors(), "contacts": CONTACT_GROUPS, "places": PLACES,
            "patches": PATCHES, "stairs": [x - half_x, x + half_x, y - half_y, y + half_y]}
    write_bundle(os.path.join(out, "policies.bin"), policy_arrays(), meta)


if __name__ == "__main__":
    main()
