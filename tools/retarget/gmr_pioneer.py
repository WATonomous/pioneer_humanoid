"""Retarget LAFAN1 BVH clips onto the fall-recovery Pioneer with GMR (General Motion Retargeting).

GMR is MuJoCo-kinematics IK only (no physics). This registers the Pioneer with GMR at runtime (no GMR patch):
  * the robot model: the same URDF the Isaac config uses (src/pioneer_humanoid/pioneer_humanoid/getup_urdf.py: fist, elbow fix, hips
    unlocked unless --urdf_hip), plus a free joint on its ``base`` root, as an MJCF;
  * a floor limit in the IK (FLOOR) so the robot's collision boxes stay above the floor;
  * the IK config: GMR's G1 LAFAN1 config (bvh_lafan1_to_g1.json), bodies mapped to the Pioneer's, the rotation offsets
    composed with the Pioneer's link frames (every link but ``base`` is rotated Rz(+90 deg) from the G1's convention:
    the URDF has -Y forward), and a scale table measured robot / human in the T-pose of LAFAN1's first frame.

Run with the GMR env (CPU):
    ~/Projects/gmr/env/bin/python tools/retarget/gmr_pioneer.py BVH_DIR OUT_DIR [--urdf_hip] [-j 6]
    ~/Projects/gmr/env/bin/python tools/retarget/gmr_pioneer.py --write_model     # just the MJCF + IK config
Out: one OUT_DIR/<clip>.npz per clip: fps, root_pos (T,3), root_quat_wxyz (T,4) of ``base``, joint_names (J,),
dof_pos (T,J) in MuJoCo joint order. LAFAN1 is CC BY-NC-ND: keep the output out of git.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup_urdf import HIP_HEIGHT, getup_urdf_text  # noqa: E402

OUT_MODEL = os.path.abspath(os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "retarget"))

# G1 body -> Pioneer body (left side; right mirrors). Pioneer: l_thigh is after Hip_F/Hip_A/Hip_R (as the G1's
# hip_yaw link), l_arm_link3 after shoulder pitch/roll (as shoulder_yaw), l_arm_link4 the elbow, l_hand_H the hand
# after both wrist joints (fingers fused in).
BODY_MAP = {
    "pelvis": "base",
    "torso_link": "torso",
    "left_hip_yaw_link": "l_thigh", "right_hip_yaw_link": "r_thigh",
    "left_knee_link": "l_shank_foot", "right_knee_link": "r_shank_foot",
    "left_ankle_roll_link": "l_foot", "right_ankle_roll_link": "r_foot",
    "left_shoulder_yaw_link": "l_arm_link3", "right_shoulder_yaw_link": "r_arm_link3",
    "left_elbow_link": "l_arm_link4", "right_elbow_link": "r_arm_link4",
    "left_wrist_yaw_link": "l_hand_H", "right_wrist_yaw_link": "r_hand_H",
}
# human bone offset from Hips, Pioneer / LAFAN1, both in a T-pose (LAFAN1 frame 0; Pioneer shoulder_roll 90 deg):
# knee 0.420/0.446, ankle 0.818/0.857, shoulder 0.475/0.539, elbow 0.735/0.680, wrist 1.015/0.897; hips height
# 0.848/0.926. (The Pioneer's arms are ~1/3 longer than a proportionally scaled human's.)
SCALE = {"Hips": 0.92, "Spine2": 0.88, "LeftUpLeg": 0.94, "RightUpLeg": 0.94, "LeftLeg": 0.94, "RightLeg": 0.94,
         "LeftFootMod": 0.955, "RightFootMod": 0.955, "LeftArm": 0.88, "RightArm": 0.88,
         "LeftForeArm": 1.08, "RightForeArm": 1.08, "LeftHand": 1.13, "RightHand": 1.13}
# GMR's IK only matches link targets: it knows nothing of the robot's volume or the floor, and the Pioneer is thicker
# than a scaled human (its torso box reaches ~15 cm behind the spine joints a human lies on) with ~1/3 longer arms, so
# lying frames sank 3-16 cm (median) and up to ~70 cm (arms). FloorLimit, an extra IK limit between every collision box
# and the floor, keeps them above it (-0.1 cm median, -2 cm worst). (mink's own collision limit does not constrain
# anything at GMR's solver step: see FloorLimit.) The IK also starts standing (retarget_file), not under the floor.
FLOOR = dict(gain=0.85, detect=0.10, max_push=0.02)
EXTRA_ITERS = 5      # see retarget_frame

# At zero pose the G1's elbows are bent 90 deg (forearm forward) while the Pioneer's arms hang straight: both have
# identity link frames there, so the G1's forearm/hand offsets mean "forearm forward", which the Pioneer reaches at
# elbow -90 deg (- flexes forward). Those links' offsets get that elbow rotation too.
FOREARM_LINKS = {"l_arm_link4", "r_arm_link4", "l_hand_H", "r_hand_H"}
NO_POSITION = {"l_thigh", "r_thigh", "torso"}   # their body origins sit off the human joint they follow: orientation only


def model_xml(unlock_hip: bool) -> str:
    text = getup_urdf_text(2.0, unlock_hip)                       # efforts don't matter for IK
    if "<mujoco>" not in text:                                    # (the asset's URDF carries one: visuals kept)
        text = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler discardvisual="false" balanceinertia="true"/></mujoco>', text, count=1)
    text = text.replace("</robot>", '  <link name="world_anchor"/>\n  <joint name="root" type="floating"><parent link="world_anchor"/>'
                        '<child link="base"/></joint>\n</robot>')
    import mujoco
    spec = mujoco.MjSpec.from_string(text)
    # only the robot's collision boxes against the floor (for the IK's floor limit, see FLOOR): contype 1 / conaffinity 0
    # on the boxes, 0 / 1 on the floor, so boxes never pair with each other (they're coarse: they'd fight the IK)
    for g in spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.contype = g.conaffinity = 0
        else:
            g.contype, g.conaffinity, g.group = 1, 0, 3
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.05], rgba=[0.5, 0.5, 0.5, 1],
                            contype=0, conaffinity=1)
    spec.compile()
    os.makedirs(OUT_MODEL, exist_ok=True)
    path = os.path.join(OUT_MODEL, f"pioneer_gmr{'' if unlock_hip else '_urdfhip'}.xml")
    open(path, "w").write(spec.to_xml())
    return path


def ik_config(gmr_root: str) -> str:
    from scipy.spatial.transform import Rotation as R
    g1 = json.load(open(os.path.join(gmr_root, "general_motion_retargeting", "ik_configs", "bvh_lafan1_to_g1.json")))
    rz90 = R.from_euler("z", 90, degrees=True)
    cfg = {k: v for k, v in g1.items() if not k.startswith("ik_match_table")}
    cfg.update(robot_root_name="base", human_height_assumption=1.75, human_scale_table=SCALE)
    for table in ("ik_match_table1", "ik_match_table2"):
        cfg[table] = {}
        for g1_body, (bone, wpos, wrot, pos_off, rot_off) in g1[table].items():
            body = BODY_MAP[g1_body]
            q = R.from_quat(rot_off, scalar_first=True)
            if body != "base":                                     # Pioneer links: Rz(+90) from the G1 convention
                q = q * rz90
            if body in FOREARM_LINKS:                               # G1 zero = forearm forward, Pioneer's = down
                q = q * R.from_euler("x", -90, degrees=True)        # (the Pioneer's elbow axis is the URDF's x)
            cfg[table][body] = [bone, 0 if body in NO_POSITION else wpos, wrot, pos_off,
                                [round(float(c), 8) for c in q.as_quat(scalar_first=True)]]
    os.makedirs(OUT_MODEL, exist_ok=True)
    path = os.path.join(OUT_MODEL, "bvh_lafan1_to_pioneer.json")
    json.dump(cfg, open(path, "w"), indent=1)
    return path


def register(unlock_hip: bool, write: bool = True):
    """Point GMR's dicts at the Pioneer's model and IK config (writing them first unless ``write`` is False)."""
    import general_motion_retargeting as gmr_pkg
    import general_motion_retargeting.params as P
    gmr_root = os.path.abspath(os.path.join(os.path.dirname(gmr_pkg.__file__), ".."))
    xml = model_xml(unlock_hip) if write else os.path.join(OUT_MODEL, f"pioneer_gmr{'' if unlock_hip else '_urdfhip'}.xml")
    cfg = ik_config(gmr_root) if write else os.path.join(OUT_MODEL, "bvh_lafan1_to_pioneer.json")
    P.ROBOT_XML_DICT["pioneer"] = xml
    P.IK_CONFIG_DICT["bvh_lafan1"]["pioneer"] = cfg
    P.ROBOT_BASE_DICT["pioneer"] = "base"
    P.VIEWER_CAM_DISTANCE_DICT["pioneer"] = 3.0


class FloorLimit:
    """Keeps every collision box above the (flat) floor in GMR's IK. mink's QP variable is the displacement dq of one
    solver step, not a velocity; mink's own CollisionAvoidanceLimit bounds it by gain * dist / dt, which at GMR's
    dt = 2 ms lets a box approach by ~425x its distance in one step (no constraint at all), and once a box is through it
    only forbids going deeper. Here, per box within ``detect`` of the floor, on its witness point (the box's point
    nearest the floor, so the row is that point's vertical Jacobian):
        rise >= -gain * dist                 (above the floor: approach by at most gain * dist)
        rise >= min(gain * depth, max_push)  (through it: come back up)"""

    def __init__(self, model, boxes, floor="floor", gain=0.85, detect=0.10, max_push=0.02):
        import mujoco
        self.mujoco, self.model, self.boxes = mujoco, model, list(boxes)
        self.floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, floor)
        self.gain, self.detect, self.max_push = gain, detect, max_push

    def compute_qp_inequalities(self, configuration, dt):
        import mink
        mj, model, data = self.mujoco, self.model, configuration.data
        fromto, jacp = np.zeros(6), np.zeros((3, model.nv))
        G, h = [], []
        for box in self.boxes:
            dist = mj.mj_geomDistance(model, data, box, self.floor, self.detect, fromto)
            if dist >= self.detect - 1e-9:
                continue
            mj.mj_jac(model, data, jacp, None, fromto[0:3], model.geom_bodyid[box])   # fromto[0:3]: on the box
            G.append(-jacp[2].copy())                                                  # G dq = -rise
            h.append(self.gain * dist if dist >= 0 else -min(self.gain * -dist, self.max_push))
        if not G:
            return mink.Constraint()
        return mink.Constraint(G=np.array(G), h=np.array(h))


def floor_limit(m, boxes):
    return FloorLimit(m, boxes, **FLOOR)


def retarget_frame(rt, frame):
    """GMR's solve, then EXTRA_ITERS more steps of its second task table with the floor limit. GMR stops iterating as
    soon as the tracking error stops improving, often after one step; the floor limit is linearized at the current
    pose, so one big step (a fall, a roll) can swing a different box corner through the floor. More steps re-linearize."""
    qpos = rt.retarget(frame)
    if FLOOR and EXTRA_ITERS:
        import mink
        dt = rt.configuration.model.opt.timestep
        for _ in range(EXTRA_ITERS):
            vel = mink.solve_ik(rt.configuration, rt.tasks2, dt, rt.solver, rt.damping, limits=rt.ik_limits)
            rt.configuration.integrate_inplace(vel, dt)
        qpos = rt.configuration.data.qpos.copy()
    return qpos


def retarget_file(job):
    bvh, out_dir, unlock_hip = job
    register(unlock_hip, write=False)                          # (main wrote them once)
    import mujoco
    from general_motion_retargeting import GeneralMotionRetargeting
    from general_motion_retargeting.utils.lafan1 import load_bvh_file
    frames, height = load_bvh_file(bvh, format="lafan1")
    rt = GeneralMotionRetargeting(src_human="bvh_lafan1", tgt_robot="pioneer", actual_human_height=height, verbose=False)
    m = rt.model
    # start the IK standing, not at MuJoCo's default (root at z = 0: legs ~85 cm under the floor, which a floor limit
    # can then never get out of)
    q0 = rt.configuration.q.copy()
    q0[2] = HIP_HEIGHT + 0.01
    rt.configuration.update(q0)
    if FLOOR:
        boxes = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        rt.ik_limits.append(floor_limit(m, boxes))
    names = [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
    q = np.array([retarget_frame(rt, f) for f in frames])
    clip = os.path.splitext(os.path.basename(bvh))[0]
    path = os.path.join(out_dir, f"{clip}.npz")
    np.savez_compressed(path, fps=30.0, root_pos=q[:, 0:3], root_quat_wxyz=q[:, 3:7], dof_pos=q[:, 7:],
                        joint_names=np.array(names), human_height=height, source=os.path.basename(bvh))
    return f"{clip}: {len(frames)} frames, {q.shape[1] - 7} joints -> {path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bvh_dir", nargs="?")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--urdf_hip", action="store_true", help="the URDF's hip ranges (default: unlocked, getup_urdf.HIP_UNLOCKED)")
    ap.add_argument("--write_model", action="store_true")
    ap.add_argument("-j", type=int, default=6)
    a = ap.parse_args()
    if a.write_model or not a.bvh_dir:
        register(not a.urdf_hip)
        import general_motion_retargeting.params as P
        print(P.ROBOT_XML_DICT["pioneer"], P.IK_CONFIG_DICT["bvh_lafan1"]["pioneer"], sep="\n")
        return
    os.makedirs(a.out_dir, exist_ok=True)
    register(not a.urdf_hip)
    jobs = [(os.path.join(a.bvh_dir, f), a.out_dir, not a.urdf_hip) for f in sorted(os.listdir(a.bvh_dir)) if f.endswith(".bvh")]
    with ProcessPoolExecutor(max_workers=a.j) as ex:
        for line in ex.map(retarget_file, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
