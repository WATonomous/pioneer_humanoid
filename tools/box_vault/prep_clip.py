"""Turn one retargeted climb clip (tools/retarget/gmr_pioneer.py) into a tracking reference with its box.

tools/retarget/postprocess.py drops every frame onto the floor, which would erase the climb. This keeps one floor height
for the whole clip, turns it to face +x from the origin, slows the parts the motors can't keep up with, finds the box
from where the feet stand, and labels contacts on the floor and on the box top.

    python tools/box_vault/prep_clip.py outputs/box_vault/motions/retargeted/D.npz outputs/box_vault/motions/ref_D \
        --start 2.1 --end 6.1
Out: OUT_DIR/<clip>_h<cm>.npz per box height (postprocess.py's format) and OUT_DIR/box.json.
LAFAN1 is CC BY-NC-ND: keep the output out of git.
"""
import argparse
import json
import os
import sys

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retarget"))
from postprocess import CONTACT_BODIES, CONTACT_GROUPS, CORNERS, FPS, MODEL, body_lowest, clean_segments  # noqa: E402

# no-load speeds (rad/s) by joint name prefix: getup_urdf.MOTORS through SIM_MOTOR_GROUPS
SPEED = {"Hip_F": 3.67, "Knee": 3.67, "Hip_A": 6.28, "Hip_R": 6.28, "waist": 6.28, "Ankle": 10.26}
USE = 0.7            # share of the no-load speed the reference may ask for (there is no torque left at 1.0)
MAX_SLOW = 3.0
BOX_WIDTH = 1.0
HOLD_S = (0.3, 1.0)  # standing still before and after


def kinematics(m, d, root_pos, quat, q, boxes_of):
    T, G = len(q), len(CONTACT_BODIES)
    low, org = np.zeros((T, G, 3)), np.zeros((T, G, 3))
    ids = {c: [m.body(n).id for n in links] for c, links in CONTACT_GROUPS.items()}
    corners = []
    geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[t], quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        lw = body_lowest(m, d, boxes_of)
        for i, b in enumerate(CONTACT_BODIES):
            low[t, i], org[t, i] = lw[b], d.xpos[ids[b]].mean(0)
        corners.append(np.concatenate([d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
                                       for g in geoms]))
    return low, org, np.array(corners)


def limb_ik(m, d, names, chain, body, target_pos, target_mat=None, iters=60):
    """move ``chain``'s joints (damped least squares) until ``body`` is at target_pos (and, if given, target_mat)"""
    qadr = [m.joint(n).qposadr[0] for n in chain]
    dof = [m.joint(n).dofadr[0] for n in chain]
    lo, hi = np.array([m.joint(n).range for n in chain]).T
    b = m.body(body).id
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        err = target_pos - d.xpos[b]
        mujoco.mj_jacBody(m, d, jp, jr, b)
        J = jp[:, dof]
        if target_mat is not None:
            rot = R.from_matrix(target_mat @ d.xmat[b].reshape(3, 3).T).as_rotvec()
            err, J = np.concatenate([err, 0.3 * rot]), np.concatenate([J, 0.3 * jr[:, dof]])
        if np.linalg.norm(err) < 2e-3:
            break
        step = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(len(err)), err)
        for k, adr in enumerate(qadr):
            d.qpos[adr] = np.clip(d.qpos[adr] + np.clip(step[k], -0.2, 0.2), lo[k], hi[k])


def chain_of(names, side, leg):
    keys = ("Hip_", "Knee", "Ankle") if leg else ("shoulder", "upper_arm", "elbow")
    return [n for n in names if any(k in n for k in keys)
            and (n.endswith(f"_{side.upper()}") or n.startswith(f"{side}_"))]


def lift_hands(m, d, root_pos, quat, q, names, boxes_of, x0, x1, y, width, top):
    """The robot's arms are about 1/3 longer than a scaled human's, so near the box the reference hands hang inside it.
    Where a hand is inside the footprint and below the top, put it on the top."""
    out = q.copy()
    for side in "lr":
        arm = chain_of(names, side, leg=False)
        col = [names.index(n) for n in arm]
        qadr = [m.joint(n).qposadr[0] for n in arm]
        body = f"{side}_hand_H"
        geoms = boxes_of[f"{side}_hand"]
        for _ in range(2):                       # the second pass repairs what the smoothing undid
            base = out[:, col].copy()
            dq, prev = np.zeros((len(q), len(arm))), np.zeros(len(arm))
            for t in range(len(q)):
                d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[t], quat[t], out[t]
                mujoco.mj_kinematics(m, d)
                pts = np.concatenate([d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T
                                      for g in geoms])
                over = (pts[:, 0] > x0) & (pts[:, 0] < x1) & (np.abs(pts[:, 1] - y) < width / 2) & (pts[:, 2] < top)
                if over.any():
                    hand = d.xpos[m.body(body).id].copy()
                    target = hand + [0.0, 0.0, top - pts[over, 2].min() + 0.01]
                    d.qpos[qadr] = base[t] + prev            # from the last frame's solution: keeps the arm continuous
                    limb_ik(m, d, names, arm, body, target)
                    prev = d.qpos[qadr] - base[t]
                    dq[t] = prev
                else:
                    prev = prev * 0.8
            out[:, col] = base + gaussian_filter1d(dq, 4.0, axis=0)
    return out


def warp_height(m, d, root_pos, quat, q, names, boxes_of, x0, x1, y, width, h0, h):
    """the same climb onto a box of height h instead of h0: what rests on the box moves with its top, the floor stays"""
    T = len(q)
    feet = [boxes_of["l_foot"], boxes_of["r_foot"]]
    low = np.zeros((T, 4))
    hands_on = np.zeros(T)
    pos, mats = np.zeros((T, 4, 3)), np.zeros((T, 4, 3, 3))
    bodies = ["l_foot", "r_foot", "l_hand_H", "r_hand_H"]
    groups = [*feet, boxes_of["l_hand"], boxes_of["r_hand"]]
    for t in range(T):
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = root_pos[t], quat[t], q[t]
        mujoco.mj_kinematics(m, d)
        for i, (b, gs) in enumerate(zip(bodies, groups)):
            pts = np.concatenate([d.geom_xpos[g] + (CORNERS * m.geom_size[g]) @ d.geom_xmat[g].reshape(3, 3).T for g in gs])
            low[t, i] = pts[:, 2].min()
            pos[t, i], mats[t, i] = d.xpos[m.body(b).id], d.xmat[m.body(b).id].reshape(3, 3)
        on = [(abs(low[t, i] - h0) < 0.12) and (x0 - 0.1 < pos[t, i, 0] < x1 + 0.1) for i in (2, 3)]
        hands_on[t] = float(any(on))
    stand = np.median(root_pos[:50, 2])
    rise = gaussian_filter1d(np.clip((root_pos[:, 2] - stand) / (root_pos[:, 2].max() - stand), 0, 1), 4.0)
    hand_w = gaussian_filter1d(np.maximum(rise, hands_on), 8.0).clip(0, 1)
    new_root = root_pos.copy()
    new_root[:, 2] += (h - h0) * rise
    out = q.copy()
    for i, (body, side, leg) in enumerate([("l_foot", "l", True), ("r_foot", "r", True),
                                           ("l_hand_H", "l", False), ("r_hand_H", "r", False)]):
        chain = chain_of(names, side, leg)
        col = [names.index(n) for n in chain]
        qadr = [m.joint(n).qposadr[0] for n in chain]
        w = np.clip(low[:, i] / h0, 0, 1) if leg else hand_w
        prev = np.zeros(len(chain))
        dq = np.zeros((T, len(chain)))
        for t in range(T):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = new_root[t], quat[t], q[t]
            d.qpos[qadr] = q[t, col] + prev
            limb_ik(m, d, names, chain, body, pos[t, i] + [0, 0, (h - h0) * w[t]], mats[t, i] if leg else None)
            prev = d.qpos[qadr] - q[t, col]
            dq[t] = prev
        out[:, col] = q[:, col] + gaussian_filter1d(dq, 2.0, axis=0)
    return new_root, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=1e9)
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "X1", "Y", "WIDTH"), help="box footprint, clip frame")
    ap.add_argument("--heights", type=float, nargs="+", help="a clip per box height (default: the clip's own)")
    ap.add_argument("--use", type=float, default=USE, help="share of SPEED (48 V figures); 41/48 = the 41 V no-load speed")
    ap.add_argument("--smooth", type=float, default=3.0, help="smoothing of the time warp, frames; the peak window follows it")
    ap.add_argument("--hold", type=float, nargs=2, default=HOLD_S, metavar=("BEFORE", "AFTER"), help="standing still, s")
    a = ap.parse_args()
    z = np.load(a.clip)
    fps, names = float(z["fps"]), list(z["joint_names"])
    cut = slice(int(a.start * fps), int(min(a.end * fps, len(z["dof_pos"]))))
    root_pos, q = z["root_pos"][cut].copy(), z["dof_pos"][cut].copy()
    rot = R.from_quat(z["root_quat_wxyz"][cut], scalar_first=True)
    m = mujoco.MjModel.from_xml_path(MODEL)
    d = mujoco.MjData(m)
    geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    boxes_of = {c: [g for g in geoms if m.body(m.geom_bodyid[g]).name in links] for c, links in CONTACT_GROUPS.items()}
    feet = [CONTACT_BODIES.index("l_foot"), CONTACT_BODIES.index("r_foot")]

    # one floor height; face +x from the origin
    low, _, _ = kinematics(m, d, root_pos, rot.as_quat(scalar_first=True), q, boxes_of)
    root_pos[:, 2] -= np.percentile(low[:, feet, 2].min(axis=1), 5)
    way = root_pos[-1, :2] - root_pos[0, :2]
    turn = R.from_euler("z", -np.arctan2(way[1], way[0]))
    root_pos[:, :2] -= root_pos[0, :2]
    root_pos = turn.apply(root_pos)
    rot = turn * rot

    # slow down where a joint would need more than USE of its motor's no-load speed
    limit = np.array([a.use * next((v for k, v in SPEED.items() if n.startswith(k)), 1e9) for n in names])
    need = (np.abs(np.diff(q, axis=0)) * fps / limit).max(axis=1).clip(1.0, MAX_SLOW)
    need = gaussian_filter1d(maximum_filter1d(need, 2 * int(round(a.smooth)) + 1), a.smooth)
    t0 = np.arange(len(q)) / fps
    new_t = np.concatenate([[0.0], np.cumsum(need / fps)])     # when each source frame is reached, slowed
    t1 = np.arange(0.0, new_t[-1], 1.0 / FPS)
    src = np.interp(t1, new_t, t0)
    src = np.concatenate([np.zeros(int(a.hold[0] * FPS)), src, np.full(int(a.hold[1] * FPS), t0[-1])])
    rot = Slerp(t0, rot)(src)
    root_pos = np.stack([np.interp(src, t0, root_pos[:, k]) for k in range(3)], 1)
    q = np.stack([np.interp(src, t0, q[:, k]) for k in range(q.shape[1])], 1)
    quat, T = rot.as_quat(scalar_first=True), len(src)

    low, org, corners = kinematics(m, d, root_pos, quat, q, boxes_of)
    # the box: where the feet stand high up
    high = low[:, feet, 2] > 0.7
    pts = low[:, feet][high]
    top = float(np.median(pts[:, 2]))
    x0, x1 = np.percentile(pts[:, 0], [3, 97])
    x0, x1 = float(x0) - 0.08, float(x1) + 0.08
    y = float(np.median(pts[:, 1]))
    width = BOX_WIDTH
    if a.box:
        x0, x1, y, width = a.box
    q = lift_hands(m, d, root_pos, quat, q, names, boxes_of, x0, x1, y, width, top)
    os.makedirs(a.out_dir, exist_ok=True)
    clip = os.path.splitext(os.path.basename(a.clip))[0]
    inside = lambda p, margin: ((p[..., 0] > x0 + margin) & (p[..., 0] < x1 - margin)
                                & (np.abs(p[..., 1] - y) < width / 2 - margin))  # noqa: E731
    heights = sorted(a.heights or [round(top, 2)])
    for h in heights:
        h_root, h_q = warp_height(m, d, root_pos, quat, q, names, boxes_of, x0, x1, y, width, top, h)
        h_q = lift_hands(m, d, h_root, quat, h_q, names, boxes_of, x0, x1, y, width, h)
        low, org, corners = kinematics(m, d, h_root, quat, h_q, boxes_of)
        pen = np.where(inside(corners, 0.03), h - corners[..., 2], 0.0).clip(min=0.0).max(axis=1)
        lin = np.gradient(h_root, 1.0 / FPS, axis=0)
        dq = np.gradient(h_q, 1.0 / FPS, axis=0)
        rv = (rot[2:] * rot[:-2].inv()).as_rotvec() * FPS / 2.0
        ang = np.concatenate([rv[:1], rv, rv[-1:]])
        speed = np.linalg.norm(np.gradient(org, 1.0 / FPS, axis=0), axis=-1)
        support = np.where(inside(low, -0.05) & (low[..., 2] > h - 0.15), h, 0.0)
        on = clean_segments((np.abs(low[..., 2] - support) < 0.05) & (speed < 0.5), 10)
        cpos = low.copy()
        cpos[..., 2] = support
        name = f"{clip}_h{int(round(h * 100)):03d}"
        np.savez_compressed(os.path.join(a.out_dir, f"{name}.npz"), fps=FPS, joint_names=np.array(names),
                            root_pos=h_root, root_quat_wxyz=quat, root_lin_vel_w=lin, root_ang_vel_w=ang,
                            dof_pos=h_q, dof_vel=dq, contact_bodies=np.array(CONTACT_BODIES), contact=on,
                            contact_pos_w=cpos, body_pos_w=org, source=str(z["source"]))
        hands = {b: int(100 * f) for b, f in zip(CONTACT_BODIES, on.mean(0)) if "hand" in b}
        print(f"  {name}: inside the box {100 * (pen > 0.05).mean():.0f}% of frames (worst {pen.max():.2f} m), "
              f"root z max {h_root[:, 2].max():.2f}, p99 knee/hip speed "
              f"{max(np.percentile(np.abs(dq[:, i]), 99) for i, n in enumerate(names) if n.startswith(('Knee', 'Hip_F'))):.1f}, "
              f"hand contact {hands}")
    box = {"center": [round((x0 + x1) / 2, 3), round(y, 3)], "size": [round(x1 - x0, 3), width],
           "heights": [round(h, 3) for h in heights]}
    json.dump(box, open(os.path.join(a.out_dir, "box.json"), "w"))
    print(f"{clip}: {len(t0) / fps:.1f} s -> {T / FPS:.1f} s, slowed up to {need.max():.1f}x; box {box}")


if __name__ == "__main__":
    main()
