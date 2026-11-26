"""Phase 0 of fall recovery: can the Pioneer physically hold the poses a get-up passes through, and with how much torque?

One env per test, all in one Isaac scene, one torque/hip condition per run:
  * static holds: each key pose is dropped onto the floor with its joints servoed (stiff PD, torque capped at
    effort_scale x the URDF limit), settled, then held. Reported over the last 1.5 s: did it stay put (base drift / tilt
    change), worst joint sag, the joints' peak torque as a multiple of the URDF limit (needs x...), floor-contact links.
  * sequences: open-loop slow keyframe playback of whole get-ups; reports the base height / uprightness at the end.
    An open-loop failure is not proof of infeasibility (no balance feedback), a success is evidence it's possible.

With --effort_scale 10 nothing saturates, so "needs x" is the demand of that pose as PhysX distributes the contact forces
(not the minimum over all force distributions). Run once per condition:

    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/phase0_feasibility.py --headless --effort_scale 10
    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/phase0_feasibility.py --headless --effort_scale 2
    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/phase0_feasibility.py --headless --effort_scale 2 --urdf_hip
    /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/phase0_feasibility.py --headless --effort_scale 1 --urdf_hip
Drop --headless to watch. Results also go to outputs/fall_recovery/phase0/<condition>.json.
"""
import argparse
import json
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--effort_scale", type=float, default=2.0)
parser.add_argument("--urdf_hip", action="store_true", help="the URDF's hip ranges (default: unlocked)")
parser.add_argument("--only", default="", help="comma-separated test names")
parser.add_argument("--linger", action="store_true", help="keep the window open after the run")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import ArticulationCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab.sensors import ContactSensorCfg  # noqa: E402
from isaaclab.terrains import TerrainImporterCfg  # noqa: E402
from isaaclab.utils import configclass  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src", "pioneer_humanoid"))
from pioneer_humanoid.getup import GROUPS, effort_cap, getup_cfg  # noqa: E402

DT, DECIM = 0.005, 1
D = math.radians


# ---- poses -----------------------------------------------------------------------------------------------------------
# keys: leg joints without side ("Hip_F") or with ("Hip_F_L"); arm joints without side ("shoulder_pitch") or with
# ("l_shoulder_pitch"); waist/neck as named. Values in degrees. Signs: Hip_F + thigh forward, Knee - flex,
# Ankle_P + toes down, shoulder_pitch - arm forward, shoulder_roll + out, elbow - flex.
def pose(**deg):
    out = {}
    for k, v in deg.items():
        if k in ("Hip_F", "Hip_A", "Hip_R", "Knee", "Ankle_P", "Ankle_R"):
            out[f"{k}_L"] = out[f"{k}_R"] = D(v)
        elif k in ("shoulder_pitch", "shoulder_roll", "upper_arm_yaw", "elbow", "forearm_roll", "wrist_dev", "wrist_flex"):
            out[f"l_{k}"] = out[f"r_{k}"] = D(v)
        else:
            out[k] = D(v)
    return out


def q_pitch(deg):  # (w, x, y, z): about world Y; +90 = face down (chest to the floor), -90 = face up
    return (math.cos(D(deg) / 2), 0.0, math.sin(D(deg) / 2), 0.0)


STAND = pose(Hip_F=15, Knee=-30, Ankle_P=-15)
PRONE = pose()
PUSH_SET = pose(shoulder_pitch=30, elbow=-110)                                   # prone, hands beside the chest
KNEE_PLANK = pose(shoulder_pitch=-75, Hip_F=20, Knee=-90, Ankle_P=40)           # arms straight, knees down
ALL_FOURS = pose(shoulder_pitch=-90, Hip_F=90, Knee=-100, Ankle_P=40)
L_FOOT_FWD = {**ALL_FOURS, **pose(Hip_F_L=120, Knee_L=-130, Ankle_P_L=-25)}      # left foot planted under the chest
HALF_KNEEL = pose(Hip_F_L=90, Knee_L=-90, Ankle_P_L=0, Hip_F_R=0, Knee_R=-90, Ankle_P_R=45)
LUNGE_MID = pose(Hip_F_L=60, Knee_L=-85, Ankle_P_L=-25, Hip_F_R=-15, Knee_R=-50, Ankle_P_R=30)

HOLDS = {
    # name: (joints, root quat, drop height)
    "stand_crouch": (STAND, (1, 0, 0, 0), 0.86),
    "prone_forearms": (pose(shoulder_pitch=-90, elbow=-90), q_pitch(90), 0.45),
    "knee_pushup_top": (KNEE_PLANK, q_pitch(70), 0.75),
    "full_pushup_top": (pose(shoulder_pitch=-75, Ankle_P=40), q_pitch(75), 0.75),
    "all_fours": (ALL_FOURS, q_pitch(90), 0.75),
    "all_fours_L_foot_fwd": (L_FOOT_FWD, q_pitch(90), 0.75),
    "tall_kneel": (pose(Knee=-90, Ankle_P=45), (1, 0, 0, 0), 0.55),
    "half_kneel": (HALF_KNEEL, (1, 0, 0, 0), 0.55),
    "lunge_mid": (LUNGE_MID, (1, 0, 0, 0), 0.72),
    "squat_hip90": (pose(Hip_F=90, Knee=-115, Ankle_P=-30, shoulder_pitch=-90), (1, 0, 0, 0), 0.45),
    "squat_hip130": (pose(Hip_F=130, Knee=-140, Ankle_P=-30, shoulder_pitch=-90), (1, 0, 0, 0), 0.40),
    "long_sit": (pose(Hip_F=90), (1, 0, 0, 0), 0.30),
    "sit_hands_behind": (pose(Hip_F=100, Knee=-90, shoulder_pitch=35), (1, 0, 0, 0), 0.40),
}

# sequences: (start root quat, drop height, [(joints, seconds to reach), ...]); each ends holding the last pose 2 s
SEQUENCES = {
    "seq_prone_to_stand": (q_pitch(90), 0.35, [
        (PRONE, 0.5), (PUSH_SET, 1.5), (pose(shoulder_pitch=-75, Ankle_P=40), 2.0), (KNEE_PLANK, 2.0),
        (ALL_FOURS, 2.0), (L_FOOT_FWD, 2.0), ({**L_FOOT_FWD, **pose(shoulder_pitch=0, elbow=0)}, 2.0),
        (HALF_KNEEL, 2.0), (LUNGE_MID, 2.0), (STAND, 2.5)]),
    "seq_supine_situp": (q_pitch(-90), 0.35, [
        (pose(), 0.5), (pose(shoulder_pitch=60, elbow=-30), 1.5), (pose(shoulder_pitch=60, elbow=0, Hip_F=45), 2.0),
        (pose(shoulder_pitch=30, Hip_F=90), 2.0), (pose(Hip_F=100, Knee=-90, shoulder_pitch=35), 2.0)]),
}

SETTLE_S, HOLD_S, MEASURE_S = 1.5, 3.0, 1.5


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane",
                                 physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0))
    robot: ArticulationCfg = None
    contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=1)


def main():
    tests = {**{k: ("hold", v) for k, v in HOLDS.items()}, **{k: ("seq", v) for k, v in SEQUENCES.items()}}
    if args.only:
        tests = {k: v for k, v in tests.items() if k in args.only.split(",")}
    names = list(tests)
    n = len(names)
    cond = f"e{args.effort_scale:g}_{'urdfhip' if args.urdf_hip else 'hipfree'}"

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device=args.device))
    scfg = SceneCfg(num_envs=n, env_spacing=3.0)
    scfg.robot = getup_cfg(effort_scale=args.effort_scale, unlock_hip=not args.urdf_hip).replace(prim_path="{ENV_REGEX_NS}/Robot")
    scene = InteractiveScene(scfg)
    sim_utils.DomeLightCfg(intensity=2500.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2500.0))
    sim.reset()
    robot, contact = scene["robot"], scene["contact"]
    jn, bn = robot.joint_names, robot.body_names
    J, dev = len(jn), sim.device
    lim = robot.data.joint_pos_limits[0]
    # URDF (x1) effort per joint, to express torque as a multiple of it
    urdf_eff = torch.zeros(J, device=dev)
    cap = torch.zeros(J, device=dev)          # this run's actual torque limit per joint
    import re
    for group, (exprs, e) in GROUPS.items():
        for i, nm in enumerate(jn):
            if any(re.fullmatch(x, nm) for x in exprs):
                urdf_eff[i] = e
                cap[i] = effort_cap(group, args.effort_scale)
    print(f"[phase0] {cond}: {n} tests, {J} joints, bodies {len(bn)}", flush=True)
    if not args.headless:
        sim.set_camera_view(eye=(9.0, -9.0, 6.0), target=(scene.env_origins[:, 0].mean().item(), scene.env_origins[:, 1].mean().item(), 0.4))

    def vec(joints):
        t = torch.zeros(J, device=dev)
        for k, v in joints.items():
            t[jn.index(k)] = v
        return t

    clipped = {}
    def clip(nm, t):
        c = torch.minimum(torch.maximum(t, lim[:, 0]), lim[:, 1])
        bad = [(jn[i], round(math.degrees(t[i].item())), round(math.degrees(c[i].item())))
               for i in range(J) if abs(c[i] - t[i]) > 1e-4]
        if bad:
            clipped.setdefault(nm, bad)
        return c

    # per-env schedule: list of (t_end, q_from, q_to) + start state
    start_q = torch.zeros(n, J, device=dev)
    root = robot.data.default_root_state.clone()
    sched, total = [], 0.0
    for e, nm in enumerate(names):
        kind, spec = tests[nm]
        if kind == "hold":
            joints, quat, h = spec
            q = clip(nm, vec(joints))
            start_q[e] = q
            sched.append([(SETTLE_S + HOLD_S, q, q)])
            dur = SETTLE_S + HOLD_S
        else:
            quat, h, frames = spec
            q0 = clip(nm, vec(frames[0][0]))
            start_q[e] = q0
            segs, t, prev = [], SETTLE_S, q0
            segs.append((t, q0, q0))
            for joints, secs in frames[1:]:
                q = clip(nm, vec(joints))
                t += secs
                segs.append((t, prev, q))
                prev = q
            segs.append((t + 2.0, prev, prev))
            sched.append(segs)
            dur = t + 2.0
        total = max(total, dur)
        root[e, 0:3] = scene.env_origins[e] + torch.tensor([0, 0, h], device=dev)
        root[e, 3:7] = torch.tensor(quat, dtype=torch.float, device=dev)
    root[:, 7:] = 0
    scene.reset()
    robot.write_root_state_to_sim(root)
    robot.write_joint_state_to_sim(start_q, torch.zeros_like(start_q))

    steps = int(total / DT)
    measure_from = {e: (SETTLE_S + HOLD_S - MEASURE_S) if tests[nm][0] == "hold" else sched[e][-1][0] - MEASURE_S
                    for e, nm in enumerate(names)}
    end_t = torch.tensor([sched[e][-1][0] for e in range(n)], device=dev)
    peak_tau = torch.zeros(n, J, device=dev)
    peak_sag = torch.zeros(n, J, device=dev)
    ref_pos, ref_up = [None] * n, [None] * n
    final = {}
    for s in range(steps):
        t = s * DT
        tgt = torch.zeros(n, J, device=dev)
        for e in range(n):
            t0 = 0.0
            for t_end, qa, qb in sched[e]:
                if t <= t_end:
                    u = min(max((t - t0) / max(t_end - t0, 1e-6), 0.0), 1.0)
                    tgt[e] = qa + (qb - qa) * (0.5 - 0.5 * math.cos(math.pi * u))
                    break
                t0 = t_end
            else:
                tgt[e] = sched[e][-1][2]
        robot.set_joint_position_target(tgt)
        scene.write_data_to_sim()
        sim.step(render=not args.headless)
        scene.update(DT)
        for e in range(n):
            if t >= measure_from[e] and t <= end_t[e].item():
                if ref_pos[e] is None:
                    ref_pos[e] = robot.data.root_pos_w[e].clone()
                    ref_up[e] = robot.data.projected_gravity_b[e].clone()
                peak_tau[e] = torch.maximum(peak_tau[e], robot.data.applied_torque[e].abs())
                peak_sag[e] = torch.maximum(peak_sag[e], (robot.data.joint_pos[e] - tgt[e]).abs())
            if e not in final and t >= end_t[e].item() - 1.5 * DT:
                f = contact.data.net_forces_w[e].norm(dim=-1)
                final[e] = dict(
                    base_z=robot.data.root_pos_w[e, 2].item(),
                    upright=-robot.data.projected_gravity_b[e, 2].item(),
                    drift=(robot.data.root_pos_w[e] - ref_pos[e]).norm().item(),
                    tilt_change=math.degrees(math.acos(max(-1.0, min(1.0, torch.dot(ref_up[e], robot.data.projected_gravity_b[e]).item())))),
                    contacts=sorted(contact.body_names[b] for b in range(len(contact.body_names)) if f[b] > 10.0),
                )
        if not app.is_running():
            break

    ratio = peak_tau / urdf_eff.clamp(min=1e-6)
    rows = {}
    print(f"\n[phase0] ===== {cond} (torque cap = {args.effort_scale:g} x URDF) =====", flush=True)
    for e, nm in enumerate(names):
        fin = final.get(e, {})
        top = torch.argsort(ratio[e], descending=True)[:4].tolist()
        sat = [jn[i] for i in range(J) if peak_tau[e, i] >= 0.97 * cap[i]]
        sag_i = int(torch.argmax(peak_sag[e]))
        if tests[nm][0] == "hold":
            ok = fin.get("drift", 9) < 0.03 and fin.get("tilt_change", 99) < 3 and peak_sag[e].max().item() < D(5)
        else:
            ok = fin.get("base_z", 0) > 0.65 and fin.get("upright", 0) > 0.9 if nm != "seq_supine_situp" else fin.get("upright", 0) > 0.7
        rows[nm] = dict(ok=bool(ok), needs_x=round(ratio[e].max().item(), 2),
                        top=[(jn[i], round(ratio[e, i].item(), 2)) for i in top], saturated=sat,
                        worst_sag=(jn[sag_i], round(math.degrees(peak_sag[e, sag_i].item()), 1)),
                        clipped=clipped.get(nm, []), **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in fin.items()})
        r = rows[nm]
        print(f"[phase0] {nm:22s} {'OK  ' if ok else 'FAIL'} needs x{r['needs_x']:<5} "
              f"top {', '.join(f'{a} x{b}' for a, b in r['top'][:3])}", flush=True)
        print(f"[phase0] {'':22s}      base z {r.get('base_z', float('nan')):.2f} upright {r.get('upright', float('nan')):+.2f} "
              f"drift {r.get('drift', float('nan')):.3f} m tilt {r.get('tilt_change', float('nan')):.1f} deg  "
              f"sag {r['worst_sag'][0]} {r['worst_sag'][1]} deg  sat {r['saturated'] or '-'}", flush=True)
        print(f"[phase0] {'':22s}      contacts {r.get('contacts')}" + (f"  CLIPPED {r['clipped']}" if r['clipped'] else ""), flush=True)
    out = os.path.join(HERE, "..", "..", "outputs", "fall_recovery", "phase0")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{cond}.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"[phase0] wrote {os.path.relpath(os.path.join(out, cond + '.json'))}", flush=True)
    while args.linger and app.is_running():
        sim.step()


if __name__ == "__main__":
    main()
    app.close()
