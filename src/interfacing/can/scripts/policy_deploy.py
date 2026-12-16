#!/usr/bin/env python3
"""Run a flat-ground walking policy live on leg joints: pioneer_humanoid_v1 Flat (48 inputs), or
the Pioneer Flat leg-only / whole-body tasks (50: the same plus a gait clock).

Every 20 ms: measured angles -> observation (the --joints joints real, every other slot at its
default) -> policy.onnx (normaliser included) -> target = default + scale * action, per
joint from policy_meta.yaml -> safety box around the default pose -> LegPose on
/leg/<side>/joint_targets. joint_command's clamp, velocity limit and MIT watchdog all apply, as for
roundtrip.py; nothing here bypasses them or publishes MotorCmd. Issue #626.
Guide: explainers/LEG_POLICY_ONNX_DEPLOY.md.

policy.onnx and policy_meta.yaml come from play.py (humanoid_rl), which writes both to the
checkpoint's exported/ folder::

  play.py --task Isaac-Locomotion-Flat-PioneerHumanoid-Play-v0 --checkpoint <model.pt> --headless
  play.py --task Isaac-Locomotion-Flat-PioneerLegOnly-Play-v0 --checkpoint <model.pt> --headless

policy_meta.yaml holds the observation layout, joint order, per-joint action scale, default joint
positions and the sim PD gains. Nothing here is typed in by hand: change the training config,
re-export.

Run (joint_command container, ROS sourced; joint_command with this side in `legs` and exactly
the --joints joints `active: true` in leg_actuators.yaml)::

  policy_deploy.py --onnx X/policy.onnx --self-test     # no ROS: meta, sizes, layout, timing
  policy_deploy.py --onnx X/policy.onnx --side right --joints knee.pitch --observe --seconds 30
  policy_deploy.py --onnx X/policy.onnx --side right --joints knee.pitch --box 5 --check
  policy_deploy.py --onnx X/policy.onnx --side right --joints knee.pitch --box 5 --seconds 20

--observe is #626's bench step 1 ("Kp = 0, Kd = 0"). joint_command refuses an active MIT joint
with zero gains, so instead nothing is published at all: turn the shaft by hand and check that the
logged observation and targets change sensibly. It needs feedback from the motor without
joint_command commanding it: AK V3 drives (akv3 in mit_profiles.yaml) send it unprompted; AK V2
drives reply to MIT commands only.

Dry run: joint_command on motor_cmd_topic /dry_run/motorCMD, and --motor-cmd-topic
/dry_run/motorCMD here.

Phases: seed (2 s at the measured pose; joint_command's setpoint must match it) -> approach
(cosine, <= 10 deg/s, to the policy's default pose) -> hold 2 s -> policy (--seconds, eased in
and out over --ease s) -> hold 2 s -> retreat to the origin.

Logged in one run folder, same t_s clock: telemetry.csv (sp_raw_deg = sent, sp_deg =
joint_command's setpoint, pos_deg = measured) and policy.csv (obs, action, wanted_<URDF>,
sent_<URDF>, meas_<URDF> deg, fbvel_<URDF> as the drive reports it, infer_ms, fb_age_ms_<URDF> =
feedback age when the observation was built, jc_delay_prev_ms_<URDF> = the previous tick's LegPose
to joint_command's next MotorCmd for that motor).

Stopping: Ctrl-C or tracking error > --max-track-err ramps to the default pose, then to the
origin; a second Ctrl-C stops streaming. Feedback older than --feedback-timeout freezes at the
last sent pose (support the leg, then Ctrl-C).

HARDWARE E-STOP on the 48 V leg supply within reach for every run.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import signal
import sys
import time

import numpy as np
import yaml

# The flat policy's observation (locomotion_env_cfg.py ObservationsCfg, height_scan removed by
# flat_env_cfg.py). policy_meta.yaml must list exactly these terms, or the export is refused.
OBS_LAYOUT = [("base_lin_vel", 3), ("base_ang_vel", 3), ("projected_gravity", 3),
              ("velocity_commands", 3), ("joint_pos", 12), ("joint_vel", 12), ("actions", 12)]
# The Pioneer Flat tasks (config/pioneer/flat_env_cfg.py) append sin, cos of the left leg's phase.
GAIT_CLOCK = ("gait_clock", 2)
GAIT_PERIOD = 1.0  # s, config/pioneer/gait.py PERIOD
# LegPose slot -> URDF joint (whole-body URDF: Hip_A_* is the hip roll link, Hip_R_* the thigh yaw).
SLOT_URDF = {"hip.pitch": "Hip_F", "hip.roll": "Hip_A", "hip.yaw": "Hip_R",
             "knee.pitch": "Knee", "ankle.pitch": "Ankle_P", "ankle.roll": "Ankle_R"}
APPROACH_VEL = 10.0  # deg/s, peak of the approach and retreat ramps
HOLD_S = 2.0
INFER_TARGET_MS = 2.0


def load_meta(path: str) -> dict:
    """policy_meta.yaml from play.py, checked against the flat 48-input layout."""
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist: export it with play.py next to policy.onnx")
    with open(path, encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    terms = [(t["name"], int(t["dim"])) for t in meta["observation"]]
    if terms not in (OBS_LAYOUT, OBS_LAYOUT + [GAIT_CLOCK]):
        sys.exit(f"{path}: observation is {terms}; this script builds the flat policies' "
                 f"{OBS_LAYOUT}, optionally followed by {GAIT_CLOCK}, only")
    scaled = [t["name"] for t in meta["observation"] if t.get("scale") is not None]
    if scaled:
        sys.exit(f"{path}: observation terms {scaled} have a scale; build_obs applies none")
    meta["clock"] = terms[-1] == GAIT_CLOCK
    meta["obs_dim"] = sum(n for _, n in terms)
    # Each term's clip, as the observation manager applies it after computing the term.
    meta["obs_lo"] = np.concatenate([np.full(t["dim"], t["clip"][0] if t.get("clip") else -np.inf)
                                     for t in meta["observation"]])
    meta["obs_hi"] = np.concatenate([np.full(t["dim"], t["clip"][1] if t.get("clip") else np.inf)
                                     for t in meta["observation"]])
    joints = meta["joint_names"]
    want = sorted(f"{b}_{s}" for b in SLOT_URDF.values() for s in "LR")
    if sorted(joints) != want:
        sys.exit(f"{path}: joint_names {joints} are not the 12 leg joints {want}")
    for key in ("action_scale", "default_joint_pos"):
        missing = [j for j in joints if j not in meta[key]]
        if missing:
            sys.exit(f"{path}: {key} has no value for {missing}")
    meta["scale"] = np.array([float(meta["action_scale"][j]) for j in joints])
    meta["default_rad"] = np.array([float(meta["default_joint_pos"][j]) for j in joints])
    meta["obs_names"] = ([f"base_lin_vel_{a}" for a in "xyz"] + [f"base_ang_vel_{a}" for a in "xyz"]
                         + [f"gravity_{a}" for a in "xyz"] + ["cmd_vx", "cmd_vy", "cmd_wz"]
                         + [f"q_rel_{j}" for j in joints] + [f"qd_{j}" for j in joints]
                         + [f"last_action_{j}" for j in joints]
                         + (["clock_sin", "clock_cos"] if meta["clock"] else []))
    return meta


def load_policy(onnx_path: str, obs_dim: int):
    """-> mlp(obs) -> action: numpy (obs_dim,) in, numpy (12,) out, run by onnxruntime."""
    import onnxruntime as ort
    if not os.path.exists(onnx_path):
        sys.exit(f"{onnx_path} does not exist: export it with play.py")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1  # don't steal CPU from the 50 Hz loop
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    if inp.shape[-1] != obs_dim or out.shape[-1] != 12:
        sys.exit(f"{onnx_path} maps {inp.shape} -> {out.shape}; policy_meta.yaml says "
                 f"(.., {obs_dim}) -> (.., 12)")

    def mlp(obs):
        x = np.asarray(obs, dtype=np.float32).reshape(1, obs_dim)  # onnxruntime does not convert dtype
        return sess.run([out.name], {inp.name: x})[0][0].astype(np.float64)

    return mlp


def build_obs(meta, q_rel, qd, last_action, t, cmd):
    """q_rel (rad, from the default), qd (rad/s), last_action (raw): 12 each in meta joint order,
    0 for a joint without a motor. Body still and upright: no base velocity, gravity straight down.
    t: s since the policy started, the sim's episode clock for the gait clock. No normalising:
    policy.onnx does it."""
    parts = [np.zeros(6), [0.0, 0.0, -1.0], cmd, q_rel, qd, last_action]
    if meta["clock"]:
        phase = (t % GAIT_PERIOD) / GAIT_PERIOD
        parts.append([math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)])
    return np.clip(np.concatenate(parts), meta["obs_lo"], meta["obs_hi"])


def to_target_rad(meta, action, i):
    """Joint i's target, exactly as JointPositionAction: default + scale * action, then its clip."""
    t = meta["default_rad"][i] + meta["scale"][i] * action[i]
    clip = (meta.get("action_clip") or {}).get(meta["joint_names"][i])
    return min(max(t, clip[0]), clip[1]) if clip else t


def clip_raw(meta, action):
    """rsl_rl's clip_actions (RslRlVecEnvWrapper), applied before the env saw the action."""
    c = meta.get("raw_action_clip")
    return np.clip(action, -c, c) if c else action


def self_test(onnx_path: str, meta_path: str) -> int:
    """policy_meta.yaml, the .onnx sizes, build_obs against a hand-written layout, inference time."""
    meta = load_meta(meta_path)
    mlp = load_policy(onnx_path, meta["obs_dim"])
    print(f"{meta_path}: task {meta.get('task')}, checkpoint {meta.get('checkpoint')}")
    print(f"{'joint':<11}{'scale':>7}{'default deg':>13}{'sim kp':>8}{'sim kd':>8}")
    for i, j in enumerate(meta["joint_names"]):
        print(f"{j:<11}{meta['scale'][i]:>7.3f}{math.degrees(meta['default_rad'][i]):>+13.2f}"
              f"{(meta.get('stiffness') or {}).get(j, float('nan')):>8.1f}"
              f"{(meta.get('damping') or {}).get(j, float('nan')):>8.2f}")

    ok = True
    for vx in (0.0, 0.3):
        expected = np.zeros(meta["obs_dim"])  # the layout table, by hand: NOT built with build_obs
        expected[8] = -1.0                    # gravity_z
        expected[9] = vx                      # cmd_vx
        if meta["clock"]:
            expected[49] = 1.0                # clock_cos at t = 0
        obs = build_obs(meta, np.zeros(12), np.zeros(12), np.zeros(12), 0.0, np.array([vx, 0.0, 0.0]))
        assert obs.shape == expected.shape, obs.shape
        obs_err = float(np.abs(obs - expected).max())
        action = mlp(obs)
        good = obs_err <= 1e-9 and bool(np.all(np.isfinite(action)))
        ok &= good
        print(f"vx {vx}: max |obs - expected| = {obs_err:.1e}  {'OK' if good else 'MISMATCH'}   "
              f"actions: {np.round(action, 2)}")

    xs = np.random.default_rng(0).normal(size=(1000, meta["obs_dim"]))
    ms = []
    for x in xs:
        t0 = time.perf_counter()
        mlp(x)
        ms.append(1000.0 * (time.perf_counter() - t0))
    med, p99 = float(np.median(ms)), float(np.percentile(ms, 99))
    good = p99 < INFER_TARGET_MS
    ok &= good
    print(f"inference over 1000 obs: median {med:.3f} ms, 99% {p99:.3f} ms "
          f"(target < {INFER_TARGET_MS:g} ms)  {'OK' if good else 'TOO SLOW'}")

    print("\nobservation at vx 0.3:")
    for i, (name, v) in enumerate(zip(meta["obs_names"], obs)):
        print(f"  {i:2d} {name:<22}{v:+.3f}")
    print("\nself-test " + ("passed" if ok else "FAILED"))
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("--onnx", required=True, help="policy.onnx exported by play.py")
    ap.add_argument("--meta", default=None,
                    help="policy_meta.yaml exported by play.py (default: next to --onnx)")
    ap.add_argument("--side", default="right", choices=["left", "right"])
    ap.add_argument("--joints", default="", help="comma-separated LegPose joints, from "
                    f"{', '.join(SLOT_URDF)}: fed into the policy AND driven")
    ap.add_argument("--vx", type=float, default=0.0, help="command, m/s (default 0)")
    ap.add_argument("--vy", type=float, default=0.0, help="command, m/s (default 0)")
    ap.add_argument("--wz", type=float, default=0.0, help="command, rad/s (default 0)")
    ap.add_argument("--box", type=float, default=5.0,
                    help="deg: what is sent stays within default +- box, cut off at each joint's "
                         "limits minus --limit-margin (default 5)")
    ap.add_argument("--seconds", type=float, default=20.0, help="policy run length, s (default 20)")
    ap.add_argument("--ease", type=float, default=3.0,
                    help="s to ease the policy in at the start and out at the end (default 3)")
    ap.add_argument("--max-track-err", type=float, default=8.0,
                    help="measured vs joint_command setpoint, deg: above this the run stops "
                         "and the leg returns (default 8)")
    ap.add_argument("--seed-tolerance", type=float, default=2.0,
                    help="max |setpoint - measured| before moving, deg (default 2)")
    ap.add_argument("--feedback-timeout", type=float, default=0.5,
                    help="s without feedback before freezing (default 0.5)")
    ap.add_argument("--limit-margin", type=float, default=2.0,
                    help="deg kept clear of each joint limit (default 2)")
    ap.add_argument("--label", default="", help="run folder name (default: derived)")
    ap.add_argument("--motor-cmd-topic", default="/interfacing/motorCMD",
                    help="where joint_command publishes MotorCmd; /dry_run/motorCMD for a dry run")
    ap.add_argument("--self-test", action="store_true",
                    help="no ROS: check policy_meta.yaml, the .onnx and build_obs, time inference")
    ap.add_argument("--check", action="store_true",
                    help="preflight against live feedback, publish nothing, exit")
    ap.add_argument("--observe", action="store_true",
                    help="bench step 1: run the policy on live feedback and log it, publish nothing")
    ap.set_defaults(limb="leg", mapping=None, actuators=None)  # for roundtrip.resolve_config
    args = ap.parse_args(argv)
    meta_path = args.meta or os.path.join(os.path.dirname(os.path.abspath(args.onnx)),
                                          "policy_meta.yaml")

    if args.self_test:
        return self_test(args.onnx, meta_path)

    joints = [j.strip() for j in args.joints.split(",") if j.strip()]
    unknown = [j for j in joints if j not in SLOT_URDF]
    if unknown or not joints:
        sys.exit(f"--joints: unknown or none {unknown}; choose from {list(SLOT_URDF)}")
    if args.box <= 0 or args.seconds <= 0 or (not args.observe and
                                              (args.ease < 0 or 2 * args.ease > args.seconds)):
        sys.exit("need --box > 0, --seconds > 0 and 0 <= 2 * --ease <= --seconds")
    meta = load_meta(meta_path)
    mlp = load_policy(args.onnx, meta["obs_dim"])
    sfx = "L" if args.side == "left" else "R"
    urdf = {j: f"{SLOT_URDF[j]}_{sfx}" for j in joints}
    idx = {j: meta["joint_names"].index(urdf[j]) for j in joints}
    cmd = np.array([args.vx, args.vy, args.wz])
    live = not args.observe

    # ROS only from here, so --self-test runs on the host.
    import rclpy
    import joint_config as jc
    from roundtrip import RoundTripNode, Stop, cosine, profile_time, resolve_config
    from telemetry import RunFolder, default_run_root

    class PolicyNode(RoundTripNode):
        """RoundTripNode, plus when joint_command's first MotorCmd follows each LegPose."""

        def __init__(self, *a, watch=()):
            super().__init__(*a)
            self.watch = set(watch)
            self.t_pub = None
            self.first_cmd = {}

        def _on_cmd(self, msg):
            super()._on_cmd(msg)
            m = int(msg.motor_id)
            if self.t_pub is not None and m in self.watch and m not in self.first_cmd:
                self.first_cmd[m] = time.monotonic()

        def publish_pose(self, pose):
            super().publish_pose(pose)
            self.t_pub = time.monotonic()
            self.first_cmd = {}

    mapping, safety_path = resolve_config(args)
    names = jc.LEG_POSE_NAMES
    joint_map = jc.load_joint_map(mapping, args.side, "leg")
    slot_motor = []
    for slot, name in enumerate(names):
        mid = next((m for m, info in joint_map.items() if info["slot"] == slot), None)
        if mid is None:
            sys.exit(f"{args.side} {name} has no can_id in {mapping}")
        slot_motor.append(mid)
    slot = {j: names.index(j) for j in joints}
    motor = {j: slot_motor[slot[j]] for j in joints}
    blocks = {name: jc.joint_safety(safety_path, args.side, name) for name in names}

    refused = []
    active = {name for name in names if blocks[name].get("active")}
    if live and active != set(joints):
        refused.append(f"{safety_path} has {sorted(active) or 'nothing'} active on the "
                       f"{args.side} leg; --joints is {sorted(joints)}. They must be the same "
                       f"(guide B1): an active joint outside --joints would be held at a "
                       f"fixed pose without being watched")
    vel = {}
    for j in joints:
        vmax = float(blocks[j].get("velocity_max") or 0.0)
        if live and vmax <= 0:
            refused.append(f"{j} has no velocity_max in {safety_path}")
        vel[j] = min(APPROACH_VEL, vmax) if vmax > 0 else APPROACH_VEL
    default_deg = {j: math.degrees(meta["default_rad"][idx[j]]) for j in joints}
    limits = {}
    for j in joints:
        info = joint_map[motor[j]]
        lo, hi = (info["lower"], info["upper"]) if info["limit_range"] else (-math.inf, math.inf)
        limits[j] = (lo, hi)
        # The box may run past a limit: what is sent is clamped to the limits minus the margin
        # (and joint_command clamps to the limits again). The default pose itself, where the
        # approach goes, must be inside.
        if live and not lo + args.limit_margin <= default_deg[j] <= hi - args.limit_margin:
            refused.append(f"{j}: default {default_deg[j]:+.2f} is not inside its limits "
                           f"[{lo:g}, {hi:g}] minus the {args.limit_margin:g} deg margin")
    if refused:
        for msg in refused:
            print("REFUSED: " + msg)
        sys.exit("nothing was moved")

    label = args.label or (f"policy-{args.side}-" + "-".join(j.replace(".", "") for j in joints)
                           + f"-vx{args.vx:g}" + ("-observe" if args.observe else f"-box{args.box:g}"))
    run_meta = {
        "tool": "policy_deploy.py", "limb": "leg", "arm_side": args.side,
        "mapping": str(mapping), "actuators": str(safety_path),
        "motor_cmd_topic": args.motor_cmd_topic, "rate_hz": 50.0,
        "frame": "command frame (degrees) for both sp_deg and pos_deg",
        "joints": {str(mid): info["name"] for mid, info in sorted(joint_map.items())},
        "moving": [] if args.observe else sorted(joints), "observe": args.observe,
        "onnx": os.path.abspath(args.onnx), "policy_meta": os.path.abspath(meta_path),
        "policy_task": meta.get("task"), "policy_checkpoint": meta.get("checkpoint"),
        "command": [args.vx, args.vy, args.wz], "box_deg": args.box,
        "seconds": args.seconds, "ease_s": args.ease,
        "default_deg": default_deg,
        "action_scale": {j: float(meta["scale"][idx[j]]) for j in joints},
        "limits": {
            "per_joint_deg": {j: list(limits[j]) for j in joints},
            "velocity_max_dps_per_joint": {j: blocks[j].get("velocity_max") for j in joints},
            "max_track_err_deg": args.max_track_err,
        },
    }
    # No run folder until preflight passes (none at all for --check).
    log = RunFolder(label, "ros", enabled=False)

    stops = {"n": 0}

    def on_signal(signum, _frame):
        stops["n"] += 1
        print("\n[stop] " + ("returning to the origin (Ctrl-C again to stop streaming now)"
                             if stops["n"] == 1 and live else "stopping now"), flush=True)

    rclpy.init()
    node = PolicyNode(joint_map, log, 50.0, [args.side], "leg", args.motor_cmd_topic,
                      watch=motor.values())
    topic = jc.pose_topic("leg", args.side)
    outcome, reason = "completed", None
    policy_file = None
    stats = {"dt": [], "infer": [], "fb_age": [], "jc_delay": []}
    try:
        # --- preflight ---------------------------------------------------------------------
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end and not all(m in node.feedback for m in motor.values()):
            rclpy.spin_once(node, timeout_sec=0.05)
        if live:
            others = [i.node_name for i in node.get_publishers_info_by_topic(topic)
                      if i.node_name != node.get_name()]
            if others:
                raise SystemExit(f"something else is publishing {topic} "
                                 f"({', '.join(sorted(set(others)))}); stop it (teleop, ros2 "
                                 "topic pub) first")
            if not [i for i in node.get_subscriptions_info_by_topic(topic)
                    if i.node_name != node.get_name()]:
                raise SystemExit(f"nobody subscribes to {topic}: start joint_command with "
                                 f"`legs: [\"{args.side}\"]` and the --joints joints active")
        for j in joints:
            m = motor[j]
            if not joint_map[m]["calibrated"]:
                refused.append(f"{j} (motor {m}) is not calibrated (null direction / "
                               f"zero_offset in {mapping})")
            elif m not in node.feedback:
                refused.append(f"no feedback from {j} (motor {m})" + (
                    ": --observe needs a drive that reports without being commanded"
                    if args.observe else ""))
            elif live:
                lo, hi = limits[j]
                pos = node.measured(m)
                if not lo <= pos <= hi:
                    refused.append(f"{j} is at {pos:+.1f}, outside its limits [{lo:g}, {hi:g}]: "
                                   "recalibrate it")
        if refused:
            for msg in refused:
                print("REFUSED: " + msg)
            raise SystemExit("nothing was moved")

        # A silent or uncalibrated slot's value is a placeholder: it is inactive (checked above).
        origin = [node.measured(m) if (m in node.feedback and joint_map[m]["calibrated"])
                  else 0.0 for m in slot_motor]
        default_pose = list(origin)
        for j in joints:
            default_pose[slot[j]] = default_deg[j]
        slot_vel = [vel.get(name, APPROACH_VEL) for name in names]
        t_approach = profile_time(origin, default_pose, slot_vel, 0.5)

        print(f"mapping: {mapping}\nsafety:  {safety_path}\npolicy:  {args.onnx}\n"
              f"meta:    {meta_path} ({meta.get('task')})")
        print(f"{'joint':<12}{'URDF':>9}{'motor':>6}{'scale':>7}{'origin':>9}{'default':>9}"
              f"{'sent range':>18}{'limits':>18}")
        for j in joints:
            lo, hi = limits[j]
            d = default_deg[j]
            rng = (f"[{max(d - args.box, lo + args.limit_margin):+.1f}, "
                   f"{min(d + args.box, hi - args.limit_margin):+.1f}]")
            print(f"{j:<12}{urdf[j]:>9}{motor[j]:>6}{meta['scale'][idx[j]]:>7.3f}"
                  f"{origin[slot[j]]:>+9.2f}{d:>+9.2f}"
                  f"{rng:>18}"
                  f"{f'[{lo:g}, {hi:g}]':>18}")
        print(f"command vx {args.vx:g} m/s, vy {args.vy:g} m/s, wz {args.wz:g} rad/s; "
              + ("OBSERVE: nothing is published" if args.observe else
                 f"approach {t_approach:.1f} s, policy {args.seconds:g} s (ease {args.ease:g} s)"))
        print("\n  HARDWARE E-STOP: physical cutoff on the 48 V leg supply within reach.\n")
        if args.check:
            print("--check: preflight passed; nothing was published.")
            return 0

        # --- the run --------------------------------------------------------------------------
        log = node.log = RunFolder(label=label, source="ros", meta=run_meta,
                                   root=default_run_root("policy"))
        print(log.describe(), flush=True)
        log.note(origin_deg=[round(v, 3) for v in origin], approach_s=round(t_approach, 3))
        policy_file = (log.path / "policy.csv").open("w", newline="", encoding="utf-8")
        policy_csv = csv.writer(policy_file)
        cols = [urdf[j] for j in joints]
        policy_csv.writerow(["t_s", "dt_ms", "infer_ms"] + meta["obs_names"]
                            + [f"action_{n}" for n in meta["joint_names"]]
                            + [f"wanted_{c}" for c in cols] + [f"sent_{c}" for c in cols]
                            + [f"meas_{c}" for c in cols] + [f"fbvel_{c}" for c in cols]
                            + [f"fb_age_ms_{c}" for c in cols]
                            + [f"jc_delay_prev_ms_{c}" for c in cols])
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

        state = {"phase": "seed", "t0": time.monotonic(), "from": list(origin),
                 "to": list(origin), "dur": HOLD_S, "pose": list(origin)}
        pol = {}

        def enter(phase, to, dur):
            state.update(phase=phase, t0=time.monotonic(), dur=dur, to=list(to),
                         **{"from": list(state["pose"])})
            node.phase = phase
            print(f"[{phase}] {dur:.1f} s", flush=True)
            if phase == "policy":
                now = time.monotonic()
                pol.update(t_prev=now, t_start=now, last_action=np.zeros(12), qd=np.zeros(12),
                           q_prev={j: math.radians(node.measured(motor[j])) - meta["default_rad"][idx[j]]
                                   for j in joints})

        def stop(why):
            nonlocal outcome, reason
            if outcome == "completed":
                outcome, reason = "stopped", why
                log.note(outcome=outcome, abort_reason=why)
            print(f"stopping: {why}", flush=True)
            if state["phase"] in ("policy", "hold_end"):
                enter("stop_default", default_pose,
                      profile_time(state["pose"], default_pose, slot_vel, 0.5))
            else:
                enter("retreat", origin, profile_time(state["pose"], origin, slot_vel, 0.5))

        def policy_tick(now, env):
            """One policy step: obs -> action -> wanted / sent (deg), logged. Returns sent."""
            dt = now - pol["t_prev"]
            pol["t_prev"] = now
            jc_delay = {}
            if node.t_pub is not None:
                for j in joints:
                    tc = node.first_cmd.get(motor[j])
                    jc_delay[j] = 1000.0 * (tc - node.t_pub) if tc is not None else None
            q_rel = np.zeros(12)
            fb_age = {}
            for j in joints:
                i = idx[j]
                fb_age[j] = 1000.0 * (now - node.fb_time.get(motor[j], now))
                q = math.radians(node.measured(motor[j])) - meta["default_rad"][i]
                # Differenced, not the drive's velocity: its scale is unverified (telemetry.py)
                # and akv3 servo frames report rotor ERPM. fbvel_* logs the drive's for comparison.
                raw = (q - pol["q_prev"][j]) / dt if dt > 0 else 0.0
                pol["qd"][i] = 0.5 * pol["qd"][i] + 0.5 * raw
                pol["q_prev"][j] = q
                q_rel[i] = q
            obs = build_obs(meta, q_rel, pol["qd"], pol["last_action"], now - pol["t_start"], cmd)
            t0 = time.perf_counter()
            action = clip_raw(meta, mlp(obs))
            infer_ms = 1000.0 * (time.perf_counter() - t0)
            pol["last_action"] = action  # raw (unscaled), as mdp.last_action
            wanted, sent = {}, {}
            for j in joints:
                d = default_deg[j]
                wanted[j] = math.degrees(to_target_rad(meta, action, idx[j]))
                s = d + env * min(max(wanted[j] - d, -args.box), args.box)
                lo, hi = limits[j]
                sent[j] = min(max(s, lo + args.limit_margin), hi - args.limit_margin)
            stats["dt"].append(1000.0 * dt)
            stats["infer"].append(infer_ms)
            stats["fb_age"] += list(fb_age.values())
            stats["jc_delay"] += [v for v in jc_delay.values() if v is not None]

            def opt(v):
                return "" if v is None else f"{v:.2f}"
            policy_csv.writerow([f"{now - log._t0:.4f}", f"{1000.0 * dt:.2f}", f"{infer_ms:.3f}"]
                                + [f"{v:.5f}" for v in obs] + [f"{v:.5f}" for v in action]
                                + [f"{wanted[j]:.4f}" for j in joints]
                                + [f"{sent[j]:.4f}" for j in joints]
                                + [f"{node.measured(motor[j]):.4f}" for j in joints]
                                + [f"{node.feedback[motor[j]].velocity:.4f}" for j in joints]
                                + [f"{fb_age[j]:.2f}" for j in joints]
                                + [opt(jc_delay.get(j)) for j in joints])
            return wanted, sent

        def wait_tick(t_next):
            while True:
                remaining = t_next - time.monotonic()
                if remaining <= 0:
                    return
                rclpy.spin_once(node, timeout_sec=remaining)

        if args.observe:
            enter("policy", default_pose, args.seconds)
            node.phase = "observe"
            t_next = time.monotonic()
            t_print = 0.0
            while stops["n"] == 0:
                now = time.monotonic()
                t = now - state["t0"]
                if t >= args.seconds:
                    break
                stale = [j for j in joints
                         if now - node.fb_time.get(motor[j], 0.0) > args.feedback_timeout]
                if stale:
                    outcome, reason = "aborted", f"feedback lost: {', '.join(stale)}"
                    log.note(outcome=outcome, abort_reason=reason)
                    break
                wanted, sent = policy_tick(now, 1.0)
                if t >= t_print:
                    t_print += 0.5
                    print(f"{t:5.1f} s  " + "  ".join(
                        f"{j}: meas {node.measured(motor[j]):+6.1f} wanted {wanted[j]:+6.1f} "
                        f"(box {sent[j]:+6.1f})" for j in joints), flush=True)
                t_next += 0.02
                wait_tick(t_next)
            raise Stop()

        node.phase = "seed"
        print("[seed] holding the measured pose; joint_command must match it", flush=True)
        t_next = time.monotonic()
        frozen = False
        while True:
            now = time.monotonic()
            stale = [j for j in joints
                     if now - node.fb_time.get(motor[j], 0.0) > args.feedback_timeout]
            if stale and not frozen:
                frozen = True
                outcome, reason = "aborted", f"feedback lost: {', '.join(stale)}"
                log.note(outcome=outcome, abort_reason=reason)
                node.phase = "frozen"
                print(f"\nFEEDBACK LOST from {', '.join(stale)}: holding the last sent pose. "
                      "Support the leg, then Ctrl-C to stop streaming.", flush=True)
            if frozen:
                if stops["n"] >= 1:
                    raise Stop()
                node.publish_pose(state["pose"])
            else:
                if stops["n"] >= 2:
                    raise Stop()
                if stops["n"] >= 1 and state["phase"] not in ("stop_default", "retreat"):
                    stop("stop requested")
                phase = state["phase"]
                elapsed = now - state["t0"]

                if phase == "policy":
                    t = elapsed
                    if args.ease > 0:
                        env = min(cosine(t / args.ease), cosine((args.seconds - t) / args.ease))
                    else:
                        env = 1.0
                    _, sent = policy_tick(now, env)
                    for j in joints:
                        state["pose"][slot[j]] = sent[j]
                else:
                    alpha = elapsed / state["dur"] if state["dur"] > 0 else 1.0
                    s = cosine(alpha)
                    state["pose"] = [a + (b - a) * s for a, b in zip(state["from"], state["to"])]
                node.publish_pose(state["pose"])

                # Tracking: measured vs what joint_command actually commanded.
                if phase != "seed":
                    for j in joints:
                        sp, pos = node.setpoints.get(motor[j]), node.measured(motor[j])
                        if sp is None or pos is None:
                            continue
                        err = abs(pos - sp)
                        if phase != "retreat" and phase != "stop_default" and \
                                err > args.max_track_err:
                            stop(f"{j} tracking error {err:.1f} deg > {args.max_track_err:g}")
                            break
                        if phase in ("retreat", "stop_default") and err > 1.5 * args.max_track_err:
                            frozen = True
                            outcome = "aborted"
                            reason = f"{j} tracking error {err:.1f} deg on the way back"
                            log.note(outcome=outcome, abort_reason=reason)
                            node.phase = "frozen"
                            print(f"\n{reason}: holding here. Support the leg, then Ctrl-C.",
                                  flush=True)
                            break

                if state["phase"] == phase and elapsed >= state["dur"]:
                    if phase == "seed":
                        bad = []
                        for j in joints:
                            sp, pos = node.setpoints.get(motor[j]), node.measured(motor[j])
                            if sp is None:
                                bad.append(f"{j}: joint_command sent no command (inactive? "
                                           "excluded? see its log)")
                            elif abs(sp - pos) > args.seed_tolerance:
                                bad.append(f"{j}: commanded {sp:+.2f} vs measured {pos:+.2f} deg")
                        if bad:
                            outcome, reason = "aborted", "seed check: " + "; ".join(bad)
                            log.note(outcome=outcome, abort_reason=reason)
                            print("REFUSED before any motion: joint_command is not commanding "
                                  "the measured pose:\n  " + "\n  ".join(bad), flush=True)
                            raise Stop()
                        print("  setpoints match the measured pose", flush=True)
                        enter("approach", default_pose, t_approach)
                    elif phase == "approach":
                        enter("hold", default_pose, HOLD_S)
                    elif phase == "hold":
                        enter("policy", default_pose, args.seconds)
                    elif phase == "policy":
                        state["pose"] = list(default_pose)  # the ease-out ends at the default
                        enter("hold_end", default_pose, HOLD_S)
                    elif phase == "hold_end":
                        enter("retreat", origin, t_approach)
                    elif phase == "stop_default":
                        enter("retreat", origin, profile_time(default_pose, origin, slot_vel, 0.5))
                    elif phase == "retreat":
                        break

            t_next += 0.02
            wait_tick(t_next)
    except Stop:
        pass
    finally:
        node.phase = "end"
        if policy_file is not None:
            policy_file.close()
        if stats["dt"]:
            summary = {}
            for key, vals, skip_first in (("tick_dt", stats["dt"], True),
                                          ("infer", stats["infer"], False),
                                          ("feedback_age", stats["fb_age"], False),
                                          ("joint_command_delay", stats["jc_delay"], False)):
                a = np.array(vals[1:] if skip_first and len(vals) > 1 else vals)
                if a.size:
                    summary[key] = {"median_ms": round(float(np.median(a)), 3),
                                    "p99_ms": round(float(np.percentile(a, 99)), 3),
                                    "max_ms": round(float(a.max()), 3), "n": int(a.size)}
            log.note(policy_timing=summary)
            print("\npolicy timing (ms):")
            for key, s in summary.items():
                print(f"  {key:<20} median {s['median_ms']:7.2f}  99% {s['p99_ms']:7.2f}  "
                      f"max {s['max_ms']:7.2f}  (n {s['n']})")
            if "infer" in summary and summary["infer"]["p99_ms"] >= INFER_TARGET_MS:
                print(f"  inference 99% is over the {INFER_TARGET_MS:g} ms target")
        run_dir = log.close(outcome, **({"abort_reason": reason} if reason else {}))
        node.destroy_node()
        rclpy.shutdown()
        if outcome != "completed":
            print(f"outcome: {outcome} -- {reason}")
        if run_dir is not None:
            print(f"Run folder: {run_dir}")
    return 0 if outcome == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())
