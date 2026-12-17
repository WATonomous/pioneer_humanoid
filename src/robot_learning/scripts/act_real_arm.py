#!/usr/bin/env python3
"""Run a trained ACT pick-and-place policy on the real right arm, through joint_command.

Trained on datasets/pioneer_8dof_right_arm_pick_place/real_merged (explainers/REAL_ARM_TELEOP_DATA_COLLECTION.md):
8 values (7 right-arm joints in rad + gripper closure 0..1) and the wrist_right image, 640x480, at 25 fps.
In that dataset observation.state IS the command (the teleop's ArmPose), so this feeds the policy its own last
command as state, never the measured angles. Every 40 ms: newest wrist image + last command -> policy -> next
command -> ArmPose on /arm/right/joint_targets. joint_command's clamp, rate limit and MIT watchdog stay in the
loop; nothing here publishes MotorCmd.

Ways to run it (simulation_mj container, from an interactive shell so ROS and common_msgs are sourced):

  act_real_arm.py --policy P --replay 0     no ROS: run the policy on recorded episode 0 and compare its actions
                                            with the recorded ones (checks units, image format, the checkpoint)
  act_real_arm.py --policy P                dry run: reads feedback and the camera, prints what the policy would
                                            command, never creates a publisher. Hold the arm at the start pose
                                            with the leader teleop while it runs
  act_real_arm.py --policy P --live         drives the arm: launches joint_command and stops it on exit
  act_real_arm.py --policy P --live --man   drives the arm through the joint_command you started yourself; never
                                            starts or stops it (as the Quest teleop's --man)

--live, in order:
  1. Launches joint_command in its container (--man: waits for yours). Refused if anything else publishes on
     /arm/right/joint_targets (stop the leader teleop first), or, without --man, if a joint_command or anything
     else is already commanding the motors. Start with the arm hanging.
  2. After Enter, APPROACH: every joint ramps in a straight line from where it is to the START POSE (the mean
     first frame of the dataset's episodes), all arriving together at --approach-rate deg/s; the gripper opens.
     Nothing checks for the table on the way: watch it.
  3. READY once every joint is within --start-tol deg of the start pose. Place the object, then Enter.
  4. POLICY for at most --seconds (default: the longest recorded episode). Each joint's command moves at most
     --max-speed deg/s, the gripper at most GRIP_RATE per s; commands are clamped to the calibrated limits.
     Ends early on Enter, Ctrl-C, tracking error > --max-track-err on an arm joint, or a camera image older
     than IMAGE_MAX_AGE_S.
  5. HOLD at the last command. "start" + Enter ramps back to the start pose (gripper opens) for another try;
     "release" + Enter lets go: the joint_command this launched is stopped (it damps the motors for 2 s, then the
     arm goes limp); with --man, yours holds the last command for its timeout (10 s), then the arm sinks.
Ctrl-C while moving holds; Ctrl-C while holding releases. Stale feedback from any motor (joint_command has most
likely halted) stops publishing at once.

Logged per run: outputs/act_real_arm/<time>/log.csv (sent and measured, deg; gripper 0..1; inference time;
image age).

HARDWARE E-STOP on the 48 V supply within reach for every --live run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
# real_arm (joint_command restart, ArmPose), joint_config (calibration), pioneer_humanoid (URDF limits) and the
# recorder's image conversion.
for _path in ("teleop/pioneer_leader_arm_teleop", "interfacing/can/scripts", "pioneer_humanoid", "robot_learning"):
    sys.path.insert(0, str(_REPO / "src" / _path))

SIDE = "right"
FPS = 25                      # the dataset's rate: one policy action per recorded frame
IMAGE_KEY = "observation.images.wrist_right"
IMAGE_HW = (480, 640)
CAMERA_TOPIC = "/wrist_cam/image_rect"
JOINT_NAMES = ["right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
               "right_forearm_roll", "right_wrist_pitch", "right_wrist_yaw", "right_gripper"]
GRIPPER_JOINT = "gripper.open_close"
GRIP_RATE = 0.35              # closure per s, as leader_teleop_direct.py: a faster gripper jump has faulted it
GRIP_OPEN_TOL = 0.1           # READY needs the measured gripper below this
STALE_AFTER_S = 0.5           # feedback older than this: joint_command has most likely halted
IMAGE_MAX_AGE_S = 0.2         # the camera runs at 30 fps; older means it stalled
SETTLE_S = 5.0                # time to reach --start-tol after the approach ramp ends
DEFAULT_DATASET = _REPO / "datasets" / "pioneer_8dof_right_arm_pick_place" / "real_merged"

APPROACH, SETTLE, READY, POLICY, HOLD = "APPROACH", "SETTLE", "READY", "POLICY", "HOLD"


# --- units: the dataset is [7 x rad, gripper 0..1]; ArmPose and everything printed is [7 x deg, gripper] ---
def state_to_deg(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    return np.concatenate([np.degrees(v[..., :7]), v[..., 7:]], axis=-1)


def deg_to_state(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return np.concatenate([np.radians(q[..., :7]), q[..., 7:]], axis=-1).astype(np.float32)


def next_command(prev: np.ndarray, wanted: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                 max_speed: float, dt: float) -> np.ndarray:
    """The policy's wanted command (deg, gripper) made safe to send: clamped to the limits, then each joint moved
    at most max_speed * dt and the gripper at most GRIP_RATE * dt from the previous command."""
    target = np.clip(wanted, lo, hi)
    step = np.full(8, max_speed * dt)
    step[7] = GRIP_RATE * dt
    return prev + np.clip(target - prev, -step, step)


def self_test() -> None:
    q = np.array([10.0, -20.0, 0.0, 90.0, 5.0, -5.0, 1.0, 0.5])
    assert np.allclose(state_to_deg(deg_to_state(q)), q, atol=1e-4)
    lo, hi = np.array([-30.0] * 7 + [0.0]), np.array([30.0] * 7 + [1.0])
    prev = np.zeros(8)
    out = next_command(prev, np.array([100.0, -1.0, 0.5, 0, 0, 0, 0, 1.0]), lo, hi, 30.0, 0.04)
    assert np.isclose(out[0], 1.2) and np.isclose(out[1], -1.0) and np.isclose(out[2], 0.5), out
    assert np.isclose(out[7], GRIP_RATE * 0.04), out
    assert np.isclose(next_command(np.full(8, 29.9), np.full(8, 99.0), lo, hi, 30.0, 0.04)[0], 30.0)
    print("self-test ok")


# --- dataset and policy ---------------------------------------------------------------------------------------
def load_dataset_summary(root: Path) -> tuple[np.ndarray, np.ndarray]:
    """(first-frame state of every episode, deg, (N, 8); episode lengths, s). Refuses another arm or rate."""
    import pandas as pd

    info = json.loads((root / "meta" / "info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    if names != JOINT_NAMES or info["fps"] != FPS or IMAGE_KEY not in info["features"]:
        raise SystemExit(f"{root}: not a right-arm {FPS} fps wrist_right dataset (state names {names}, "
                         f"fps {info['fps']})")
    files = sorted((root / "data").glob("*/*.parquet"))
    if not files:
        raise SystemExit(f"{root}: no data/*/*.parquet")
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state"])
                    for f in files]).sort_values(["episode_index", "frame_index"])
    groups = df.groupby("episode_index")
    starts = np.stack(groups["observation.state"].first().values)
    return state_to_deg(starts), groups.size().values / FPS


def load_policy(path: str, device: str):
    import torch
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = ACTPolicy.from_pretrained(path)
    policy.to(device)
    policy.eval()
    cfg = policy.config
    shapes = {k: tuple(f.shape) for k, f in cfg.input_features.items()}
    want = {"observation.state": (8,), IMAGE_KEY: (3, *IMAGE_HW)}
    if shapes != want or tuple(cfg.output_features["action"].shape) != (8,):
        raise SystemExit(f"{path}: the policy takes {shapes} -> {dict(cfg.output_features)}; this runner feeds "
                         f"{want} -> action (8,). Was it trained on the right-arm wrist dataset?")
    # Trained on a GPU: the saved device step says cuda. Run on this machine's device instead.
    pre, post = make_pre_post_processors(cfg, pretrained_path=path,
                                         preprocessor_overrides={"device_processor": {"device": device}})
    print(f"[POLICY] {path}: chunk_size {cfg.chunk_size}, n_action_steps {cfg.n_action_steps}, "
          f"temporal_ensemble {cfg.temporal_ensemble_coeff}, device {device}", flush=True)
    return policy, pre, post, torch.device(device)


class Brain:
    """The policy plus its pre/post-processing: state (dataset units) + image (HWC uint8) -> action (deg)."""

    def __init__(self, path: str, device: str, task: str):
        self.policy, self.pre, self.post, self.device = load_policy(path, device)
        self.task = task

    def reset(self) -> None:
        self.policy.reset()  # empties the action queue: a new run starts from a fresh chunk

    def act(self, command_deg: np.ndarray, image: np.ndarray) -> np.ndarray:
        from lerobot.utils.control_utils import predict_action

        obs = {"observation.state": deg_to_state(command_deg), IMAGE_KEY: image}
        action = predict_action(obs, self.policy, self.device, self.pre, self.post, use_amp=False, task=self.task)
        a = action.detach().to("cpu").numpy().reshape(-1)
        if a.shape != (8,) or not np.all(np.isfinite(a)):
            raise RuntimeError(f"policy returned {a}")
        return state_to_deg(a)


def replay(args, brain: Brain) -> int:
    """Offline: the policy on one recorded episode, fed its recorded state and images, vs the recorded actions."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("local/act_real_arm_replay", root=args.dataset, episodes=[args.replay],
                        video_backend="pyav")
    n = len(ds) if args.frames is None else min(len(ds), args.frames)
    brain.reset()
    err, infer = [], []
    for i in range(n):
        item = ds[i]
        image = (item[IMAGE_KEY].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        t0 = time.perf_counter()
        got = brain.act(state_to_deg(item["observation.state"].numpy()), image)
        infer.append(1000 * (time.perf_counter() - t0))
        err.append(np.abs(got - state_to_deg(item["action"].numpy())))
    err, infer = np.array(err), np.array(infer)
    print(f"[REPLAY] episode {args.replay}, {n} frames. |policy - recorded| per joint (deg; gripper 0..1):")
    for name, mean, worst in zip(JOINT_NAMES, err.mean(0), err.max(0)):
        print(f"  {name:<22} mean {mean:6.2f}   max {worst:6.2f}")
    print(f"[REPLAY] inference ms: median {np.median(infer):.1f}, max {infer.max():.1f} "
          f"(the max is a new chunk; it must stay well under {1000 / FPS:.0f} ms x n_action_steps)")
    print("[REPLAY] A training episode should score a few degrees: large errors mean the checkpoint, the units or "
          "the image don't match the dataset. It does not show the policy works on the arm.")
    return 0


# --- the arm ---------------------------------------------------------------------------------------------------
def load_right_arm():
    """[(motor_id, info) x 8] in dataset order, the limits (deg; gripper 0..1), and which are not drivable."""
    from joint_config import find_actuators, find_calibration, joint_safety, load_joint_map, load_joint_safety
    from pioneer_humanoid.arm_8dof_params import RIGHT_ARM_JOINTS, urdf_limits
    from real_arm import build_joints

    mapping, actuators = find_calibration(None), find_actuators(None)
    joints = build_joints(mapping, SIDE, RIGHT_ARM_JOINTS, urdf_limits())
    grip = [(i, info) for i, info in load_joint_map(mapping, SIDE).items() if info["name"] == GRIPPER_JOINT]
    if len(grip) != 1:
        raise SystemExit(f"{mapping}: no {SIDE} {GRIPPER_JOINT}")
    motors = [(j["motor_id"], j) for j in joints] + grip
    lo = np.array([j["limits_deg"][0] for j in joints] + [0.0])
    hi = np.array([j["limits_deg"][1] for j in joints] + [1.0])
    _, blocks = load_joint_safety(actuators, SIDE)
    problems = [f"{info['name']} not calibrated" for _, info in motors if not info["calibrated"]]
    problems += [f"{info['name']} active: false" for _, info in motors
                 if joint_safety(actuators, SIDE, info["name"]).get("active") is False]
    if GRIPPER_JOINT not in blocks:
        problems.append(f"{GRIPPER_JOINT} has no block in {actuators} (joint_command won't drive it)")
    if not grip[0][1]["upper"]:
        problems.append(f"{GRIPPER_JOINT} has no closed limit (upper_limit 0)")
    print(f"[ARM] {mapping}; {actuators}", flush=True)
    return motors, lo, hi, problems


def measured(motors, motor_deg: dict[int, float]) -> np.ndarray | None:
    """Measured pose in the command frame (deg; gripper 0..1), or None while a motor has not reported."""
    from joint_config import gripper_position, motor_to_cmd_deg

    if any(i not in motor_deg for i, _ in motors):
        return None
    q = [motor_to_cmd_deg(info, motor_deg[i]) for i, info in motors[:7]]
    gi, ginfo = motors[7]
    return np.array(q + [gripper_position(ginfo, motor_to_cmd_deg(ginfo, motor_deg[gi]))])


def fmt(q: np.ndarray) -> str:
    return " ".join(f"{v:+6.1f}" for v in q[:7]) + f" | grip {q[7]:.2f}"


def run_ros(args, brain: Brain, start: np.ndarray, motors, lo, hi) -> int:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    from common_msgs.msg import ArmPose, MotorFeedback
    from humanoid_robot_learning.recording.observation import fit_image, image_msg_to_hwc
    from joint_config import arm_pose_topic
    from real_arm import (JOINT_COMMAND_LOG, JOINT_COMMAND_WAIT_S, arm_pose, conflicting_nodes,
                          joint_command_container, joint_command_listening, launch_joint_command, stop_joint_command)
    from sensor_msgs.msg import Image

    ids = {i for i, _ in motors}
    lock = threading.Lock()
    motor_deg: dict[int, float] = {}
    seen: dict[int, float] = {}
    frame: dict[str, object] = {"image": None, "t": 0.0}

    def on_feedback(msg) -> None:
        i = int(msg.motor_id)
        if i in ids:
            with lock:
                motor_deg[i], seen[i] = float(msg.position), time.monotonic()

    def on_image(msg) -> None:
        try:
            image = fit_image(image_msg_to_hwc(msg), *IMAGE_HW)  # as the recorder does
        except Exception as exc:  # a bad frame must not kill the callback thread
            print(f"[WARN] camera frame dropped: {exc}", flush=True)
            return
        with lock:
            frame["image"], frame["t"] = image, time.monotonic()

    keys: queue.Queue[str] = queue.Queue()
    interrupts = [0]

    def on_sigint(*_):
        interrupts[0] += 1

    rclpy.init()
    node = Node("act_real_arm")
    best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=50)
    node.create_subscription(MotorFeedback, "/interfacing/motorFeedback", on_feedback, best_effort)
    node.create_subscription(Image, CAMERA_TOPIC, on_image,
                             QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                        history=HistoryPolicy.KEEP_LAST, depth=1))
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    topic = arm_pose_topic(SIDE)
    pub = None
    def wait_for_arm_and_camera() -> np.ndarray:
        deadline = time.monotonic() + 10.0  # drives take a few seconds to answer after joint_command starts
        while time.monotonic() < deadline:
            with lock:
                q = measured(motors, motor_deg) if set(seen) >= ids else None
                have_image = frame["image"] is not None
            if q is not None and have_image:
                return q
            time.sleep(0.05)
        missing = sorted(ids - set(seen))
        raise SystemExit(f"[ERROR] no feedback from motor(s) {missing}" if missing else
                         f"[ERROR] no image on {CAMERA_TOPIC}: start wrist_camera_node.py")

    def check_limits(q: np.ndarray) -> None:
        outside = [f"{info['name']} reads {v:+.1f} outside [{a:.1f}, {b:.1f}]"
                   for (_, info), v, a, b in zip(motors[:7], q, lo, hi) if not a <= v <= b]
        if outside:
            raise SystemExit("[ERROR] " + "; ".join(outside) + ": recalibrate (calibrate_actuators.py). "
                             "Nothing published.")

    container = None
    started = False
    let_go = ("your joint_command holds the last command for its timeout (10 s), then the arm sinks" if args.man
              else "joint_command is stopped: it damps the motors for 2 s, then the arm goes limp")
    try:
        if args.live:
            if not args.man:
                container = joint_command_container()
            time.sleep(1.0)  # ROS discovery, so the checks below see everyone
            teleop = [p.node_name for p in node.get_publishers_info_by_topic(topic)]
            if teleop:
                raise SystemExit(f"[ERROR] {', '.join(teleop)} already publish(es) on {topic}: stop the teleop "
                                 "first. Nothing published.")
            others = conflicting_nodes(node)
            if args.man:
                others.discard("joint_command_node")  # the one you started (it publishes motorCMD too)
            if others:
                raise SystemExit(f"[ERROR] already running: {', '.join(sorted(others))}. Stop it first, or pass "
                                 "--man to use the joint_command you started. Nothing published.")
            if not args.man:
                started = True  # before launching, so a half-failed launch is still stopped
                launch_joint_command(container)
            deadline = time.monotonic() + JOINT_COMMAND_WAIT_S
            while not joint_command_listening(node, [SIDE]):
                if time.monotonic() > deadline:
                    if args.man:
                        raise SystemExit(f"[ERROR] --man: no joint_command is listening on {topic}. Start it first.")
                    log_tail = container.exec_run(["tail", "-n", "15", JOINT_COMMAND_LOG]).output.decode()
                    raise SystemExit(f"[ERROR] joint_command isn't listening on {topic}. Its log:\n{log_tail}")
                time.sleep(0.1)
            if not args.man:
                with lock:
                    seen.clear()  # only feedback from after the launch counts

        q_meas = wait_for_arm_and_camera()
        print(f"[START] measured   {fmt(q_meas)}\n[START] start pose {fmt(start)}", flush=True)
        check_limits(q_meas)
        if args.live:
            ramp_s = float(np.max(np.abs(start[:7] - q_meas[:7]))) / args.approach_rate
            input(f"[START] Enter moves the arm to the start pose ({ramp_s:.0f} s at {args.approach_rate:g} deg/s). "
                  "Table clear of the path, E-stop in reach? Ctrl-C quits. ")
            q_meas = wait_for_arm_and_camera()  # again: the arm may have sagged or been moved while you read
            check_limits(q_meas)

        run_dir = _REPO / "outputs" / "act_real_arm" / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        log_file = open(run_dir / "log.csv", "w", newline="")
        log = csv.writer(log_file)
        log.writerow(["t_s", "phase"] + [f"sent_{n}" for n in JOINT_NAMES] + [f"meas_{n}" for n in JOINT_NAMES]
                     + ["infer_ms", "image_age_ms"])
        print(f"[LOG] {run_dir / 'log.csv'}", flush=True)

        def read_keys() -> None:
            for line in sys.stdin:
                keys.put(line.strip().lower())

        signal.signal(signal.SIGINT, on_sigint)
        threading.Thread(target=read_keys, daemon=True).start()

        if args.live:
            pub = node.create_publisher(ArmPose, topic, 10)
            cmd = q_meas.copy()
            phase, ramp_from, ramp_t0 = APPROACH, cmd.copy(), time.monotonic()
            ramp_s = float(np.max(np.abs(start[:7] - cmd[:7]))) / args.approach_rate
            print(f"[APPROACH] to the start pose in {ramp_s:.1f} s (watch the table). Ctrl-C holds.", flush=True)
        else:
            # Dry run: the policy runs on its own commands, starting from the measured pose. Nothing is published.
            cmd, phase = q_meas.copy(), READY
            print(f"[DRY RUN] nothing is published. Enter runs the policy for {args.seconds:.0f} s and prints what "
                  "it would command; Ctrl-C quits.", flush=True)

        t_start = time.monotonic()
        next_tick, next_print, last = t_start, 0.0, t_start
        infer_ms, settle_t0, policy_t0, stop_reason = float("nan"), 0.0, 0.0, ""
        last_infer_s = 0.0
        while rclpy.ok():
            now = time.monotonic()
            dt, last = min(now - last, 0.1), now
            # A new chunk takes ~0.8 s on the laptop CPU, and the ROS callbacks fall behind meanwhile: allow the
            # tick after it that long on top. Every other tick infers in a few ms, so a dead camera or drive is
            # still caught one tick later.
            slack, last_infer_s = last_infer_s, 0.0
            try:
                key = keys.get_nowait()
            except queue.Empty:
                key = None
            with lock:
                stale = [info["name"] for i, info in motors if now - seen.get(i, 0.0) > STALE_AFTER_S + slack]
                q_meas = measured(motors, motor_deg)
                image, image_age = frame["image"], now - frame["t"]

            if stale and args.live:
                print(f"[FAULT] no feedback from {', '.join(stale)}: joint_command has most likely halted the arm "
                      "(limp or sinking; /tmp/joint_command.log in its container). Stopping.", flush=True)
                break
            if interrupts[0]:
                interrupts[0] = 0
                if phase in (HOLD, READY) or not args.live:
                    print("[STOP] Ctrl-C: " + ("releasing" if args.live else "quitting"), flush=True)
                    break
                phase, stop_reason = HOLD, "Ctrl-C"
                print("[HOLD] Ctrl-C: holding the last command. 'start' + Enter: back to the start pose; "
                      f"'release' + Enter (or Ctrl-C again): let go ({let_go}).", flush=True)
            if key == "release" and phase in (HOLD, READY):
                print(f"[STOP] released: {let_go}", flush=True)
                break

            if phase == APPROACH:
                f = 1.0 if ramp_s <= 0 else min(1.0, (now - ramp_t0) / ramp_s)
                cmd[:7] = ramp_from[:7] + f * (start[:7] - ramp_from[:7])
                cmd[7] = max(0.0, cmd[7] - GRIP_RATE * dt)  # open
                if f >= 1.0 and cmd[7] == 0.0:
                    phase, settle_t0 = SETTLE, now
            elif phase == SETTLE:
                off = [f"{info['name']} {m - c:+.1f}" for (_, info), m, c in zip(motors[:7], q_meas, cmd[:7])
                       if abs(m - c) > args.start_tol]
                if q_meas[7] > GRIP_OPEN_TOL:
                    off.append(f"gripper at {q_meas[7]:.2f}")
                if not off:
                    phase = READY
                    print(f"[READY] at the start pose. Put the object in the pick area, then Enter runs the policy "
                          f"(at most {args.seconds:.0f} s). 'release' + Enter lets go.", flush=True)
                elif now - settle_t0 > SETTLE_S:
                    phase = HOLD
                    print(f"[HOLD] not within {args.start_tol:g} deg of the start pose after {SETTLE_S:g} s: "
                          f"{'; '.join(off)}. 'start' + Enter tries again, 'release' + Enter lets go.", flush=True)
            elif phase == READY and key == "":
                if image_age > IMAGE_MAX_AGE_S:
                    print(f"[READY] camera image is {image_age:.1f} s old: is wrist_camera_node.py running?",
                          flush=True)
                else:
                    brain.reset()
                    phase, policy_t0, stop_reason = POLICY, now, ""
                    print("[POLICY] running. Enter or Ctrl-C stops and holds.", flush=True)
            elif phase == POLICY:
                track = [f"{info['name']} {m - c:+.1f}" for (_, info), m, c in zip(motors[:7], q_meas, cmd[:7])
                         if abs(m - c) > args.max_track_err]
                if key == "":
                    stop_reason = "Enter"
                elif now - policy_t0 >= args.seconds:
                    stop_reason = f"time limit {args.seconds:.0f} s"
                elif image_age > IMAGE_MAX_AGE_S + slack:
                    stop_reason = f"camera image {image_age:.2f} s old"
                elif track and args.live:
                    stop_reason = "tracking error " + "; ".join(track)
                elif stale:
                    stop_reason = "stale feedback from " + ", ".join(stale)
                if stop_reason:
                    phase = HOLD if args.live else READY
                    print(f"[{phase}] policy stopped: {stop_reason}. "
                          + ("'start' + Enter: back to the start pose (gripper opens); 'release' + Enter: let go."
                             if args.live else "Enter runs it again; Ctrl-C quits."), flush=True)
                else:
                    t0 = time.perf_counter()
                    wanted = brain.act(cmd, image)
                    last_infer_s = time.perf_counter() - t0
                    infer_ms = 1000 * last_infer_s
                    cmd = next_command(cmd, wanted, lo, hi, args.max_speed, 1.0 / FPS)
            elif phase == HOLD and key == "start":
                phase, ramp_from, ramp_t0 = APPROACH, cmd.copy(), now
                ramp_s = float(np.max(np.abs(start[:7] - cmd[:7]))) / args.approach_rate
                print(f"[APPROACH] back to the start pose in {ramp_s:.1f} s, gripper opening", flush=True)

            if pub is not None:
                msg = arm_pose(ArmPose, SIDE, list(cmd[:7]), float(cmd[7]), True)
                msg.name = "act_real_arm"
                msg.header.stamp = node.get_clock().now().to_msg()
                pub.publish(msg)
            log.writerow([f"{now - t_start:.3f}", phase] + [f"{v:.3f}" for v in cmd]
                         + [f"{v:.3f}" for v in (q_meas if q_meas is not None else np.full(8, np.nan))]
                         + [f"{infer_ms:.1f}" if phase == POLICY else "", f"{1000 * image_age:.0f}"])
            infer_ms = float("nan")
            if now >= next_print and phase in (APPROACH, POLICY):
                next_print = now + 0.5
                print(f"[{phase}] cmd  {fmt(cmd)}\n{'':{len(phase) + 2}} meas {fmt(q_meas)}", flush=True)

            next_tick += 1.0 / FPS  # fixed schedule; a slow tick (a new chunk) restarts it
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
        log_file.close()
    except (KeyboardInterrupt, EOFError):  # before the loop installs its own handler: nothing was published yet
        pass
    finally:
        if started:
            stop_joint_command(container)
        node.destroy_node()
        rclpy.shutdown()
        print("[INFO] stopped. " + (f"Let go: {let_go}. Support the arm." if pub is not None
                                    else "Nothing was published."), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", help="the trained checkpoint's pretrained_model folder")
    ap.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                    help="the dataset it was trained on: start pose, time limit, --replay (default: real_merged)")
    ap.add_argument("--task", default="put the block in the bowl", help="the --task_description it was recorded with")
    ap.add_argument("--live", action="store_true",
                    help="launch joint_command and drive the arm (default: dry run, publishes nothing)")
    ap.add_argument("--man", action="store_true",
                    help="with --live: don't launch or stop joint_command; use the one you started yourself")
    ap.add_argument("--seconds", type=float, default=None,
                    help="policy run length limit, s (default: the longest recorded episode)")
    ap.add_argument("--max-speed", type=float, default=30.0,
                    help="deg/s per joint, on top of joint_command's velocity_max (default 30)")
    ap.add_argument("--approach-rate", type=float, default=5.0, help="deg/s to and from the start pose (default 5)")
    ap.add_argument("--start-tol", type=float, default=3.0, help="deg: READY needs every joint this close")
    ap.add_argument("--max-track-err", type=float, default=8.0,
                    help="deg: an arm joint this far from its command stops the policy (joint_command faults at 10)")
    ap.add_argument("--device", default="cpu", help="torch device for inference (default cpu)")
    ap.add_argument("--replay", type=int, default=None, metavar="EPISODE",
                    help="no ROS: compare the policy with this recorded episode")
    ap.add_argument("--frames", type=int, default=None, help="--replay: only the first N frames")
    ap.add_argument("--self-test", action="store_true", help="unit maths only, no policy or ROS")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.policy:
        ap.error("--policy is required")
    if args.man and not args.live:
        ap.error("--man needs --live")

    starts, lengths = load_dataset_summary(args.dataset)
    start = starts.mean(axis=0)
    start[7] = 0.0  # open
    if args.seconds is None:
        args.seconds = float(math.ceil(lengths.max()))
    print(f"[DATASET] {args.dataset}: {len(lengths)} episodes, {lengths.min():.0f}-{lengths.max():.0f} s.\n"
          f"[DATASET] start pose = mean first frame {fmt(start)}\n"
          f"[DATASET] spread (std)               {fmt(starts.std(axis=0))}", flush=True)
    brain = Brain(args.policy, args.device, args.task)
    if args.replay is not None:
        return replay(args, brain)

    motors, lo, hi, problems = load_right_arm()
    beyond = [f"{info['name']} {v:+.1f} outside [{a:.1f}, {b:.1f}]"
              for (_, info), v, a, b in zip(motors[:7], start, lo, hi) if not a <= v <= b]
    if problems or beyond:
        msg = "; ".join(problems + [f"start pose: {b}" for b in beyond])
        if args.live:
            raise SystemExit(f"[ERROR] {msg}. Nothing published.")
        print(f"[WARN] --live would refuse: {msg}", flush=True)
    # Warm up: the first inference is slow; time it now rather than mid-run.
    t0 = time.perf_counter()
    brain.act(start, np.zeros((*IMAGE_HW, 3), dtype=np.uint8))
    print(f"[POLICY] first chunk: {1000 * (time.perf_counter() - t0):.0f} ms on {args.device}", flush=True)
    brain.reset()
    return run_ros(args, brain, start, motors, lo, hi)


if __name__ == "__main__":
    sys.exit(main())
