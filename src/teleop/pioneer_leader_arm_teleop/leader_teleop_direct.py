"""TEMPORARY bench script: leader arm -> real arm, straight to live, no gates.

    python3 leader_teleop_direct.py [--arms right] [--temp-margin 10] [--return-rate 10] [--drop-rate 5]

Start ("start teleop"): the leader and the real arm are taken to be in the same pose.
  1. Restarts joint_command (clears a halt, wakes freed drives, loads arm_calibration.yaml as it is).
  2. Notes every real motor's encoder angle (motor frame) and prints it.
  3. Ramps the real arm to HOME (every joint 0: the calibrated zero, the pose the user set on 2026-12-13,
     encoder values in right_arm_home.json) at --return-rate deg/s.
  4. Offsets the leader, per joint, so its reading then maps to home: the leader does not have to match the
     real arm. Then follows the leader (no CHECK / SLOW / Enter). The gripper eases onto the leader's closure.
     A joint whose real reading is outside its calibrated limits refuses the start (recalibrate it).
Stop ("q" or "stop" + Enter): stop following, ramp back to HOME at --return-rate deg/s and hold it there. "release" + Enter then stops publishing: joint_command holds for its timeout and the arm sinks.
Hot: any driven motor at (its mit_max_temperature - --temp-margin) C stops following and ramps every
  joint to 0 (hanging) at --drop-rate deg/s, gripper open, then stops publishing.

Stale feedback from any driven motor (joint_command halted, or a drive dropped off the bus) ends the run.
Kept: joint_command's clamp, rate limit and MIT faults (torque, tracking, its own temperature cutoff),
and feedback from every driven motor at start (the encoder values to note and offset from).
Run in the `simulation_mj` container while `interfacing` and `joint_command` are up.
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time

# real_arm puts joint_config, pioneer_humanoid and humanoid_robot_learning on sys.path.
from real_arm import (STALE_AFTER_S, arm_pose, joint_command_container,  # noqa: E402
                      joint_command_listening, launch_joint_command, leader_deg, load_arm,
                      stop_joint_command)
from humanoid_robot_learning.recording.schema import ARM_SETS  # noqa: E402
from joint_config import find_actuators, find_calibration, gripper_position, joint_safety, motor_to_cmd_deg  # noqa: E402

from arm_limits import gripper_fraction  # noqa: E402
from leader_mapping import DEFAULT_LEADER_ARM, load_leader_boards  # noqa: E402
from real_arm_teleop import step_toward  # noqa: E402
from servo_leader import GRIPPER_SERVO, SERVO_IDS  # noqa: E402

HOME, LIVE, RETURN, HOLD, DROP = "HOME", "LIVE", "RETURN", "HOLD", "DROP"
GRIP_RATE = 0.35  # gripper position (0 open .. 1 closed) per second, at most: ~39 deg/s over its 110.5 deg travel
# (0.5 of 78.5 deg never faulted, a ~90 deg/s jump did: the gripper's kp 12 lags > its 10 deg tracking limit)
CONTROL_DT = 0.01  # s: leader read + ArmPose at 100 Hz, so joint_command's 50 Hz loop always gets a fresh target
DEFAULT_MAX_TEMP_C = 80.0
START_NOTE = "/tmp/leader_teleop_start.json"


def leader_raw_deg(angle_rad: float, sign: float) -> float:
    """The leader joint's angle in the command frame, deg, NOT clamped (the offset must see the real reading)."""
    return math.degrees(angle_rad * sign)


def joint_limits(j: dict) -> tuple[float, float]:
    """The limits joint_command clamps to: arm_calibration.yaml's when limit_range, else the URDF's."""
    return (j["lower"], j["upper"]) if j.get("limit_range") else tuple(j["limits_deg"])


def follow(leader_deg_now: float, offset: float, limits: tuple[float, float]) -> float:
    """Target for one joint: the leader plus its start offset, clamped to the joint's limits."""
    return max(limits[0], min(limits[1], leader_deg_now + offset))


def self_test() -> None:
    # Leader at -85 (past the -41.8 limit), real at 0: offset +85, so the start target is 0 (no jump) and the
    # joint follows the leader's motion from there, still inside its own limits.
    offset = 0.0 - (-85.0)
    assert follow(-85.0, offset, (-41.8, 45.0)) == 0.0
    assert follow(-75.0, offset, (-41.8, 45.0)) == 10.0
    assert follow(0.0, offset, (-41.8, 45.0)) == 45.0
    assert step_toward(0.0, 10.0, 0.3) == 0.3
    print("self-test ok")


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arms", choices=tuple(ARM_SETS), default="right")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--temp-margin", type=float, default=10.0,
                        help="drop to zero this many C below each motor's mit_max_temperature (default 10)")
    parser.add_argument("--return-rate", type=float, default=10.0, help="deg/s back to the start pose on stop")
    parser.add_argument("--drop-rate", type=float, default=5.0, help="deg/s down to zero when a motor is hot")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        return self_test()

    sides = list(ARM_SETS[args.arms])
    boards = load_leader_boards(DEFAULT_LEADER_ARM, sides)
    mapping = find_calibration(None)
    actuators = find_actuators(None)
    arms = [load_arm(side, boards[side], mapping, actuators) for side in sides]
    grip_axis = tuple(SERVO_IDS).index(GRIPPER_SERVO)

    # motor id -> (arm, joint info) for every driven motor; its temperature limit
    driven: dict[int, tuple] = {}
    hot_at: dict[int, float] = {}
    for arm in arms:
        for j in arm.joints:
            if j["name"] in arm.active:
                driven[j["motor_id"]] = (arm, j)
        if arm.grip_active:
            driven[arm.grip_id] = (arm, arm.grip_info)
    for motor_id, (arm, info) in driven.items():
        limit = joint_safety(actuators, arm.side, info["name"]).get("mit_max_temperature")
        hot_at[motor_id] = float(limit or DEFAULT_MAX_TEMP_C) - args.temp_margin

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    from common_msgs.msg import ArmPose, MotorFeedback
    from leader_mapping import LeaderInput

    lock = threading.Lock()
    motor_deg: dict[int, float] = {}
    temp_c: dict[int, int] = {}
    seen: dict[int, float] = {}

    def on_feedback(msg) -> None:
        i = int(msg.motor_id)
        if i in driven:
            with lock:
                motor_deg[i], temp_c[i], seen[i] = float(msg.position), int(msg.temperature), time.monotonic()

    keys: queue.Queue[str] = queue.Queue()

    def read_keys() -> None:
        for line in sys.stdin:
            keys.put(line.strip().lower())

    rclpy.init()
    node = Node("leader_arm_direct_teleop")
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=50)
    node.create_subscription(MotorFeedback, "/interfacing/motorFeedback", on_feedback, qos)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    pubs = {}
    try:
        for arm in arms:
            arm.leader = LeaderInput(arm.board, args.baud, label=arm.side.upper() if len(arms) > 1 else "")

        container = joint_command_container()

        def restart_joint_command() -> None:
            stop_joint_command(container)
            deadline = time.monotonic() + 5.0
            while "joint_command_node" in node.get_node_names() and time.monotonic() < deadline:
                time.sleep(0.1)
            launch_joint_command(container)
            deadline = time.monotonic() + 15.0
            while not joint_command_listening(node, sides):
                if time.monotonic() > deadline:
                    raise SystemExit("[ERROR] joint_command did not come back: see /tmp/joint_command.log there")
                time.sleep(0.1)

        # Always restart: it clears a halt, wakes drives a halt freed, and drops zeros an older run loaded.
        restart_joint_command()
        deadline = time.monotonic() + 10.0  # freed drives take a few seconds to answer again
        with lock:
            seen.clear()
        while set(driven) - set(seen) and time.monotonic() < deadline:
            time.sleep(0.05)
        missing = sorted(set(driven) - set(seen))
        if missing:
            raise SystemExit(f"[ERROR] no feedback from motor(s) {missing}: nothing published")

        # Note the start pose: the arm ramps from it to home before following the leader.
        with lock:
            start_motor = dict(motor_deg)
        start_cmd: dict[str, list[float]] = {}
        start_grip: dict[str, float] = {}
        offsets = {arm.side: [0.0] * len(arm.joints) for arm in arms}  # set once home is reached
        outside = []
        for arm in arms:
            angles = arm.leader.read()
            start_cmd[arm.side] = []
            for i, j in enumerate(arm.joints):
                if j["motor_id"] in driven:
                    real = motor_to_cmd_deg(j, start_motor[j["motor_id"]])
                    lo, hi = joint_limits(j)
                    if not lo <= real <= hi:
                        outside.append(f"{arm.side} {j['name']} reads {real:+.1f} outside [{lo:.1f}, {hi:.1f}]")
                else:
                    real = leader_deg(j, angles[i], arm.board.signs[i])[0]  # not driven: any finite value
                start_cmd[arm.side].append(real)
            if arm.grip_active:
                start_grip[arm.side] = gripper_position(arm.grip_info,
                                                        motor_to_cmd_deg(arm.grip_info, start_motor[arm.grip_id]))
        print("[START] encoder angles (motor frame, deg): "
              + json.dumps({str(k): round(v, 2) for k, v in sorted(start_motor.items())}), flush=True)
        if outside:
            raise SystemExit("[ERROR] " + "; ".join(outside) + ": joint_command would clamp it to the limit at "
                             "full speed. Recalibrate it (calibrate_actuators.py). Nothing published.")
        with open(START_NOTE, "w") as f:
            json.dump({"motor_deg": start_motor, "start_cmd": start_cmd, "start_grip": start_grip}, f, indent=2)
        for arm in arms:
            pubs[arm.side] = node.create_publisher(ArmPose, f"/arm/{arm.side}/joint_targets", 10)

        targets = {arm.side: list(start_cmd[arm.side]) for arm in arms}
        grips = {arm.side: start_grip.get(arm.side, 0.0) for arm in arms}
        mode, message = HOME, f"to home (every joint 0) at {args.return_rate:g} deg/s, then following the leader"
        print(f"[{mode}] {message}", flush=True)
        threading.Thread(target=read_keys, daemon=True).start()
        last, next_print = time.monotonic(), 0.0
        next_tick, ticks, read_s = time.monotonic(), 0, 0.0
        while rclpy.ok():
            now = time.monotonic()
            dt, last = min(now - last, 0.1), now
            try:
                key = keys.get_nowait()
            except queue.Empty:
                key = None
            with lock:
                temps = {i: t for i, t in temp_c.items() if now - seen[i] <= STALE_AFTER_S}
            hot = [f"{driven[i][1]['name']} {t} C" for i, t in temps.items() if t >= hot_at[i]]
            # joint_command halts every limb when it loses a motor's feedback (or on any MIT fault), and halted
            # drives stop reporting: stale feedback means this run is over, whatever the targets say.
            stale = [driven[i][1]["name"] for i in driven if now - seen[i] > STALE_AFTER_S]
            if stale:
                print(f"[FAULT] no feedback from {', '.join(stale)}: joint_command has most likely halted the arm "
                      "(it is limp or sinking; see /tmp/joint_command.log in the joint_command container). Stopping.",
                      flush=True)
                break
            if hot and mode != DROP:
                mode, message = DROP, f"HOT ({', '.join(hot)}): dropping every joint to 0 at {args.drop_rate:g} deg/s"
                print(f"[{mode}] {message}", flush=True)
            elif key in ("q", "stop") and mode in (HOME, LIVE):
                mode, message = RETURN, f"stopping: back to home at {args.return_rate:g} deg/s"
                print(f"[{mode}] {message}", flush=True)
            elif key == "release" and mode in (RETURN, HOLD):
                print("[STOP] released: joint_command holds for its timeout, then the arm sinks", flush=True)
                break

            done = True
            for arm in arms:
                t = targets[arm.side]
                if mode == LIVE:
                    t0 = time.monotonic()
                    angles = arm.leader.read()
                    read_s += time.monotonic() - t0
                    for i, j in enumerate(arm.joints):
                        if j["motor_id"] in driven:
                            t[i] = follow(leader_raw_deg(angles[i], arm.board.signs[i]), offsets[arm.side][i],
                                          joint_limits(j))
                        else:
                            t[i] = leader_deg(j, angles[i], arm.board.signs[i])[0]
                    # The gripper is not offset, so it starts where it IS and eases onto the leader at
                    # GRIP_RATE: a jump past its tracking limit (kp 12) faults joint_command.
                    leader_grip = gripper_fraction(angles[grip_axis], arm.board.signs[grip_axis])
                    grips[arm.side] = step_toward(grips[arm.side], leader_grip, GRIP_RATE * dt)
                else:
                    goal = [0.0] * len(t)  # home
                    goal_grip = 0.0 if mode == DROP else start_grip.get(arm.side, 0.0)
                    rate = args.drop_rate if mode == DROP else args.return_rate
                    for i in range(len(t)):
                        t[i] = step_toward(t[i], goal[i], rate * dt)
                    grips[arm.side] = step_toward(grips[arm.side], goal_grip, GRIP_RATE * dt)
                    done = done and t == goal and grips[arm.side] == goal_grip
                msg = arm_pose(ArmPose, arm.side, t, grips[arm.side], arm.grip_active)
                msg.header.stamp = node.get_clock().now().to_msg()
                pubs[arm.side].publish(msg)
            if mode == HOME and done:
                # The leader's reading now maps to home: from here on the real arm moves as the leader moves.
                for arm in arms:
                    angles = arm.leader.read()
                    offsets[arm.side] = [t - leader_raw_deg(a, sign)
                                         for t, a, sign in zip(targets[arm.side], angles, arm.board.signs)]
                print("[START] at home; leader offsets (deg): " + " | ".join(
                    f"{j['name']} {o:+.1f}" for arm in arms for j, o in zip(arm.joints, offsets[arm.side])
                    if j["motor_id"] in driven), flush=True)
                mode = LIVE
                print("[LIVE] following the leader. 'stop' + Enter returns to home.", flush=True)
            elif mode == RETURN and done:
                mode = HOLD
                print("[HOLD] back at home, holding. 'release' + Enter lets go (the arm sinks).", flush=True)
            elif mode == DROP and done:
                print("[STOP] at zero after overheating: stopped publishing", flush=True)
                break

            if now >= next_print:
                next_print = now + 0.5
                with lock:
                    real = {i: motor_to_cmd_deg(driven[i][1], m) for i, m in motor_deg.items()}
                rows = []
                for arm in arms:
                    for j, t in zip(arm.joints, targets[arm.side]):
                        if j["motor_id"] in driven:
                            r = real.get(j["motor_id"])
                            rows.append(f"{j['name']} {t:+.1f}/{'---' if r is None else f'{r:+.1f}'}"
                                        f" {temps.get(j['motor_id'], '?')}C")
                rate = f"{ticks / 0.5:.0f} Hz, leader read {1000 * read_s / max(ticks, 1):.1f} ms" if ticks else ""
                ticks, read_s = 0, 0.0
                print(f"[{mode}] {rate} target/real: " + " | ".join(rows), flush=True)
            ticks += 1
            # Fixed schedule: the next tick is CONTROL_DT after the last one, not after this one's work.
            next_tick += CONTROL_DT
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        for arm in arms:
            if arm.leader is not None:
                arm.leader.close()
        node.destroy_node()
        rclpy.shutdown()
        print("[INFO] stopped." + (" joint_command holds the last pose for its timeout, then the arm sinks."
                                   if pubs else " Nothing was published."), flush=True)


if __name__ == "__main__":
    run()
