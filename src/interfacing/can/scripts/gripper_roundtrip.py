#!/usr/bin/env python3
"""Move one gripper by --offset degrees and back, through joint_command.

State machine (gripper command-frame degrees; 0 = open, positive = closing)::

    hold -> ramp -> dwell -> return -> rest -> end
              \\________\\________\\___-> failing -> rest -> end

failing (tracking error, or the first Ctrl-C) goes back to the origin. A second Ctrl-C, lost
feedback, or joint_command no longer driving the gripper stops the stream at once.

ArmPose always carries the seven arm joints too, so they are held where they were measured.
10 S AFTER THE STREAM STOPS (the normal end too) joint_command puts every active MIT joint of
this arm at kp = 0, so the arm sinks: support it, or set its joints active: false for this test.

Run (joint_command container; joint_command_node and can_node running)::

  python3 /opt/humanoid_scripts/gripper_roundtrip.py --side right --offset 5 --duration 3

Dry run first: start joint_command with motor_cmd_topic:=/dry_run/motorCMD and pass
--motor-cmd-topic /dry_run/motorCMD here. Nothing moves, so keep --offset under --max-track-err.

HARDWARE E-STOP within reach for every run.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time

import rclpy

from common_msgs.msg import ArmPose

import joint_config as jc
from roundtrip import RoundTripNode, Stop, cosine, profile_time, resolve_config
from telemetry import RunFolder, default_run_root

GRIPPER = "gripper.open_close"
RATE_HZ = 50.0
HOLD_S = 2.0
DWELL_S = 2.0
REST_S = 2.0
SEED_TOLERANCE_DEG = 2.0   # setpoint vs measured, before anything moves
FEEDBACK_TIMEOUT_S = 0.5


class GripperNode(RoundTripNode):
    def publish_gripper(self, arm, gripper_id, gripper_deg):
        """One ArmPose: the arm's seven joints at `arm`, the gripper at `gripper_deg`."""
        msg = ArmPose()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = "gripper_roundtrip"
        msg.is_left = self.arm_sides[0] == "left"
        msg.shoulder.position = arm[0:3]
        msg.elbow.position = arm[3:5]
        msg.wrist.position = arm[5:7]
        msg.include_gripper = True
        msg.gripper_position = jc.gripper_position(self.joint_map[gripper_id], gripper_deg)
        self.pubs[0].publish(msg)
        self.requested[gripper_id] = gripper_deg  # telemetry


def calculate_velocity(distance, duration):
    """Peak deg/s of a cosine ramp: pi/2 times the average speed, at the midpoint."""
    return math.pi / 2 * abs(distance) / duration


def preflight(node, topic, gripper_id, arm_ids):
    """Wait for feedback and check who is on the topic; exits if it is not safe to start."""
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end and not all(m in node.feedback for m in [gripper_id] + arm_ids):
        rclpy.spin_once(node, timeout_sec=0.05)

    me = node.get_name()
    others = {i.node_name for i in node.get_publishers_info_by_topic(topic)} - {me}
    if others:
        sys.exit(f"something else is publishing {topic} ({', '.join(sorted(others))}): stop it first")
    if not {i.node_name for i in node.get_subscriptions_info_by_topic(topic)} - {me}:
        sys.exit(f"nobody subscribes to {topic}: start joint_command")
    if gripper_id not in node.feedback:
        sys.exit(f"no feedback from the gripper (motor {gripper_id}): is it powered, can_node up?")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--side", required=True, choices=["left", "right"])
    ap.add_argument("--offset", required=True, type=float,
                    help="degrees relative to where the gripper is now (positive = close)")
    ap.add_argument("--duration", required=True, type=float, help="seconds for each ramp")
    ap.add_argument("--max-track-err", type=float, default=8.0,
                    help="deg between measured and joint_command's setpoint before failing "
                         "(default 8)")
    ap.add_argument("--motor-cmd-topic", default="/interfacing/motorCMD",
                    help="where joint_command publishes MotorCmd (a dry-run topic for a dry run)")
    ap.set_defaults(limb="arm", mapping=None, actuators=None)  # what resolve_config reads
    args = ap.parse_args(argv)
    if args.duration <= 0 or args.offset == 0:
        sys.exit("--duration must be > 0 and --offset non-zero")

    # --- config: the gripper's motor id and limits ----------------------------------------
    calibration, actuators = resolve_config(args)
    block = jc.load_joint_safety(actuators, args.side)[1].get(GRIPPER)
    if block is None or not block["active"]:
        sys.exit(f"{args.side} {GRIPPER} has no active block in {actuators}: joint_command does "
                 f"not drive it")
    joint_map = jc.load_joint_map(calibration, args.side)
    gripper_id = next((m for m, info in joint_map.items() if info["name"] == GRIPPER), None)
    if gripper_id is None:
        sys.exit(f"{args.side} {GRIPPER} is not in {calibration}")
    closed = joint_map[gripper_id]["upper"]
    if not joint_map[gripper_id]["calibrated"] or not 0 < closed < math.inf:
        sys.exit(f"{args.side} {GRIPPER} is not calibrated in {calibration}")
    arm_ids = sorted((m for m, info in joint_map.items() if info["slot"] is not None),
                     key=lambda m: joint_map[m]["slot"])

    vmax = float(block["velocity_max"] or 0.0)
    velocity = calculate_velocity(args.offset, args.duration)
    if velocity > vmax:
        sys.exit(f"peak speed would be {velocity:.1f} deg/s, over the gripper's velocity_max "
                 f"{vmax:g}: use --duration {math.pi / 2 * abs(args.offset) / vmax:.1f} or more"
                 if vmax > 0 else f"{GRIPPER} has no velocity_max in {actuators}")

    topic = jc.arm_pose_topic(args.side)
    presses = {"n": 0}

    def on_signal(_signum, _frame):
        presses["n"] += 1  # only count: the loop decides what to do

    log = RunFolder(label=f"gripper-{args.side}", source="ros", root=default_run_root("roundtrip"),
                    meta={"tool": "gripper_roundtrip.py", "request": vars(args)})
    outcome, reason = "refused", None
    rclpy.init()
    node = GripperNode(joint_map, log, RATE_HZ, [args.side], "arm", args.motor_cmd_topic)
    try:
        preflight(node, topic, gripper_id, arm_ids)

        # --- origin and target --------------------------------------------------------------
        silent = [m for m in arm_ids if m not in node.feedback]
        arm = [0.0 if m in silent else node.measured(m) for m in arm_ids]  # 0 = placeholder
        origin = node.measured(gripper_id)
        target = origin + args.offset
        # joint_command takes a position in [0, closed]; outside it, hold itself would move.
        if not -SEED_TOLERANCE_DEG <= origin <= closed + SEED_TOLERANCE_DEG:
            sys.exit(f"gripper is at {origin:+.1f}, outside [0, {closed:g}]: recalibrate it")
        if not 0 <= target <= closed:
            sys.exit(f"target {target:+.1f} is outside [0, {closed:g}] (gripper is at "
                     f"{origin:+.1f})")
        ramp_s = profile_time([origin], [target], [velocity], 0.5)
        print(f"gripper (motor {gripper_id}): {origin:+.1f} -> {target:+.1f} -> {origin:+.1f} deg, "
              f"{ramp_s:.1f} s each way, peak {velocity:.1f} deg/s\n"
              f"  HARDWARE E-STOP within reach.")

        # After rclpy.init, whose own handler would shut ROS down on the first Ctrl-C.
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)

        # --- the state machine ----------------------------------------------------------------
        # phase -> (next phase, where it goes, how long it takes)
        next_phase = {
            "hold": ("ramp", target, ramp_s),
            "ramp": ("dwell", target, DWELL_S),
            "dwell": ("return", origin, ramp_s),
            "return": ("rest", origin, REST_S),
            "failing": ("rest", origin, REST_S),
        }
        state = {"pose": origin}

        def enter(phase, to, dur):
            # "from" is the pose right now, so no transition can make the gripper jump.
            state.update({"phase": phase, "t0": time.monotonic(), "from": state["pose"],
                          "to": to, "dur": dur})
            node.phase = phase  # telemetry label
            print(f"[{phase}] {dur:.1f} s", flush=True)

        def fail(why):
            nonlocal reason
            reason = why
            print(f"FAILING: {why}; going back to the origin", flush=True)
            enter("failing", origin, profile_time([state["pose"]], [origin], [velocity], 0.5))

        enter("hold", origin, HOLD_S)
        t_next = time.monotonic()
        while True:
            # 1. publish this tick's pose
            alpha = min((time.monotonic() - state["t0"]) / state["dur"], 1.0)
            state["pose"] = state["from"] + (state["to"] - state["from"]) * cosine(alpha)
            node.publish_gripper(arm, gripper_id, state["pose"])

            # 2. stop now?
            phase = state["phase"]
            measured = node.measured(gripper_id)
            setpoint = node.setpoints.get(gripper_id)
            driven = gripper_id in node.mit_cmd  # joint_command's last frame had stiffness
            if presses["n"] >= 2:
                raise Stop("Ctrl-C twice")
            if time.monotonic() - node.fb_time[gripper_id] > FEEDBACK_TIMEOUT_S:
                raise Stop("lost the gripper's feedback")
            woke = [m for m in silent if m in node.setpoints]
            if woke:  # it would be driven to the 0.0 placeholder
                raise Stop(f"joint_command is commanding motor(s) {woke}, silent at the start")
            if phase != "hold" and not driven:
                raise Stop("joint_command stopped driving the gripper (MIT fault? see its log)")

            # 3. change state?
            if phase not in ("failing", "rest") and presses["n"] == 1:
                fail("Ctrl-C")
            elif phase in ("ramp", "dwell", "return") and \
                    abs(measured - setpoint) > args.max_track_err:
                fail(f"tracking error {measured - setpoint:+.1f} deg")
            elif alpha >= 1.0:
                if phase == "hold" and (not driven or
                                        abs(setpoint - measured) > SEED_TOLERANCE_DEG):
                    raise Stop(f"before any motion: joint_command's setpoint "
                               f"({setpoint if driven else 'none'}) does not match the measured "
                               f"pose ({measured:+.1f})")
                if phase == "dwell":
                    print(f"  at target, error {measured - target:+.2f} deg", flush=True)
                if phase == "rest":
                    break
                enter(*next_phase[phase])

            # 4. wait for the next tick, running the ROS callbacks meanwhile
            t_next += 1.0 / RATE_HZ
            while (remaining := t_next - time.monotonic()) > 0:
                rclpy.spin_once(node, timeout_sec=remaining)

        print(f"final error from origin {node.measured(gripper_id) - origin:+.2f} deg")
        outcome = "failed" if reason else "completed"
    except Stop as e:
        outcome, reason = "aborted", str(e)
    finally:
        run_dir = log.close(outcome, abort_reason=reason)
        node.destroy_node()
        rclpy.shutdown()
        print(f"outcome: {outcome}" + (f" -- {reason}" if reason else ""))
        print(f"Telemetry: {run_dir}")
    return 0 if outcome == "completed" else 2


if __name__ == "__main__":
    sys.exit(main())
