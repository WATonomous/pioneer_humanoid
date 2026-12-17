"""Quest controller -> one real arm (pioneer_bimanual_arm_8dof: 7 joints + gripper), through joint_command.

Dry run by default: subscribes to /interfacing/motorFeedback and serves the headset page, but never creates a
publisher, so it cannot move the arm. It shows the IK's targets next to the measured angles.

--live launches joint_command in its container (refused if anything else is commanding the motors), then:
(--man: you start and stop joint_command yourself; --live waits for it and never touches it.)

  CHECK  nothing is published. Enter starts SLOW once the gate passes: every active joint calibrated, with fresh
         feedback and inside the IK's range (calibrated limits and URDF limits, elbow >= 10 deg bent: the IK would
         move a joint outside it back on its own); the Quest controller tracked; the trigger within GRIP_TOL of the
         measured gripper. If you answered y to "Start at home?", Enter starts HOME instead, on a looser gate:
         every active joint calibrated, with fresh feedback and inside its calibrated limits (so the elbow may
         start straight), and the gripper with feedback. The Quest is not needed until SLOW.
  HOME   (only if you answered y to "Start at home?", asked at --live start) every active joint ramps from its
         measured angle to home at --home-rate deg/s and holds there; the gripper holds where it was measured.
         Home is the IK's rest pose (DEFAULT_JOINT_POS: upper arm hanging, elbow 90 deg, forearm forward), moved
         HOME_MARGIN_DEG inside the IK range where that range excludes it or comes within the margin. The forearm
         swings up in front on the way: nothing checks for a table there. Enter starts SLOW once the ramp is done
         and the CHECK gate passes again.
  SLOW   the IK restarts from the arm's pose measured after Enter, every joint capped at --slow-rate deg/s.
         Enter: LIVE.
  LIVE   the --joint-speed / --elbow-speed / --wrist-speed caps, each cut to that joint's velocity_max in
         arm_actuators.yaml. Enter: back to SLOW.

Lost feedback on an active joint (or the gripper) freezes the IK and keeps republishing the last command, so
joint_command does not time out; LIVE drops to SLOW. When feedback returns, control re-anchors at the measured pose.
Left Y re-anchors too (there is no scene to reset).

Every angle is in the URDF frame, which is the command frame ArmPose and joint_command use (joint_config.py):
measured = zero_offset + motor / direction. joint_command still clamps, rate-limits and runs the MIT watchdog.

Run in the `simulation_mj` container while `interfacing` is up and the arm is powered. On the host:
`adb reverse tcp:8444 tcp:8444`, then open http://localhost:8444/ in Meta Browser.

    python3 src/teleop/quest_controller_teleop/real/real_arm.py --arm right [--live]
"""
from __future__ import annotations

import argparse
import math
import queue
import sys
import termios
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[2]   # real -> quest_controller_teleop -> teleop -> src
sys.path.insert(0, str(_SRC / "interfacing" / "can" / "scripts"))   # joint_config
sys.path.insert(0, str(_SRC / "pioneer_humanoid"))
sys.path.insert(0, str(_HERE.parent))   # the simulator-independent controller modules

from joint_config import (arm_pose_topic, find_actuators, find_calibration, gripper_position,  # noqa: E402
                          joint_safety, load_joint_map, load_joint_safety, motor_to_cmd_deg)
from pioneer_humanoid.arm_8dof_params import DEFAULT_JOINT_POS, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS  # noqa: E402
from scene_driver import ControllerSceneDriver, add_controller_args, check_controller_args  # noqa: E402

CONTROL_DT = 0.02        # s: joint_command's control_rate_hz (50); faster only adds filter lag
MAX_DT_S = 0.1           # a stall (GC, slow terminal) must not turn into one big IK step
STALE_AFTER_S = 0.5      # feedback older than this counts as lost (as the leader teleop)
QUEST_FRESH_S = 0.2      # controller input older than this pauses the arm (as scene_driver.py)
FEEDBACK_WAIT_S = 5.0
GRIP_TOL = 0.1           # gripper position, 0 open .. 1 closed
SLOW_RATE_DEG_S = 15.0
HOME_RATE_DEG_S = 5.0    # HOME's ramp, as the leader teleop's --home-rate
HOME_MARGIN_DEG = 3.0    # home sits this far inside the IK range, so sagging there cannot fail the SLOW gate
GRIPPER_JOINT = "gripper.open_close"
PRINT_PERIOD_S = 0.2
JOINT_COMMAND_LOG = "/tmp/joint_command.log"
JOINT_COMMAND_WAIT_S = 10.0

CHECK, HOME, SLOW, LIVE = "CHECK", "HOME", "SLOW", "LIVE"


@dataclass
class Arm:
    """One arm as joint_command loads it, in ArmPose slot order (= the IK's joint order)."""

    side: str
    urdf_joints: list[str]
    joints: list[dict]          # load_joint_map entries plus motor_id
    grip_id: int | None
    grip_info: dict | None
    active: set[str]            # joints joint_command drives (arm_actuators.yaml `active`)
    grip_active: bool
    vmax_deg_s: list[float]     # each joint's velocity_max


def load_arm(side: str, mapping: Path, actuators: Path | None) -> Arm:
    joint_map = load_joint_map(mapping, side)
    joints: list[dict | None] = [None] * 7
    grip_id = None
    for motor_id, info in joint_map.items():
        if info["slot"] is not None:
            joints[info["slot"]] = dict(info, motor_id=motor_id)
        elif info["name"] == GRIPPER_JOINT:
            grip_id = motor_id
    missing = [slot for slot, j in enumerate(joints) if j is None]
    if missing:
        raise SystemExit(f"{mapping}: no {side}-arm motor for ArmPose slots {missing}")
    _, blocks = load_joint_safety(actuators, side)
    safety = [joint_safety(actuators, side, j["name"]) for j in joints]
    return Arm(
        side=side,
        urdf_joints={"left": LEFT_ARM_JOINTS, "right": RIGHT_ARM_JOINTS}[side],
        joints=joints,
        grip_id=grip_id,
        grip_info=joint_map.get(grip_id),
        active={j["name"] for j, s in zip(joints, safety) if s.get("active") is not False},
        # joint_command drives the gripper only if it has a block of its own.
        grip_active=grip_id is not None and GRIPPER_JOINT in blocks and blocks[GRIPPER_JOINT].get("active") is not False,
        vmax_deg_s=[float(s.get("velocity_max") or 0.0) for s in safety],
    )


def teleop_limits(base: np.ndarray, arm: Arm, pin: np.ndarray) -> np.ndarray:
    """The IK's range per joint (rad, (7, 2)): base (URDF + the driver's elbow rule) within the calibrated limits
    joint_command clamps to. An inactive joint is pinned where it is, so the IK never counts on it moving."""
    limits = base.copy()
    for i, j in enumerate(arm.joints):
        if j["name"] not in arm.active:
            limits[i] = pin[i]
        elif j["limit_range"]:
            limits[i, 0] = max(limits[i, 0], math.radians(j["lower"]))
            limits[i, 1] = min(limits[i, 1], math.radians(j["upper"]))
    return limits


def home_pose(rest: np.ndarray, limits: np.ndarray) -> np.ndarray:
    """HOME's goal (rad): the IK's rest pose, at least HOME_MARGIN_DEG inside the IK range (limits, from
    teleop_limits). An inactive joint's range is its pin, so it stays there."""
    margin = np.minimum(math.radians(HOME_MARGIN_DEG), (limits[:, 1] - limits[:, 0]) / 2)
    return np.clip(rest, limits[:, 0] + margin, limits[:, 1] - margin)


def measured(arm: Arm, fresh: dict[int, float], pin: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(the 7 joint angles for the IK, rad; active joints without usable feedback). A joint without feedback takes
    its pin: for an inactive joint that is where it was last measured (or home)."""
    q, missing = pin.copy(), []
    for i, j in enumerate(arm.joints):
        deg = fresh.get(j["motor_id"]) if j["calibrated"] else None
        if deg is not None:
            q[i] = math.radians(deg)
        elif j["name"] in arm.active:
            missing.append(j["name"])
    return q, missing


def gate_failures(arm: Arm, fresh: dict[int, float], q: np.ndarray, limits: np.ndarray,
                  trigger: float | None, real_grip: float | None) -> list[str]:
    """Why SLOW may not start yet; empty when it may. Inactive joints are not driven, so skipped."""
    out = []
    for i, j in enumerate(arm.joints):
        name = j["name"]
        if name not in arm.active:
            continue
        if not j["calibrated"]:
            out.append(f"{name}: not calibrated (null direction / zero_offset in arm_calibration.yaml)")
        elif j["motor_id"] not in fresh:
            out.append(f"{name}: no feedback")
        elif not limits[i, 0] <= q[i] <= limits[i, 1]:
            lo, hi = np.degrees(limits[i])
            out.append(f"{name}: {math.degrees(q[i]):+.1f} deg outside the IK range [{lo:.1f}, {hi:.1f}]; "
                       "move it inside, or the IK moves it there on its own")
    if trigger is None:
        out.append(f"Quest: headset or {arm.side} controller not tracked")
    if arm.grip_active:
        if real_grip is None:
            out.append("gripper: no feedback")
        elif not math.isfinite(real_grip):
            out.append("gripper: not calibrated (arm_calibration.yaml)")
        elif trigger is not None and abs(trigger - real_grip) > GRIP_TOL:
            out.append(f"gripper: trigger {trigger:.2f}, measured {real_grip:.2f}: match them within {GRIP_TOL:g}")
    return out


def home_gate_failures(arm: Arm, fresh: dict[int, float], q: np.ndarray, real_grip: float | None) -> list[str]:
    """Why HOME may not start yet; empty when it may. HOME does not run the IK, so the IK range (elbow >= 10 deg) and
    the Quest wait for SLOW's gate: the joints must only be inside the calibrated limits joint_command clamps to
    (a target clamped there would jump), and the gripper, which HOME holds where it is measured, must report."""
    out = []
    for i, j in enumerate(arm.joints):
        name = j["name"]
        if name not in arm.active:
            continue
        if not j["calibrated"]:
            out.append(f"{name}: not calibrated (null direction / zero_offset in arm_calibration.yaml)")
        elif j["motor_id"] not in fresh:
            out.append(f"{name}: no feedback")
        elif j["limit_range"] and not j["lower"] <= math.degrees(q[i]) <= j["upper"]:
            out.append(f"{name}: {math.degrees(q[i]):+.1f} deg outside its calibrated limits "
                       f"[{j['lower']:.1f}, {j['upper']:.1f}]: recalibrate it")
    if arm.grip_active:
        if real_grip is None:
            out.append("gripper: no feedback")
        elif not math.isfinite(real_grip):
            out.append("gripper: not calibrated (arm_calibration.yaml)")
    return out


def quest_trigger(driver: ControllerSceneDriver, side: str) -> float | None:
    """The side's trigger (0..1) while the headset and that controller are tracked and fresh; else None."""
    with driver.shared.lock:
        packet, received = driver.shared.packet, driver.shared.received
    if (packet is None or time.monotonic() - received > QUEST_FRESH_S
            or packet["head"] is None or packet[side] is None):
        return None
    return packet[side].trigger


def arm_pose(msg_type, side: str, q_rad: np.ndarray, grip: float, include_gripper: bool):
    """ArmPose of the 7 targets (deg, URDF = command frame) and the gripper (0 open .. 1 closed)."""
    msg = msg_type()
    msg.name = "quest_controller_teleop"
    msg.is_left = side == "left"
    q = [math.degrees(float(a)) for a in q_rad]
    msg.shoulder.position, msg.elbow.position, msg.wrist.position = q[0:3], q[3:5], q[5:7]
    msg.include_gripper = include_gripper
    msg.gripper_position = float(grip)
    return msg


# joint_command in its watod container: as pioneer_leader_arm_teleop/real_arm.py (not imported: same module name).
def joint_command_container():
    import docker

    found = docker.from_env().containers.list(filters={"label": "com.docker.compose.service=joint_command"})
    if len(found) != 1:
        raise SystemExit(f"[ERROR] expected 1 running joint_command container, found {len(found)}. Run: ./watod up -d")
    return found[0]


def launch_joint_command(container) -> None:
    container.exec_run(["bash", "-c", "source /opt/ros/humble/setup.bash && source /opt/watonomous/setup.bash && "
                        f"exec ros2 launch joint_command joint_command.launch.py > {JOINT_COMMAND_LOG} 2>&1"],
                       detach=True)


def stop_joint_command(container) -> None:
    container.exec_run(["pkill", "-INT", "-f", "ros2 launch joint_command"])


def conflicting_nodes(node) -> set[str]:
    """Nodes already commanding the motors, plus any joint_command (even one on the dry-run topic)."""
    names = {p.node_name for p in node.get_publishers_info_by_topic("/interfacing/motorCMD")}
    return names | ({"joint_command_node"} & set(node.get_node_names()))


def joint_command_listening(node, side: str) -> bool:
    """Whether joint_command subscribes to this arm's topic. By name: telemetry_record.py subscribes too."""
    return any(s.node_name == "joint_command_node" for s in node.get_subscriptions_info_by_topic(arm_pose_topic(side)))


def format_rows(arm: Arm, fresh: dict[int, float], q_cmd: np.ndarray, limits: np.ndarray,
                trigger: float | None, grip_cmd: float, real_grip: float | None) -> list[str]:
    """One line per joint: measured, the IK's target, measured - target, the IK range."""
    lines = [f"{'joint':<16}{'real':>8}{'target':>8}{'lag':>7}{'IK range':>17}  notes", "-" * 68]
    for i, j in enumerate(arm.joints):
        real = fresh.get(j["motor_id"]) if j["calibrated"] else None
        target = math.degrees(q_cmd[i])
        lo, hi = np.degrees(limits[i])
        notes = []
        if j["name"] not in arm.active:
            notes.append("inactive (pinned)")
        elif not j["calibrated"]:
            notes.append("NOT CALIBRATED")
        elif real is None:
            notes.append("NO FEEDBACK")
        if min(target - lo, hi - target) < 1.0 and j["name"] in arm.active:
            notes.append("at IK limit")
        lines.append(f"{j['name']:<16}{'---' if real is None else f'{real:+.1f}':>8}{target:+8.1f}"
                     f"{'---' if real is None else f'{real - target:+.1f}':>7}{f'[{lo:+.0f}, {hi:+.0f}]':>17}  "
                     + " ".join(notes))
    if arm.grip_info is not None:
        lines.append(f"{'gripper (0..1)':<16}{'---' if real_grip is None else f'{real_grip:+.2f}':>8}{grip_cmd:+8.2f}"
                     f"{'':>7}{'':>17}  trigger {'---' if trigger is None else f'{trigger:.2f}'}"
                     f"{'' if arm.grip_active else '  inactive'}")
    return lines


def run() -> None:
    parser = argparse.ArgumentParser(description="Quest controller -> one real arm: a dry run (publishes nothing) "
                                                 "unless --live (CHECK -> SLOW -> LIVE, Enter to advance).")
    parser.add_argument("--arm", choices=("left", "right"), required=True, help="the real arm to drive")
    parser.add_argument("--live", action="store_true",
                        help="launch joint_command and publish /arm/<side>/joint_targets after the gate and Enter")
    parser.add_argument("--man", action="store_true",
                        help="with --live: don't launch or stop joint_command; use the one you started yourself")
    parser.add_argument("--arm-calibration", default=None,
                        help="the real arm's arm_calibration.yaml (default: auto, as joint_command)")
    parser.add_argument("--slow-rate", type=float, default=SLOW_RATE_DEG_S,
                        help=f"SLOW phase: max deg/s per joint (default {SLOW_RATE_DEG_S:g})")
    parser.add_argument("--home-rate", type=float, default=HOME_RATE_DEG_S,
                        help=f"HOME phase (if you answer y): deg/s per joint (default {HOME_RATE_DEG_S:g})")
    add_controller_args(parser)
    parser.set_defaults(controller_frame="base")   # no view camera here: the upright robot base frame
    args = parser.parse_args()
    check_controller_args(parser, args)
    if args.man and not args.live:
        parser.error("--man needs --live")
    if args.controller_frame != "base":
        parser.error("--controller-frame camera aligns with a sim camera; the real arm uses base")

    side = args.arm
    mapping = find_calibration(args.arm_calibration)
    actuators = find_actuators(None)
    arm = load_arm(side, mapping, actuators)
    # SLOW and HOME must be slower than every active joint's own velocity_max, or they are not the limit.
    for j, vmax in zip(arm.joints, arm.vmax_deg_s):
        for flag, rate in (("--slow-rate", args.slow_rate), ("--home-rate", args.home_rate)):
            if j["name"] in arm.active and not 0.0 < rate <= vmax:
                parser.error(f"{flag} must be in (0, {vmax:g}], the {side} {j['name']}'s velocity_max")

    driver = ControllerSceneDriver.from_args(args, {side: arm.urdf_joints})
    solver = driver.solvers[side]
    base_limits = solver.limits.copy()   # URDF + the driver's elbow rule
    # The IK plans at most as fast as joint_command lets each joint move, so the slowest layer is the one that plans.
    live_caps = np.minimum(solver.velocity, np.radians(arm.vmax_deg_s))
    slow_caps = np.minimum(math.radians(args.slow_rate), live_caps)
    home = np.array([DEFAULT_JOINT_POS[n] for n in arm.urdf_joints])

    print(f"{side} arm, {'LIVE once the gate passes' if args.live else 'DRY RUN (read-only)'}. "
          f"mapping: {mapping}, actuators: {actuators}")
    for i, j in enumerate(arm.joints):
        cut = " (cut to velocity_max)" if live_caps[i] < solver.velocity[i] else ""
        print(f"  {arm.urdf_joints[i]:<20} -> {j['name']:<12} id {j['motor_id']:>3}  direction {j['direction']:+g}  "
              f"LIVE cap {math.degrees(live_caps[i]):.0f} deg/s{cut}"
              f"{'' if j['name'] in arm.active else '  (inactive)'}{'' if j['calibrated'] else '  NOT CALIBRATED'}")
    print(f"  gripper id {arm.grip_id}{'' if arm.grip_active else '  (inactive)'}", flush=True)

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    from common_msgs.msg import ArmPose, MotorFeedback

    by_id = {j["motor_id"]: j for j in arm.joints}
    if arm.grip_id is not None:
        by_id[arm.grip_id] = arm.grip_info
    lock = threading.Lock()
    real_cmd: dict[int, float] = {}
    last_seen: dict[int, float] = {}

    def on_feedback(msg: MotorFeedback) -> None:
        motor_id = int(msg.motor_id)
        info = by_id.get(motor_id)
        if info is None:
            return
        cmd = motor_to_cmd_deg(info, float(msg.position))
        if info["name"] == GRIPPER_JOINT:   # kept as position 0..1, the arm joints as degrees
            cmd = gripper_position(info, cmd) if info["calibrated"] else float("nan")
        with lock:
            real_cmd[motor_id] = cmd
            last_seen[motor_id] = time.monotonic()

    def fresh_real() -> dict[int, float]:
        now = time.monotonic()
        with lock:
            return {i: q for i, q in real_cmd.items() if now - last_seen[i] <= STALE_AFTER_S}

    rclpy.init()
    # No publisher until SLOW starts, so CHECK and the dry run cannot command a motor.
    node = Node("quest_arm_real_teleop")
    qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=50)
    node.create_subscription(MotorFeedback, "/interfacing/motorFeedback", on_feedback, qos)
    # An executor we can stop: a bare rclpy.spin thread still running at exit aborts the interpreter (core dump).
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    keys: queue.Queue[str] = queue.Queue()

    def read_keys() -> None:
        for line in sys.stdin:
            keys.put(line.strip().lower())
        keys.put("eof")

    container = None
    started = published = False
    pub = None
    try:
        driver.start_thread()   # this (main) thread owns the driver from here: update, solve and close
        if args.live:
            if not args.man:
                container = joint_command_container()
            time.sleep(1.0)   # ROS discovery, so the check below sees everyone
            others = conflicting_nodes(node)
            if args.man:
                others.discard("joint_command_node")   # the one you started (it publishes motorCMD too)
            if others:
                raise SystemExit(f"[ERROR] already running: {', '.join(sorted(others))}. Stop it first.")
            if not args.man:
                started = True   # before launching, so a half-failed launch is still stopped
                launch_joint_command(container)
            deadline = time.monotonic() + JOINT_COMMAND_WAIT_S
            while not joint_command_listening(node, side):
                if time.monotonic() > deadline:
                    if args.man:
                        raise SystemExit(f"[ERROR] --man: no joint_command is listening on "
                                         f"{arm_pose_topic(side)}. Start it first.")
                    log = container.exec_run(["tail", "-n", "15", JOINT_COMMAND_LOG]).output.decode()
                    raise SystemExit(f"[ERROR] joint_command isn't listening on {arm_pose_topic(side)}. Its log:\n{log}")
                time.sleep(0.1)

        # Seed the IK from the measured pose, so the dry run's targets start where the arm is. SLOW re-measures
        # after Enter: the arm may sag or be moved while CHECK waits.
        deadline = time.monotonic() + FEEDBACK_WAIT_S
        while True:
            q_meas, missing = measured(arm, fresh_real(), home)
            if not missing:
                break
            if time.monotonic() > deadline:
                raise SystemExit(f"[ERROR] no feedback from {', '.join(missing)}; nothing was published.")
            time.sleep(CONTROL_DT)

        def restart_from(q_start: np.ndarray, grip: float | None) -> np.ndarray:
            """Restart the IK at q_start (rad), inactive joints pinned there; the gripper holds `grip` until the
            controller engages. Returns the pin."""
            solver.set_teleop_limits(teleop_limits(base_limits, arm, q_start))
            driver.reset({side: q_start})
            driver.grippers[side] = float(np.clip(grip, 0.0, 1.0)) if grip is not None and math.isfinite(grip) else 0.0
            driver.status = "Control starts from the measured arm pose once the controller is tracked."
            return q_start.copy()

        real_grip = fresh_real().get(arm.grip_id) if arm.grip_id is not None else None
        pin = restart_from(q_meas, real_grip)
        q_cmd, grip_cmd = q_meas.copy(), driver.grippers[side]
        phase, message, frozen = CHECK, "", False
        start_home, home_goal = False, None
        if args.live:
            # Asked before the key reader starts; nothing moves until HOME (after CHECK + Enter).
            preview = ", ".join(f"{j['name']} {math.degrees(h):+.0f}" for j, h in zip(arm.joints, home_pose(home, solver.limits))
                                if j["name"] in arm.active)
            answer = input(f"\nStart at home? y: after CHECK the arm ramps to home at {args.home_rate:g} deg/s and holds "
                           f"there ({preview} deg); Enter then starts SLOW. n: SLOW starts from where the arm is. [y/N]: ")
            start_home = answer.strip().lower() == "y"
        if sys.stdin.isatty():
            termios.tcflush(sys.stdin, termios.TCIFLUSH)   # nothing typed before the start counts
        threading.Thread(target=read_keys, daemon=True).start()
        redraw = sys.stdout.isatty()
        next_print = 0.0
        last_tick = next_tick = time.monotonic()

        while rclpy.ok():
            now = time.monotonic()
            dt = min(max(now - last_tick, 1e-3), MAX_DT_S)
            last_tick = now
            key = None   # one key per tick; extra ones typed meanwhile are dropped
            try:
                key = keys.get_nowait()
                while not keys.empty():
                    keys.get_nowait()
            except queue.Empty:
                pass
            if key in ("q", "eof"):
                break

            fresh = fresh_real()
            q_meas, missing = measured(arm, fresh, pin)
            real_grip = fresh.get(arm.grip_id) if arm.grip_id is not None else None
            if arm.grip_active and real_grip is None:
                missing.append("gripper")
            trigger = quest_trigger(driver, side)
            if phase == CHECK and start_home:
                failures = home_gate_failures(arm, fresh, q_meas, real_grip)
            elif phase in (CHECK, HOME):
                failures = gate_failures(arm, fresh, q_meas, solver.limits, trigger, real_grip)
            else:
                failures = []
            ramping = ([j["name"] for j, q, h in zip(arm.joints, q_cmd, home_goal) if j["name"] in arm.active and abs(q - h) > 1e-6]
                       if phase == HOME else [])

            if key == "":
                if phase == CHECK:
                    if not args.live:
                        message = "Dry run: nothing is published (--live drives the arm)."
                    elif failures:
                        message = f"Not starting {HOME if start_home else SLOW}: " + "; ".join(failures)
                    else:
                        # Start from where the arm IS now, after Enter: never from an older measurement.
                        pin = restart_from(q_meas, real_grip)
                        q_cmd, grip_cmd = q_meas.copy(), driver.grippers[side]
                        pub = node.create_publisher(ArmPose, arm_pose_topic(side), 10)
                        published = True
                        if start_home:
                            home_goal = home_pose(home, solver.limits)
                            phase, message = HOME, f"HOME: ramping to home at {args.home_rate:g} deg/s."
                        else:
                            phase, message = SLOW, f"SLOW: every joint at most {args.slow_rate:g} deg/s."
                elif phase == HOME:
                    if ramping or failures:
                        message = "Not starting SLOW: " + "; ".join(
                            ([f"still ramping: {', '.join(ramping)}"] if ramping else []) + failures)
                    else:
                        # As from CHECK: the IK starts from the pose measured now.
                        pin = restart_from(q_meas, real_grip)
                        q_cmd, grip_cmd = q_meas.copy(), driver.grippers[side]
                        phase, message = SLOW, f"SLOW: every joint at most {args.slow_rate:g} deg/s."
                elif phase == SLOW:
                    phase, message = LIVE, "LIVE."
                else:
                    phase, message = SLOW, f"Back to SLOW ({args.slow_rate:g} deg/s)."
            elif key:
                message = f"Ignored '{key}': press Enter (or q + Enter to quit)."

            if missing:
                # Freeze the IK (not only the publish), so what it plans and what was sent never drift apart.
                if not frozen:
                    driver.targets[side].lose_tracking()
                    if driver.filters[side] is not None:
                        driver.filters[side].reset()
                    frozen = True
                if phase == LIVE:
                    phase = SLOW
                message = "HOLDING (feedback lost): " + ", ".join(missing)
            else:
                if frozen:
                    frozen = False
                    message = "Feedback back: control re-anchors at the measured pose."
            if phase == HOME:
                # The ramp runs on the command, not the IK; held while feedback is lost. The gripper holds.
                if not missing:
                    q_cmd = q_cmd + np.clip(home_goal - q_cmd, -math.radians(args.home_rate) * dt,
                                            math.radians(args.home_rate) * dt)
            elif not missing:
                solver.velocity[:] = live_caps if phase == LIVE else slow_caps
                if driver.update({side: q_meas}):   # left Y: re-anchor from the command being sent
                    driver.reset({side: q_cmd})
                    driver.grippers[side] = grip_cmd
                q_cmd = driver.solve({side: q_meas}, dt)[side]
                grip_cmd = driver.grippers[side]
            if pub is not None:
                msg = arm_pose(ArmPose, side, q_cmd, grip_cmd, arm.grip_active)
                msg.header.stamp = node.get_clock().now().to_msg()
                pub.publish(msg)

            if now >= next_print:
                next_print = now + PRINT_PERIOD_S
                lines = format_rows(arm, fresh, q_cmd, solver.limits, trigger, grip_cmd, real_grip) + [""]
                diag = solver.diagnostics
                if driver.targets[side].active and diag:
                    lines.append(f"IK: wrist {diag['position_error_m'] * 100:.1f} cm, "
                                 f"{diag['orientation_error_deg']:.0f} deg from the request; "
                                 f"at limit: {diag['limited_joints'] or 'none'}")
                lines.append(f"Quest: {driver.status}")
                if phase == CHECK:
                    lines.append(("DRY RUN: nothing is published. " if not args.live else "CHECK (nothing published). ")
                                 + ("Gate: ok" if not failures else "Gate: " + "; ".join(failures))
                                 + (f". Hand on the E-stop, then Enter for {HOME if start_home else SLOW}."
                                    if args.live and not failures else ""))
                elif phase == HOME:
                    lines.append(f"HOME ({args.home_rate:g} deg/s): "
                                 + ("ramping to home." if ramping else
                                    "at home, holding. Enter for SLOW." if not failures else
                                    "at home, holding. SLOW waits for: " + "; ".join(failures)))
                elif phase == SLOW:
                    lines.append(f"SLOW ({args.slow_rate:g} deg/s): test the joints, then Enter for LIVE.")
                else:
                    lines.append("LIVE: full-speed teleop. Enter = back to SLOW.")
                lines.append("q + Enter or Ctrl-C stops (joint_command then damps the arm for 2 s; it goes limp).")
                if message:
                    lines.append(message)
                print(("\033[H\033[J" if redraw else "\n") + "\n".join(lines), flush=True)

            next_tick += CONTROL_DT
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()   # behind: don't try to catch up with a burst of ticks
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        if started:
            stop_joint_command(container)
        driver.close()
        executor.shutdown()
        spin_thread.join(1.0)
        node.destroy_node()
        rclpy.try_shutdown()
        if not published:
            print("\n[INFO] Stopped. Nothing was published.", flush=True)
        elif args.man:
            print("\n[INFO] Stopped. Your joint_command is still running: it holds the last target for its "
                  "command_timeout_sec (10 s), then sets the MIT joints to kp=0 (limp or damped). Support the arm.",
                  flush=True)
        else:
            print("\n[INFO] Stopped. joint_command damps the motors for 2 s, then the arm goes limp: support it.",
                  flush=True)


if __name__ == "__main__":
    run()
