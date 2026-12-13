import argparse
import json
import math
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT.parent), str(ROOT.parents[2] / "pioneer_humanoid")]

from pioneer_humanoid.arm_8dof_params import GRIPPER_STROKE, RIGHT_ARM_JOINTS  # noqa: E402
from pioneer_humanoid.mujoco_bimanual_arm_8dof import arm_spec, set_home  # noqa: E402
from servo_leader import (
    COUNTS_PER_RAD,
    PRESENT_POSITION_ADDRESS,
    open_port,
    open_servo_bus,
    wrapped_count_delta,
)  # noqa: E402

PORT = None
BAUD = 1_000_000
FRAME_PERIOD = 1 / 60
SERVO_IDS = dict(A=100, B=3, C=101, D=5, E=4, F=7, G=6, H=8)
LABELS = tuple(SERVO_IDS)
# Keep A-H in the original logging and key order. Model joints use a different order.
ARM_CHANNELS = np.array([LABELS.index(label) for label in "ACBDHFE"])
GRIP_CHANNEL = LABELS.index("G")
INITIAL_SIGNS = (-1, -1, 1, 1, 1, -1, 1, 1)
KEY_JOINTS = ("Shoulder pitch", "Shoulder yaw", "Shoulder roll", "Elbow flexion", "Wrist yaw", "Wrist pitch",
              "Gripper", "Forearm roll")
GRIPPER_OPEN_DEG = -7.0
GRIPPER_CLOSED_DEG = 34.0
DEFAULT_REFERENCE = ROOT / "right_arm_reference.json"
LOCAL_REFERENCE = ROOT / "right_arm_reference.local.json"
LOCAL_FLIPS = ROOT / "right_arm_flips.local.json"


def detected_port():
    """Return the requested port, or the first Linux LeaderArm-style USB serial node."""
    if PORT:
        return PORT
    by_id = Path("/dev/serial/by-id")
    if by_id.is_dir():
        devices = sorted(str(path.resolve()) for path in by_id.iterdir())
        if devices:
            return devices[0]
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*"):
        devices = sorted(Path("/dev").glob(Path(pattern).name))
        if devices:
            return str(devices[0])
    return None


def read_positions(servo):
    values = []
    for servo_id in SERVO_IDS.values():
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values


def apply_targets(data, angles, signs, home, arm_ids, finger_ids):
    signed = angles * signs
    data.qpos[arm_ids] = home + signed[ARM_CHANNELS]
    grip_deg = math.degrees(signed[GRIP_CHANNEL])
    span = GRIPPER_CLOSED_DEG - GRIPPER_OPEN_DEG
    closure = float(np.clip((grip_deg - GRIPPER_OPEN_DEG) / span, 0.0, 1.0))
    data.qpos[finger_ids] = closure * GRIPPER_STROKE
    return closure


def run():
    model = arm_spec().compile()
    data = mujoco.MjData(model)
    set_home(model, data)
    arm_ids = [model.joint(name).qposadr[0] for name in RIGHT_ARM_JOINTS]
    finger_ids = [model.joint(name).qposadr[0] for name in ("right_gripper", "right_gripper_mimic")]
    home = data.qpos[arm_ids].copy()
    signs = np.array(INITIAL_SIGNS)
    saved_flips = json.loads(LOCAL_FLIPS.read_text(encoding="utf-8")) if LOCAL_FLIPS.is_file() else []
    for label in saved_flips:
        signs[LABELS.index(label)] *= -1
    reference_file = LOCAL_REFERENCE if LOCAL_REFERENCE.is_file() else DEFAULT_REFERENCE
    reference = json.loads(reference_file.read_text(encoding="utf-8"))
    offsets = np.zeros(len(LABELS), dtype=int)
    angles = np.zeros(len(LABELS))
    previous = [None] * len(LABELS)
    confirmations = np.zeros(len(LABELS), dtype=int)
    last_good = np.full(len(LABELS), -np.inf)
    events = []
    port = servo = None
    active_port = None
    retry_at = 0.0
    last_status = None
    trace_message = "Press R with the LeaderArm in its default pose"
    recenter = False
    next_overlay = 0.0

    def on_key(key):
        if key == ord("R") or ord("1") <= key <= ord("8"):
            events.append(key)

    mujoco.mj_forward(model, data)

    record = (ROOT / "joint_sweep.csv").open("w", encoding="utf-8", buffering=1)
    record.write("time,A,B,C,D,E,F,G,H\n")
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = (data.body("right_link1").xpos + data.body("right_link7").xpos) / 2
                viewer.cam.distance = 1.24
                viewer.cam.azimuth = 142
                viewer.cam.elevation = -15
                viewer.opt.geomgroup[3] = 0
            print(f"Pioneer 8-DOF right-arm viewer open. Encoder reference: {reference_file.name}", flush=True)
            started = time.monotonic()
            next_report = started + 1
            while viewer.is_running():
                now = time.monotonic()
                if port is None and now >= retry_at:
                    retry_at = now + 2
                    port_name = detected_port()
                    if port_name is None:
                        print("Waiting for LeaderArm USB serial device (/dev/ttyACM* or /dev/ttyUSB*)...", flush=True)
                    else:
                        try:
                            candidate, reader = open_servo_bus(port_name)
                            open_port(candidate, port_name, BAUD)
                            port, servo = candidate, reader
                            active_port = port_name
                            print(f"{active_port} read-only encoder connection open.", flush=True)
                        except (OSError, RuntimeError) as error:
                            print(str(error).splitlines()[0], flush=True)

                while events:
                    key = events.pop(0)
                    if key == ord("R"):
                        recenter = True
                    else:
                        i = key - ord("1")
                        signs[i] *= -1
                        label = LABELS[i]
                        if label in saved_flips:
                            saved_flips.remove(label)
                        else:
                            saved_flips.append(label)
                        LOCAL_FLIPS.write_text(json.dumps(saved_flips) + "\n", encoding="utf-8")
                        trace_message = f"Reversed {KEY_JOINTS[i]} (ch {label}, ID {SERVO_IDS[label]})"
                        print(f"Flipped encoder {label} (ID {SERVO_IDS[label]}). Saved flips: {saved_flips}", flush=True)

                if servo is not None:
                    try:
                        readings = read_positions(servo)
                    except (OSError, RuntimeError) as error:
                        print(f"Serial read interrupted: {error}", flush=True)
                        port.closePort()
                        port = servo = None
                        active_port = None
                    else:
                        record.write(",".join([f"{now-started:.4f}", *("" if value is None else str(value) for value in readings)]) + "\n")
                        if recenter and all(value is not None for value in readings):
                            reference = dict(zip(map(str, SERVO_IDS.values()), readings))
                            temporary = LOCAL_REFERENCE.with_suffix(".tmp")
                            temporary.write_text(json.dumps(reference, indent=2) + "\n", encoding="utf-8")
                            temporary.replace(LOCAL_REFERENCE)
                            offsets.fill(0)
                            angles.fill(0)
                            previous[:] = readings
                            recenter = False
                            trace_message = "Captured the current pose as default"
                            print(trace_message, flush=True)
                        for i, value in enumerate(readings):
                            if value is None:
                                continue
                            if previous[i] is None:
                                servo_id = str(SERVO_IDS[LABELS[i]])
                                offsets[i] = wrapped_count_delta(value, reference.get(servo_id, value))
                                angles[i] = offsets[i] / COUNTS_PER_RAD
                            else:
                                offsets[i] += wrapped_count_delta(value, previous[i])
                            previous[i] = value
                            last_good[i] = now
                            confirmations[i] += 1

                angles += 0.35 * (offsets / COUNTS_PER_RAD - angles)
                with viewer.lock():
                    closure = apply_targets(data, angles, signs, home, arm_ids, finger_ids)
                    mujoco.mj_forward(model, data)
                ready = tuple(label for label, last in zip(LABELS, last_good) if now - last < 0.5)
                if ready != last_status or now >= next_overlay:
                    port_status = active_port or PORT or "auto USB (waiting)"
                    names = ["Right LeaderArm", "Key / joint / ID"]
                    values = [f"{port_status}  ({len(ready)}/8 live)", "Raw / offset"]
                    for i, (label, joint) in enumerate(zip(LABELS, KEY_JOINTS)):
                        names.append(f"{i + 1}  {joint} [{SERVO_IDS[label]}]")
                        values.append(f"{previous[i]:4d}  {math.degrees(angles[i]):+6.1f} deg" if label in ready else "Offline")
                    names.extend(("Grip closure", "R: set default pose", "1-8: reverse a channel"))
                    values.extend((f"{closure:.0%}", trace_message, ""))
                    viewer.set_texts((100, None, "\n".join(names), "\n".join(values)))
                    if ready != last_status:
                        live = ", ".join(ready) or "none"
                        print(f"Live encoders: {live}; missing: {', '.join(label for label in LABELS if label not in ready) or 'none'}.", flush=True)
                    last_status = ready
                    next_overlay = now + 0.25
                if now >= next_report:
                    position = np.round(np.degrees(data.qpos[arm_ids]), 1).tolist()
                    print(f"{now - started:.1f}s | good reads by A-H: {confirmations.tolist()} | "
                          f"encoder deltas: {offsets.tolist()} | right joints deg: {position} | grip: {closure:.0%}",
                          flush=True)
                    next_report = now + 8
                viewer.sync()
                time.sleep(max(0, FRAME_PERIOD - (time.monotonic() - now)))
    finally:
        record.close()
        if port is not None:
            port.closePort()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", help="serial port (default: auto-detect /dev/ttyACM* or /dev/ttyUSB*)")
    parser.add_argument("--wrist-servo-id", type=int, default=SERVO_IDS["H"], help="override the wrist/forearm-roll encoder ID")
    args = parser.parse_args()
    PORT = args.port
    value = args.wrist_servo_id
    if not 0 <= value < 254 or value in (servo_id for label, servo_id in SERVO_IDS.items() if label != "H"):
        parser.error("the wrist/forearm-roll encoder ID must be unassigned and between 0 and 253")
    SERVO_IDS["H"] = value
    with (
        Path(__file__).with_suffix(".log").open("w", encoding="utf-8", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        try:
            run()
        except Exception:  # noqa: BLE001 - preserve the full traceback in the background viewer log
            traceback.print_exc()
            sys.exit(1)
