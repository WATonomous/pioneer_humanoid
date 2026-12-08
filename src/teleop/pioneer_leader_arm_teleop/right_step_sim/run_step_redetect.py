import argparse
import json
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from build_step_sim_8 import ARM_NAMES, FINGER_NAMES, FINGER_TRAVEL, ROOT
from leader_mapping import DEFAULT_SIGNS
from servo_leader import (
    COUNTS_PER_RAD,
    PRESENT_POSITION_ADDRESS,
    open_port,
    open_servo_bus,
    wrapped_count_delta,
)
from servo_leader import (
    SERVO_IDS as BASE_SERVO_IDS,
)

PORT = None
BAUD = 1_000_000
FRAME_PERIOD = 1 / 35
SERVO_IDS = dict(BASE_SERVO_IDS, H=8)
LABELS = tuple(SERVO_IDS)
# Sim joint order -> encoder channel: shoulder pitch A, roll C, yaw B,
# elbow D, forearm yaw H, wrist pitch F, wrist roll E.
ARM_CHANNELS = np.array([0, 2, 1, 3, 7, 5, 4])
GRIP_CHANNEL = 6
GRIPPER_FULL_TRAVEL_COUNTS = round(41.5 / 360 * 4096)
INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")[:6]] + [1, 1]
# Key 1-8 -> channel A-H -> joint (right arm).
KEY_JOINTS = ("Sh pitch", "Bicep yaw", "Sh roll", "Bicep pitch", "Wrist roll", "Wrist pitch", "Gripper", "Forearm yaw")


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


def startup_signs():
    return np.array(INITIAL_SIGNS)


def read_positions(servo):
    values = []
    for servo_id in SERVO_IDS.values():
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values


def apply_targets(data, offsets, signs, arm_ids, finger_ids):
    desired = offsets[ARM_CHANNELS] * signs[ARM_CHANNELS] / COUNTS_PER_RAD
    # Joint-check mode is a direct encoder visualization: do not engage-gate or clamp targets.
    targets = desired
    # This is an uncalibrated joint-check viewer. Treat the startup pose as open and
    # accept gripper motion in either encoder direction so a reversed servo cannot be
    # hidden by the production mapper's open-end clamp.
    closure = float(np.clip(abs(offsets[GRIP_CHANNEL]) / GRIPPER_FULL_TRAVEL_COUNTS, 0.0, 1.0))
    data.qpos[arm_ids] += 0.4 * (targets - data.qpos[arm_ids])
    data.qpos[finger_ids] += 0.4 * (closure * FINGER_TRAVEL - data.qpos[finger_ids])
    return closure


def run():
    cad_model = ROOT / "1108_arm_iso_right_8.xml"
    model_path = cad_model if (ROOT / "stl_8" / "arm_1.stl").is_file() else ROOT / "right_arm_fallback.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    arm_ids = [model.joint(name).qposadr[0] for name in ARM_NAMES]
    finger_ids = [model.joint(name).qposadr[0] for name in FINGER_NAMES]
    signs = startup_signs()
    # Right arm: B/C were swapped between shoulder roll and bicep yaw; keep each joint's original direction.
    signs[[1, 2]] = signs[[2, 1]]
    # Wrist roll (E/ID4) and wrist pitch (F/ID7) were swapped; keep each joint's original direction.
    signs[[4, 5]] = signs[[5, 4]]
    # Saved reversals (keys 1-8) survive restarts.
    flips_file = ROOT / "right_arm_flips.json"
    saved_flips = json.loads(flips_file.read_text(encoding="utf-8")) if flips_file.exists() else []
    for label in saved_flips:
        signs[LABELS.index(label)] *= -1
    offsets = np.zeros(len(LABELS), dtype=int)
    previous = [None] * len(LABELS)
    confirmations = np.zeros(len(LABELS), dtype=int)
    last_good = np.full(len(LABELS), -np.inf)
    events = []
    port = servo = None
    active_port = None
    retry_at = 0.0
    last_status = None
    trace_message = "Direct mapping: every live encoder moves its joint immediately"
    next_overlay = 0.0

    def on_key(key):
        if key == ord("R") or ord("1") <= key <= ord("8"):
            events.append(key)

    # Check every encoder's code path before starting the live loop.
    channel_targets = {
        i: [address] for i, address in zip(ARM_CHANNELS, arm_ids)
    }
    channel_targets[GRIP_CHANNEL] = finger_ids
    for i, expected in channel_targets.items():
        test = np.zeros_like(offsets)
        test[i] = -100 * signs[i]
        apply_targets(data, test, signs, arm_ids, finger_ids)
        assert set(np.flatnonzero(abs(data.qpos) > 1e-6)) == set(expected), LABELS[i]
        data.qpos.fill(0)
    mujoco.mj_forward(model, data)
    print("Verified direct mappings for seven simulated rotary joints plus the gripper.", flush=True)

    record = (ROOT / "joint_sweep.csv").open("w", encoding="utf-8", buffering=1)
    record.write("time,A,B,C,D,E,F,G,H\n")
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.02, -0.05, 0.51]
                viewer.cam.distance = 1.62
                viewer.cam.azimuth = 154
                viewer.cam.elevation = -12
            geometry = "1108 Arm Iso CAD" if model_path == cad_model else "lightweight right-arm fallback"
            print(f"Viewer open with {geometry} and unconditional direct encoder mapping.", flush=True)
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
                        offsets.fill(0)
                        previous[:] = [None] * len(LABELS)
                        data.qpos.fill(0)
                        print("Recentered at current pose.", flush=True)
                    else:
                        i = key - ord("1")
                        signs[i] *= -1
                        label = LABELS[i]
                        if label in saved_flips:
                            saved_flips.remove(label)
                        else:
                            saved_flips.append(label)
                        flips_file.write_text(json.dumps(saved_flips), encoding="utf-8")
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
                        previous[:] = [None] * len(LABELS)
                    else:
                        record.write(",".join([f"{now-started:.4f}", *("" if value is None else str(value) for value in readings)]) + "\n")
                        for i, value in enumerate(readings):
                            if value is None:
                                continue
                            if previous[i] is not None:
                                offsets[i] += wrapped_count_delta(value, previous[i])
                            previous[i] = value
                            last_good[i] = now
                            confirmations[i] += 1

                closure = apply_targets(data, offsets, signs, arm_ids, finger_ids)
                mujoco.mj_forward(model, data)
                ready = tuple(label for label, last in zip(LABELS, last_good) if now - last < 0.5)
                if ready != last_status or now >= next_overlay:
                    live = ", ".join(ready) or "none"
                    port_status = active_port or PORT or "auto USB (waiting)"
                    title = f"LEADERARM | 8-DOF RIGHT ARM\n{len(ready)}/8 encoders | {port_status} | read-only"
                    viewer.set_texts((100, None, title,
                                      f"Live channels: {live}\n{trace_message}\n"
                                      "R: recenter | Reverse: " + "  ".join(f"{n + 1}={j}" for n, j in enumerate(KEY_JOINTS))))
                    if ready != last_status:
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
    parser.add_argument("--wrist-servo-id", type=int, default=8)
    args = parser.parse_args()
    PORT = args.port
    value = args.wrist_servo_id
    if not 0 <= value < 254 or value in BASE_SERVO_IDS.values():
        parser.error("the wrist-deviation encoder ID must be unassigned and between 0 and 253")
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
