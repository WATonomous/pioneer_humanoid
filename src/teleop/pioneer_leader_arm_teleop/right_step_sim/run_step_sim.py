from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import math
import sys
import time
import traceback

import mujoco
import mujoco.viewer
import numpy as np

from arm_limits import gripper_fraction
from build_step_sim import ARM_NAMES, FINGER_NAMES, FINGER_TRAVEL, ROOT
from leader_mapping import DEFAULT_SIGNS
from servo_leader import (
    COUNTS_PER_RAD, PRESENT_POSITION_ADDRESS, SERVO_IDS,
    open_port, open_servo_bus, wrapped_count_delta,
)

PORT = "COM3"
BAUD = 1_000_000
FRAME_PERIOD = 1 / 35
LABELS = tuple(SERVO_IDS)
INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")]
INITIAL_SIGNS[-1] *= -1


def read_positions(servo):
    values = []
    for servo_id in SERVO_IDS.values():
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values


def apply_targets(data, offsets, signs, limits, arm_ids, finger_ids):
    desired = offsets[:-1] * signs[:-1] / COUNTS_PER_RAD
    targets = np.clip(desired, limits[:, 0], limits[:, 1])
    closure = gripper_fraction(offsets[-1] / COUNTS_PER_RAD, signs[-1])
    data.qpos[arm_ids] += 0.4 * (targets - data.qpos[arm_ids])
    data.qpos[finger_ids] += 0.4 * (closure * FINGER_TRAVEL - data.qpos[finger_ids])
    return closure


def run():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "1108_arm_iso_right.xml"))
    data = mujoco.MjData(model)
    arm_ids = [model.joint(name).qposadr[0] for name in ARM_NAMES]
    finger_ids = [model.joint(name).qposadr[0] for name in FINGER_NAMES]
    limits = np.array([model.joint(name).range for name in ARM_NAMES])
    signs = np.array(INITIAL_SIGNS)
    offsets = np.zeros(len(LABELS), dtype=int)
    previous = [None] * len(LABELS)
    confirmations = np.zeros(len(LABELS), dtype=int)
    last_good = np.full(len(LABELS), -np.inf)
    events = []
    port = servo = None
    retry_at = 0.0
    last_status = None
    scanned = False

    def on_key(key):
        if key == ord("R") or ord("1") <= key <= ord("7"):
            events.append(key)

    # Check every encoder's code path before starting the live loop.
    for i, name in enumerate((*ARM_NAMES, "gripper")):
        test = np.zeros_like(offsets)
        test[i] = -100 * signs[i]
        apply_targets(data, test, signs, limits, arm_ids, finger_ids)
        expected = [arm_ids[i]] if i < len(arm_ids) else finger_ids
        assert set(np.flatnonzero(abs(data.qpos) > 1e-6)) == set(expected), name
        data.qpos.fill(0)
    mujoco.mj_forward(model, data)
    print("Verified the six encoder-to-hinge mappings and the gripper's coupled finger slides.", flush=True)

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.02, -0.05, 0.51]
                viewer.cam.distance = 1.62
                viewer.cam.azimuth = 154
                viewer.cam.elevation = -12
            print("Viewer open with uploaded 1108 Arm Iso STEP geometry.", flush=True)
            started = time.monotonic()
            next_report = started + 1
            while viewer.is_running():
                now = time.monotonic()
                if port is None and now >= retry_at:
                    retry_at = now + 2
                    try:
                        candidate, reader = open_servo_bus(PORT)
                        open_port(candidate, PORT, BAUD)
                        port, servo = candidate, reader
                        print(f"{PORT} read-only encoder connection open.", flush=True)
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
                        print(f"Flipped encoder {LABELS[i]} (ID {SERVO_IDS[LABELS[i]]}).", flush=True)

                if servo is not None:
                    try:
                        readings = read_positions(servo)
                    except (OSError, RuntimeError) as error:
                        print(f"Serial read interrupted: {error}", flush=True)
                        port.closePort()
                        port = servo = None
                        previous[:] = [None] * len(LABELS)
                    else:
                        for i, value in enumerate(readings):
                            if value is None:
                                continue
                            if previous[i] is not None:
                                offsets[i] += wrapped_count_delta(value, previous[i])
                            previous[i] = value
                            last_good[i] = now
                            confirmations[i] += 1

                closure = apply_targets(data, offsets, signs, limits, arm_ids, finger_ids)
                mujoco.mj_forward(model, data)
                ready = tuple(label for label, last in zip(LABELS, last_good) if now - last < 0.5)
                if ready != last_status:
                    live = ", ".join(ready) or "none"
                    missing = ", ".join(label for label in LABELS if label not in ready)
                    title = f"1108 ARM ISO | RIGHT LEADERARM\n{len(ready)}/7 encoders | {PORT} read-only"
                    viewer.set_texts((100, None, title,
                                      f"Live: {live}" + (f" | Missing: {missing}" if missing else "")
                                      + "\nR: recenter with gripper open | 1-7: flip A-G direction"))
                    print(f"Live encoders: {live}; missing: {missing or 'none'}.", flush=True)
                    last_status = ready
                if not scanned and servo is not None and 0 < len(ready) < len(LABELS) and now >= next_report:
                    scanned = True
                    bus_scan = {}
                    failures = {}
                    for servo_id in range(254):
                        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
                        if result == 0:
                            bus_scan[servo_id] = (raw, error)
                        elif servo_id in SERVO_IDS.values():
                            failures[servo_id] = (result, error)
                    print(f"Read-only bus scan (ID: position, device status): {bus_scan}; configured ID errors: {failures}.", flush=True)
                if now >= next_report:
                    position = np.round(np.degrees(data.qpos[arm_ids]), 1).tolist()
                    print(f"{now - started:.1f}s | good reads by A-G: {confirmations.tolist()} | "
                          f"encoder deltas: {offsets.tolist()} | right joints deg: {position} | grip: {closure:.0%}",
                          flush=True)
                    next_report = now + 8
                viewer.sync()
                time.sleep(max(0, FRAME_PERIOD - (time.monotonic() - now)))
    finally:
        if port is not None:
            port.closePort()


if __name__ == "__main__":
    with Path(__file__).with_suffix(".log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                run()
            except Exception:
                traceback.print_exc()
                sys.exit(1)


