from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import math
import argparse
import re
import sys
import time
import traceback

import mujoco
import mujoco.viewer
import numpy as np

from arm_limits import gripper_fraction
from build_step_sim_8 import ARM_NAMES, FINGER_NAMES, FINGER_TRAVEL, ROOT
from leader_mapping import DEFAULT_SIGNS
from servo_leader import (
    COUNTS_PER_RAD, PRESENT_POSITION_ADDRESS, SERVO_IDS as BASE_SERVO_IDS,
    open_port, open_servo_bus, wrapped_count_delta,
)

PORT = "COM3"
BAUD = 1_000_000
FRAME_PERIOD = 1 / 35
SERVO_IDS = dict(BASE_SERVO_IDS, H=8)
LABELS = tuple(SERVO_IDS)
ARM_CHANNELS = np.array([0, 1, 2, 3, 4, 7, 5])
GRIP_CHANNEL = 6
EXTRA_WRIST_CHANNEL = 7
INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")[:6]] + [1, 1]


def startup_signs():
    signs = np.array(INITIAL_SIGNS)
    old_log = ROOT / "run_step_sim.log"
    if old_log.exists():
        for label in re.findall(r"^Flipped encoder ([A-G])", old_log.read_text(encoding="utf-8"), re.M):
            signs[LABELS.index(label)] *= -1
    return signs


def read_positions(servo, poll_extra):
    values = []
    for label, servo_id in SERVO_IDS.items():
        if label == "H" and not poll_extra:
            values.append(None)
            continue
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values


def apply_targets(data, offsets, signs, limits, arm_ids, finger_ids):
    desired = (offsets * signs)[ARM_CHANNELS] / COUNTS_PER_RAD
    targets = np.clip(desired, limits[:, 0], limits[:, 1])
    closure = gripper_fraction(offsets[GRIP_CHANNEL] / COUNTS_PER_RAD, signs[GRIP_CHANNEL])
    data.qpos[arm_ids] += 0.4 * (targets - data.qpos[arm_ids])
    data.qpos[finger_ids] += 0.4 * (closure * FINGER_TRAVEL - data.qpos[finger_ids])
    return closure


def run():
    model = mujoco.MjModel.from_xml_path(str(ROOT / "1108_arm_iso_right_8.xml"))
    data = mujoco.MjData(model)
    arm_ids = [model.joint(name).qposadr[0] for name in ARM_NAMES]
    finger_ids = [model.joint(name).qposadr[0] for name in FINGER_NAMES]
    limits = np.array([model.joint(name).range for name in ARM_NAMES])
    signs = startup_signs()
    offsets = np.zeros(len(LABELS), dtype=int)
    previous = [None] * len(LABELS)
    confirmations = np.zeros(len(LABELS), dtype=int)
    last_good = np.full(len(LABELS), -np.inf)
    events = []
    port = servo = None
    retry_at = 0.0
    last_status = None
    next_extra_probe = 0.0

    def on_key(key):
        if key in (ord("R"), ord("J"), ord("K")) or ord("1") <= key <= ord("8"):
            events.append(key)

    # Check every encoder's code path before starting the live loop.
    channel_targets = {
        i: [address] for i, address in zip(ARM_CHANNELS, arm_ids)
    }
    channel_targets[GRIP_CHANNEL] = finger_ids
    for i, expected in channel_targets.items():
        test = np.zeros_like(offsets)
        test[i] = -100 * signs[i]
        apply_targets(data, test, signs, limits, arm_ids, finger_ids)
        assert set(np.flatnonzero(abs(data.qpos) > 1e-6)) == set(expected), LABELS[i]
        data.qpos.fill(0)
    mujoco.mj_forward(model, data)
    print("Verified seven encoder-to-hinge mappings plus the gripper channel.", flush=True)

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.02, -0.05, 0.51]
                viewer.cam.distance = 1.62
                viewer.cam.azimuth = 154
                viewer.cam.elevation = -12
            print("Viewer open with 8-DOF 1108 Arm Iso STEP geometry.", flush=True)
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
                    elif key in (ord("J"), ord("K")):
                        if now - last_good[EXTRA_WRIST_CHANNEL] > 0.5:
                            direction = -1 if key == ord("J") else 1
                            offsets[EXTRA_WRIST_CHANNEL] += round(
                                math.radians(5) * COUNTS_PER_RAD * direction * signs[EXTRA_WRIST_CHANNEL]
                            )
                    else:
                        i = key - ord("1")
                        signs[i] *= -1
                        print(f"Flipped encoder {LABELS[i]} (ID {SERVO_IDS[LABELS[i]]}).", flush=True)

                if servo is not None:
                    try:
                        poll_extra = now - last_good[EXTRA_WRIST_CHANNEL] < .5 or now >= next_extra_probe
                        readings = read_positions(servo, poll_extra)
                        if poll_extra:
                            next_extra_probe = now + 1.0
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
                    title = f"1108 ARM ISO | 8-DOF RIGHT ARM\n{len(ready)}/8 encoders | {PORT} read-only"
                    viewer.set_texts((100, None, title,
                                      f"Live: {live}" + (f" | Missing: {missing}" if missing else "")
                                      + "\nR: recenter | 1-8: flip sign | J/K: jog wrist deviation when H is offline"))
                    print(f"Live encoders: {live}; missing: {missing or 'none'}.", flush=True)
                    last_status = ready
                if now >= next_report:
                    position = np.round(np.degrees(data.qpos[arm_ids]), 1).tolist()
                    print(f"{now - started:.1f}s | good reads by A-H: {confirmations.tolist()} | "
                          f"encoder deltas: {offsets.tolist()} | right joints deg: {position} | grip: {closure:.0%}",
                          flush=True)
                    next_report = now + 8
                viewer.sync()
                time.sleep(max(0, FRAME_PERIOD - (time.monotonic() - now)))
    finally:
        if port is not None:
            port.closePort()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wrist-servo-id", type=int, default=8)
    value = parser.parse_args().wrist_servo_id
    if not 0 <= value < 254 or value in BASE_SERVO_IDS.values():
        parser.error("the wrist-deviation encoder ID must be unassigned and between 0 and 253")
    SERVO_IDS["H"] = value
    with Path(__file__).with_suffix(".log").open("w", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                run()
            except Exception:
                traceback.print_exc()
                sys.exit(1)


