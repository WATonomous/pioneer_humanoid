from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import math
import argparse
from dataclasses import dataclass
import json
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
CAPTURE_SECONDS = 6
TRACE_KEYS = {
    ord("P"): (0, "Shoulder pitch"),
    ord("Y"): (2, "Bicep yaw"),
    ord("U"): (1, "Shoulder roll"),
    ord("T"): (4, "Forearm yaw"),
    ord("W"): (6, "Wrist roll"),
}
SERVO_IDS = dict(BASE_SERVO_IDS, H=8)
LABELS = tuple(SERVO_IDS)
ARM_CHANNELS = np.array([0, 2, 1, 3, 4, 7, 5])  # joint1=shoulder_abduction<-C/ID1, joint2=shoulder_rotation<-B/ID3
GRIP_CHANNEL = 6
EXTRA_WRIST_CHANNEL = 7
INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")[:6]] + [1, 1]
ID3_COLLISION = False
# Key 1-8 -> channel A-H -> joint (right arm).
KEY_JOINTS = ("Sh pitch", "Bicep yaw", "Sh roll", "Bicep pitch", "Wrist roll", "Wrist pitch", "Gripper", "Forearm yaw")


def startup_signs():
    signs = np.array(INITIAL_SIGNS)
    for previous in ("run_step_sim.log", "run_step_sim_8.log"):
        old_log = ROOT / previous
        if old_log.exists():
            for label in re.findall(r"^Flipped encoder ([A-H])", old_log.read_text(encoding="utf-8"), re.M):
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


@dataclass
class Capture:
    joint: int
    name: str
    end: float
    initial_counts: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def start(cls, joint, name, now, confirmations, offsets):
        return cls(joint, name, now + CAPTURE_SECONDS, confirmations.copy(), offsets.copy(), offsets.copy())

    def observe(self, offsets):
        np.minimum(self.low, offsets, out=self.low)
        np.maximum(self.high, offsets, out=self.high)

    def result(self, confirmations):
        degrees = (self.high - self.low) * 360 / 4096
        eligible = confirmations - self.initial_counts >= 15
        eligible[GRIP_CHANNEL] = False
        ranked = sorted(np.flatnonzero(eligible), key=lambda i: -degrees[i])
        spans = {f"{label}/ID{SERVO_IDS[label]}": round(float(deg), 1) for label, deg in zip(LABELS, degrees)}
        candidate = int(ranked[0]) if ranked and degrees[ranked[0]] >= 7 else None
        if candidate is not None and len(ranked) > 1 and degrees[candidate] < 1.9 * degrees[ranked[1]]:
            candidate = None
        return candidate, spans


def apply_targets(data, offsets, signs, limits, arm_ids, finger_ids, channels=ARM_CHANNELS, zeros=None, manual_wrist=0.0):
    desired = np.zeros(len(arm_ids))
    for joint, channel in enumerate(channels):
        if channel is not None:
            origin = zeros[joint] if zeros is not None else 0
            desired[joint] = (offsets[channel] - origin) * signs[channel] / COUNTS_PER_RAD
    if channels[5] is None:
        desired[5] = manual_wrist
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
    retry_at = 0.0
    last_status = None
    next_extra_probe = 0.0
    bindings = ARM_CHANNELS.tolist()
    bindings[0] = LABELS.index("A")
    bindings[4] = LABELS.index("H")
    bindings[5] = LABELS.index("F")  # wrist pitch encoder ID 7
    bindings[6] = LABELS.index("E")  # wrist roll encoder ID 4
    if ID3_COLLISION:
        bindings[2] = None
    zeros = np.zeros(len(arm_ids), dtype=int)
    verified = {joint: bindings[joint] for joint in range(len(arm_ids)) if bindings[joint] is not None}
    trace = None
    manual_wrist = 0.0
    trace_message = "Shoulder pitch ID 2 | Bicep yaw ID 3 | Forearm yaw ID 8 | Wrist roll ID 4"
    next_overlay = 0.0

    def on_key(key):
        if key in TRACE_KEYS or key in (ord("R"), ord("J"), ord("K")) or ord("1") <= key <= ord("8"):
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
    print("Verified seven independent simulated rotary targets plus the gripper. Yaw and roll need physical encoder identification.", flush=True)

    record = (ROOT / "joint_sweep.csv").open("w", encoding="utf-8", buffering=1)
    record.write("time,A,B,C,D,E,F,G,H\n")
    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=on_key, show_left_ui=False, show_right_ui=False) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.02, -0.05, 0.51]
                viewer.cam.distance = 1.62
                viewer.cam.azimuth = 154
                viewer.cam.elevation = -12
            print("Viewer open with 8-DOF 1108 Arm Iso STEP geometry and isolated yaw/roll captures.", flush=True)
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
                    if key in TRACE_KEYS:
                        joint, name = TRACE_KEYS[key]
                        trace = Capture.start(joint, name, now, confirmations, offsets)
                        next_overlay = 0.0
                        print(f"CAPTURE START: {name}", flush=True)
                    elif key == ord("R"):
                        trace = None
                        zeros.fill(0)
                        manual_wrist = 0.0
                        offsets.fill(0)
                        previous[:] = [None] * len(LABELS)
                        data.qpos.fill(0)
                        print("Recentered at current pose.", flush=True)
                    elif key in (ord("J"), ord("K")):
                        if bindings[5] is None:
                            angle = math.radians(-5 if key == ord("J") else 5)
                            manual_wrist = float(np.clip(manual_wrist + angle, *limits[5]))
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
                        record.write(",".join([f"{now-started:.4f}", *("" if value is None else str(value) for value in readings)]) + "\n")
                        for i, value in enumerate(readings):
                            if value is None:
                                continue
                            if previous[i] is not None:
                                offsets[i] += wrapped_count_delta(value, previous[i])
                            previous[i] = value
                            last_good[i] = now
                            confirmations[i] += 1

                if trace is not None:
                    trace.observe(offsets)
                    if now >= trace.end:
                        candidate, spans = trace.result(confirmations)
                        result = {"joint": trace.name, "spans_deg": spans, "servo_id": None}
                        if candidate is None:
                            trace_message = f"{trace.name}: no isolated encoder motion. Try again."
                        elif (ID3_COLLISION and SERVO_IDS[LABELS[candidate]] == 3) or (
                            candidate in verified.values() and verified.get(trace.joint) != candidate
                        ):
                            trace_message = f"{trace.name}: encoder already used or address conflict. Binding held."
                        else:
                            for joint, source_channel in enumerate(bindings):
                                if source_channel == candidate:
                                    bindings[joint] = None
                            bindings[trace.joint] = candidate
                            zeros[trace.joint] = offsets[candidate]
                            verified[trace.joint] = candidate
                            result["servo_id"] = SERVO_IDS[LABELS[candidate]]
                            trace_message = f"{trace.name} is live on servo ID {result['servo_id']}."
                        print("CAPTURE RESULT: " + json.dumps(result), flush=True)
                        trace = None
                        next_overlay = 0.0

                closure = apply_targets(data, offsets, signs, limits, arm_ids, finger_ids, bindings, zeros, manual_wrist)
                mujoco.mj_forward(model, data)
                ready = tuple(label for label, last in zip(LABELS, last_good) if now - last < 0.5)
                if ready != last_status or now >= next_overlay:
                    live = ", ".join(ready) or "none"
                    title = f"1108 ARM ISO | 8-DOF RIGHT ARM\n{len(ready)}/8 encoders | {PORT} read-only"
                    prompt = trace_message if trace is None else f"Move only: {trace.name} ({max(0, math.ceil(trace.end - now))}s)"
                    viewer.set_texts((100, None, title,
                                      f"Live channels: {live}\n{prompt}\n"
                                      "P: trace shoulder pitch | T: trace forearm yaw | W: trace wrist roll\n"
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
    parser.add_argument("--wrist-servo-id", type=int, default=8)
    parser.add_argument("--id3-collision", action="store_true")
    args = parser.parse_args()
    ID3_COLLISION = args.id3_collision
    value = args.wrist_servo_id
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


