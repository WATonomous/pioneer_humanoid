from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "run_step_sim_8.py").read_text(encoding="utf-8")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Driver pattern missing or repeated: {old!r}")
    source = source.replace(old, new)


replace('import argparse\n', 'import argparse\nfrom dataclasses import dataclass\nimport json\n')
replace('FRAME_PERIOD = 1 / 35', '''FRAME_PERIOD = 1 / 35
CAPTURE_SECONDS = 6
TRACE_KEYS = {
    ord("Y"): (1, "Bicep yaw / shoulder side swing"),
    ord("U"): (2, "Upper-arm axial roll"),
    ord("T"): (4, "Forearm axial roll"),
}''')
replace('    old_log = ROOT / "run_step_sim.log"\n    if old_log.exists():\n        for label in re.findall(r"^Flipped encoder ([A-G])", old_log.read_text(encoding="utf-8"), re.M):\n            signs[LABELS.index(label)] *= -1',
        '''    for previous in ("run_step_sim.log", "run_step_sim_8.log"):
        old_log = ROOT / previous
        if old_log.exists():
            for label in re.findall(r"^Flipped encoder ([A-H])", old_log.read_text(encoding="utf-8"), re.M):
                signs[LABELS.index(label)] *= -1''')
replace('def apply_targets(data, offsets, signs, limits, arm_ids, finger_ids):\n    desired = (offsets * signs)[ARM_CHANNELS] / COUNTS_PER_RAD',
        '''@dataclass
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


def apply_targets(data, offsets, signs, limits, arm_ids, finger_ids, channels=ARM_CHANNELS, zeros=None):
    desired = np.zeros(len(arm_ids))
    for joint, channel in enumerate(channels):
        if channel is not None:
            origin = zeros[joint] if zeros is not None else 0
            desired[joint] = (offsets[channel] - origin) * signs[channel] / COUNTS_PER_RAD''')
replace('    next_extra_probe = 0.0\n\n    def on_key', '''    next_extra_probe = 0.0
    bindings = ARM_CHANNELS.tolist()
    for joint, _ in TRACE_KEYS.values():
        bindings[joint] = None
    zeros = np.zeros(len(arm_ids), dtype=int)
    verified = {}
    trace = None
    trace_message = "Yaw and roll await isolated motion."
    next_overlay = 0.0

    def on_key''')
replace('if key in (ord("R"), ord("J"), ord("K")) or ord("1") <= key <= ord("8"):',
        'if key in TRACE_KEYS or key in (ord("R"), ord("J"), ord("K")) or ord("1") <= key <= ord("8"):')
replace('Verified seven encoder-to-hinge mappings plus the gripper channel.',
        'Verified seven independent simulated rotary targets plus the gripper. Yaw and roll need physical encoder identification.')
replace('Viewer open with 8-DOF 1108 Arm Iso STEP geometry.',
        'Viewer open with 8-DOF 1108 Arm Iso STEP geometry and isolated yaw/roll captures.')
replace('''                    if key == ord("R"):
                        offsets.fill(0)''',
        '''                    if key in TRACE_KEYS:
                        joint, name = TRACE_KEYS[key]
                        trace = Capture.start(joint, name, now, confirmations, offsets)
                        next_overlay = 0.0
                        print(f"CAPTURE START: {name}", flush=True)
                    elif key == ord("R"):
                        trace = None
                        zeros.fill(0)
                        offsets.fill(0)''')
replace('''                closure = apply_targets(data, offsets, signs, limits, arm_ids, finger_ids)
                mujoco.mj_forward(model, data)
                ready =''',
        '''                if trace is not None:
                    trace.observe(offsets)
                    if now >= trace.end:
                        candidate, spans = trace.result(confirmations)
                        result = {"joint": trace.name, "spans_deg": spans, "servo_id": None}
                        if candidate is None:
                            trace_message = f"{trace.name}: no isolated encoder motion. Try again."
                        elif candidate in verified.values() and verified.get(trace.joint) != candidate:
                            trace_message = f"{trace.name}: same encoder as another verified joint. Try again."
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

                closure = apply_targets(data, offsets, signs, limits, arm_ids, finger_ids, bindings, zeros)
                mujoco.mj_forward(model, data)
                ready =''')
first = source.index("                if ready != last_status:")
end = source.index("                if now >= next_report:", first)
source = source[:first] + '''                if ready != last_status or now >= next_overlay:
                    live = ", ".join(ready) or "none"
                    title = f"1108 ARM ISO | 8-DOF RIGHT ARM\\n{len(ready)}/8 encoders | {PORT} read-only"
                    prompt = trace_message if trace is None else f"Move only: {trace.name} ({max(0, math.ceil(trace.end - now))}s)"
                    viewer.set_texts((100, None, title,
                                      f"Live channels: {live}\\n{prompt}\\n"
                                      "Y: bicep yaw | U: upper-arm roll | T: forearm roll\\n"
                                      "R: recenter | 1-8: reverse a channel | J/K: jog extra wrist"))
                    if ready != last_status:
                        print(f"Live encoders: {live}; missing: {', '.join(label for label in LABELS if label not in ready) or 'none'}.", flush=True)
                    last_status = ready
                    next_overlay = now + 0.25
''' + source[end:]
(root / "run_step_joint_trace.py").write_text(source, encoding="utf-8")

