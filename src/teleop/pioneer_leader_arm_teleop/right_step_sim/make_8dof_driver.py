from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "run_step_sim.py").read_text(encoding="utf-8-sig")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Driver pattern missing or repeated: {old!r}")
    source = source.replace(old, new)


replace("import math\n", "import math\nimport argparse\nimport re\n")
replace("from build_step_sim import", "from build_step_sim_8 import")
replace("COUNTS_PER_RAD, PRESENT_POSITION_ADDRESS, SERVO_IDS,",
        "COUNTS_PER_RAD, PRESENT_POSITION_ADDRESS, SERVO_IDS as BASE_SERVO_IDS,")
replace('LABELS = tuple(SERVO_IDS)\nINITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")]\nINITIAL_SIGNS[-1] *= -1',
        '''SERVO_IDS = dict(BASE_SERVO_IDS, H=8)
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
    return signs''')
replace('''def read_positions(servo):
    values = []
    for servo_id in SERVO_IDS.values():
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values''',
        '''def read_positions(servo, poll_extra):
    values = []
    for label, servo_id in SERVO_IDS.items():
        if label == "H" and not poll_extra:
            values.append(None)
            continue
        raw, result, error = servo.read2ByteTxRx(servo_id, PRESENT_POSITION_ADDRESS)
        values.append(raw if result == 0 and error == 0 else None)
    return values''')
replace('desired = offsets[:-1] * signs[:-1] / COUNTS_PER_RAD',
        'desired = (offsets * signs)[ARM_CHANNELS] / COUNTS_PER_RAD')
replace('gripper_fraction(offsets[-1] / COUNTS_PER_RAD, signs[-1])',
        'gripper_fraction(offsets[GRIP_CHANNEL] / COUNTS_PER_RAD, signs[GRIP_CHANNEL])')
replace('1108_arm_iso_right.xml', '1108_arm_iso_right_8.xml')
replace('    signs = np.array(INITIAL_SIGNS)\n    offsets', '    signs = startup_signs()\n    offsets')
replace('    scanned = False', '    next_extra_probe = 0.0')
replace('if key == ord("R") or ord("1") <= key <= ord("7"):',
        'if key in (ord("R"), ord("J"), ord("K")) or ord("1") <= key <= ord("8"):')
replace('''    for i, name in enumerate((*ARM_NAMES, "gripper")):
        test = np.zeros_like(offsets)
        test[i] = -100 * signs[i]
        apply_targets(data, test, signs, limits, arm_ids, finger_ids)
        expected = [arm_ids[i]] if i < len(arm_ids) else finger_ids
        assert set(np.flatnonzero(abs(data.qpos) > 1e-6)) == set(expected), name
        data.qpos.fill(0)''',
        '''    channel_targets = {
        i: [address] for i, address in zip(ARM_CHANNELS, arm_ids)
    }
    channel_targets[GRIP_CHANNEL] = finger_ids
    for i, expected in channel_targets.items():
        test = np.zeros_like(offsets)
        test[i] = -100 * signs[i]
        apply_targets(data, test, signs, limits, arm_ids, finger_ids)
        assert set(np.flatnonzero(abs(data.qpos) > 1e-6)) == set(expected), LABELS[i]
        data.qpos.fill(0)''')
replace('Verified the six encoder-to-hinge mappings and the gripper\'s coupled finger slides.',
        'Verified seven encoder-to-hinge mappings plus the gripper channel.')
replace('Viewer open with uploaded 1108 Arm Iso STEP geometry.',
        'Viewer open with 8-DOF 1108 Arm Iso STEP geometry.')
replace('''                    else:
                        i = key - ord("1")''',
        '''                    elif key in (ord("J"), ord("K")):
                        if now - last_good[EXTRA_WRIST_CHANNEL] > 0.5:
                            direction = -1 if key == ord("J") else 1
                            offsets[EXTRA_WRIST_CHANNEL] += round(
                                math.radians(5) * COUNTS_PER_RAD * direction * signs[EXTRA_WRIST_CHANNEL]
                            )
                    else:
                        i = key - ord("1")''')
replace('                        readings = read_positions(servo)',
        '''                        poll_extra = now - last_good[EXTRA_WRIST_CHANNEL] < .5 or now >= next_extra_probe
                        readings = read_positions(servo, poll_extra)
                        if poll_extra:
                            next_extra_probe = now + 1.0''')
replace('f"1108 ARM ISO | RIGHT LEADERARM\\n{len(ready)}/7 encoders | {PORT} read-only"',
        'f"1108 ARM ISO | 8-DOF RIGHT ARM\\n{len(ready)}/8 encoders | {PORT} read-only"')
replace('"\\nR: recenter with gripper open | 1-7: flip A-G direction"',
        '"\\nR: recenter | 1-8: flip sign | J/K: jog wrist deviation when H is offline"')
scan_start = source.index("                if not scanned")
scan_end = source.index("                if now >= next_report:", scan_start)
source = source[:scan_start] + source[scan_end:]
replace("good reads by A-G", "good reads by A-H")
replace('''    with Path(__file__).with_suffix(".log").open''',
        '''    parser = argparse.ArgumentParser()
    parser.add_argument("--wrist-servo-id", type=int, default=8)
    value = parser.parse_args().wrist_servo_id
    if not 0 <= value < 254 or value in BASE_SERVO_IDS.values():
        parser.error("the wrist-deviation encoder ID must be unassigned and between 0 and 253")
    SERVO_IDS["H"] = value
    with Path(__file__).with_suffix(".log").open''')
(root / "run_step_sim_8.py").write_text(source, encoding="utf-8")


