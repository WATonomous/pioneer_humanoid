from pathlib import Path
import sys

root = Path(sys.argv[1])
source = (root / "run_step_joint_sweep.py").read_text(encoding="utf-8")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Expected exactly one match for {old!r}")
    source = source.replace(old, new)


replace('''    ord("Y"): (1, "Bicep yaw / shoulder side swing"),
    ord("U"): (2, "Upper-arm axial roll"),
    ord("T"): (4, "Forearm axial roll"),''',
        '''    ord("P"): (0, "Shoulder pitch"),
    ord("Y"): (1, "Bicep yaw"),
    ord("U"): (2, "Shoulder roll"),
    ord("T"): (4, "Forearm yaw"),
    ord("W"): (5, "Wrist roll"),''')
replace('''    bindings = ARM_CHANNELS.tolist()
    for joint, _ in TRACE_KEYS.values():
        bindings[joint] = None
    zeros = np.zeros(len(arm_ids), dtype=int)
    verified = {}
    trace = None
    trace_message = "Recording: move one joint at a time and pause 2 seconds between joints."''',
        '''    bindings = ARM_CHANNELS.tolist()
    for joint in (0, 4, 5):
        bindings[joint] = None
    if ID3_COLLISION:
        bindings[1] = None
    zeros = np.zeros(len(arm_ids), dtype=int)
    verified = {joint: bindings[joint] for joint in (1, 2, 3, 6) if bindings[joint] is not None}
    trace = None
    trace_message = "ID 3 shared in report. Shoulder pitch held pending a separate ID."''')
replace('INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")[:6]] + [1, 1]',
        'INITIAL_SIGNS = [-int(x) for x in DEFAULT_SIGNS.split(",")[:6]] + [1, 1]\nID3_COLLISION = False')
replace('''                            offsets[EXTRA_WRIST_CHANNEL] += round(
                                math.radians(5) * COUNTS_PER_RAD * direction * signs[EXTRA_WRIST_CHANNEL]
                            )''',
        '''                            if bindings[5] is None:
                                bindings[5] = EXTRA_WRIST_CHANNEL
                                zeros[5] = offsets[EXTRA_WRIST_CHANNEL]
                            offsets[EXTRA_WRIST_CHANNEL] += round(
                                math.radians(5) * COUNTS_PER_RAD * direction * signs[EXTRA_WRIST_CHANNEL]
                            )''')
replace('''                        elif candidate in verified.values() and verified.get(trace.joint) != candidate:''',
        '''                        elif (ID3_COLLISION and SERVO_IDS[LABELS[candidate]] == 3) or (
                            candidate in verified.values() and verified.get(trace.joint) != candidate
                        ):''')
replace('''                            trace_message = f"{trace.name}: same encoder as another verified joint. Try again."''',
        '''                            trace_message = f"{trace.name}: encoder already used or address conflict. Binding held."''')
replace('''                                      "Y: bicep yaw | U: upper-arm roll | T: forearm roll\\n"
                                      "R: recenter | 1-8: reverse a channel | J/K: jog extra wrist"''',
        '''                                      "P: trace shoulder pitch | T: trace forearm yaw | W: trace wrist roll\\n"
                                      "R: recenter | 1-8: reverse a channel | J/K: jog wrist roll"''')
replace('''    parser.add_argument("--wrist-servo-id", type=int, default=8)
    value = parser.parse_args().wrist_servo_id''',
        '''    parser.add_argument("--wrist-servo-id", type=int, default=8)
    parser.add_argument("--id3-collision", action="store_true")
    args = parser.parse_args()
    ID3_COLLISION = args.id3_collision
    value = args.wrist_servo_id''')
(root / "run_step_redetect.py").write_text(source, encoding="utf-8")

