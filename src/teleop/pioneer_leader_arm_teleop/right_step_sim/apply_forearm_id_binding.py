from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text(encoding="utf-8")
old='''    for joint in (0, 4):
        bindings[joint] = None
    bindings[5] = None  # ID 4 responds from two distinct motors.'''
assert s.count(old)==1
s=s.replace(old,'''    bindings[0] = None
    bindings[4] = LABELS.index("H")
    bindings[5] = LABELS.index("E")''')
s=s.replace("for joint in (1, 2, 3, 5, 6) if", "for joint in (1, 2, 3, 4, 5, 6) if")
s=s.replace("ID 4 is shared by wrist roll and forearm yaw. Both are held.",
            "Forearm yaw ID 8 | Wrist roll ID 4 | Shoulder pitch unbound")
s=s.replace("elif SERVO_IDS[LABELS[candidate]] == 4 or (ID3_COLLISION",
            "elif (ID3_COLLISION")
p.write_text(s,encoding="utf-8")

