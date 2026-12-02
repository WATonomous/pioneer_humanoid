from pathlib import Path
import sys
root = Path(sys.argv[1])
source = (root / "run_step_joint_trace.py").read_text(encoding="utf-8")
old = '''                        for i, value in enumerate(readings):'''
new = '''                        record.write(",".join([f"{now-started:.4f}", *("" if value is None else str(value) for value in readings)]) + "\\n")
                        for i, value in enumerate(readings):'''
assert source.count(old) == 1
source = source.replace(old,new)
old = '''    try:
        with mujoco.viewer.launch_passive'''
new = '''    record = (ROOT / "joint_sweep.csv").open("w", encoding="utf-8", buffering=1)
    record.write("time,A,B,C,D,E,F,G,H\\n")
    try:
        with mujoco.viewer.launch_passive'''
assert source.count(old) == 1
source = source.replace(old,new)
source = source.replace('trace_message = "Yaw and roll await isolated motion."', 'trace_message = "Recording: move one joint at a time and pause 2 seconds between joints."')
source = source.replace('    finally:\n        if port is not None:', '    finally:\n        record.close()\n        if port is not None:')
(root / "run_step_joint_sweep.py").write_text(source, encoding="utf-8")

