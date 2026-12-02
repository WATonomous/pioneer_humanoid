from collections import Counter
import json
from servo_leader import SERVO_IDS, PRESENT_POSITION_ADDRESS, open_port, open_servo_bus

port, servo = open_servo_bus("COM3")
open_port(port, "COM3", 1000000)
try:
    found = {}
    for sid in range(254):
        raw, result, error = servo.read2ByteTxRx(sid, PRESENT_POSITION_ADDRESS)
        if result == 0 and error == 0:
            found[sid] = raw
    retries = {}
    for sid in (4, 8):
        counts = Counter()
        for _ in range(16):
            raw, result, error = servo.read2ByteTxRx(sid, PRESENT_POSITION_ADDRESS)
            counts[f"{result},{error}"] += 1
            if result == 0 and error == 0:
                found[sid] = raw
        retries[sid] = dict(counts)
    print(json.dumps({"valid_positions": found, "retry_results": retries,
                      "extra_ids": sorted(set(found).difference(SERVO_IDS.values()))}), flush=True)
finally:
    port.closePort()

