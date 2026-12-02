from collections import Counter
from time import sleep
import serial

def read_frame(port, sid, instruction, *params):
    content = bytes([sid, len(params) + 2, instruction, *params])
    port.reset_input_buffer()
    port.write(bytes([255, 255]) + content + bytes([(255 - sum(content)) & 255]))
    sleep(.012)
    reply = port.read(port.in_waiting)
    packets = []
    for start in range(len(reply) - 5):
        if reply[start:start+3] != bytes([255, 255, sid]):
            continue
        end = start + 4 + reply[start + 3]
        packet = reply[start:end]
        if end <= len(reply) and sum(packet[2:]) & 255 == 255:
            packets.append(packet[4:-1].hex())
    return reply.hex(" "), tuple(packets)

with serial.Serial("COM3", 1_000_000, timeout=.002, write_timeout=.05) as device:
    for sid, operation, params in [
        (5, 2, (56, 2)),
        (4, 1, ()),
        (4, 2, (5, 1)),
        (4, 2, (56, 1)),
        (4, 2, (57, 1)),
        (4, 2, (56, 2)),
        (4, 2, (56, 4)),
        (4, 2, (56, 2)),
    ]:
        details = Counter(read_frame(device, sid, operation, *params) for _ in range(8))
        print(sid, ("PING" if operation == 1 else f"READ {params}"), dict(details), flush=True)

