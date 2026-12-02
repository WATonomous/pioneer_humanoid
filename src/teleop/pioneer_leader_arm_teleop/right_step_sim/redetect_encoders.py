from collections import Counter
import json
import sys
import time
import serial

BAUD = 1_000_000
PORT = "COM3"
EXPECTED = set(range(1, 9))


def exchange(port, address, instruction, params, expected_length, latency):
    payload = bytes((address, len(params) + 2, instruction, *params))
    packet = b"\xff\xff" + payload + bytes(((255 - sum(payload)) & 255,))
    port.reset_input_buffer()
    port.write(packet)
    time.sleep(latency)
    reply = port.read(port.in_waiting)
    valid = []
    for index in range(max(0, len(reply) - 5)):
        if reply[index:index + 3] != bytes((255, 255, address)):
            continue
        length = reply[index + 3]
        if length != expected_length + 2:
            continue
        end = index + length + 4
        if end <= len(reply) and sum(reply[index + 2:end]) & 255 == 255:
            valid.append(reply[index + 4:end - 1])
    return reply, valid


def scan(port):
    seen = {}
    for address in range(254):
        for instruction, params, data_len in ((1, (), 0), (2, (56, 2), 2)):
            reply, packets = exchange(port, address, instruction, params, data_len, .008)
            if packets:
                seen.setdefault(address, Counter())["ping" if instruction == 1 else "position"] += len(packets)
            elif reply and address in EXPECTED:
                seen.setdefault(address, Counter())["malformed"] += 1
    return seen


def detailed(port, address):
    result = {}
    for name, instruction, params, data_len in (("ping", 1, (), 0), ("position", 2, (56, 2), 2)):
        stats = Counter()
        values = []
        for _ in range(24):
            reply, packets = exchange(port, address, instruction, params, data_len, .012)
            if len(packets) > 1:
                stats["multiple_valid_packets"] += 1
            if packets:
                stats["valid"] += 1
                stats["nonzero_status"] += sum(bool(packet[0]) for packet in packets)
                if name == "position":
                    values.extend(int.from_bytes(packet[1:], "little") for packet in packets if not packet[0])
            elif reply:
                stats["malformed"] += 1
            else:
                stats["no_reply"] += 1
        result[name] = dict(stats)
        if values:
            result[name]["position_min"] = min(values)
            result[name]["position_max"] = max(values)
    return result


with serial.Serial(PORT, BAUD, timeout=.003, write_timeout=.1) as port:
    detected = scan(port)
    details = {address: detailed(port, address) for address in (2, 3, 4, 8)}
    extras = [address for address, counts in detected.items() if address not in EXPECTED and (counts["ping"] or counts["position"])]
    report = {"port": PORT, "baud": BAUD, "scan": {address: dict(counts) for address, counts in detected.items()},
              "checked_addresses": details, "alternate_ids": extras}
    print(json.dumps(report), flush=True)

