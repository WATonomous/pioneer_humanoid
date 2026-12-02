import json
import time
import serial

RATES = (1000000, 115200, 500000, 250000, 128000, 76800, 57600, 38400, 19200, 14400, 9600, 4800)
COMMON = tuple(range(1, 9)) + (0,)
PORT = "COM3"


def read_reply(port, address, instruction, data=()):
    length = len(data) + 2
    args = bytes((address, length, instruction, *data))
    sent = b"\xff\xff" + args + bytes(((255 - sum(args)) & 255,))
    port.reset_input_buffer()
    port.write(sent)
    time.sleep(max(.007, 170 / port.baudrate))
    frame = port.read(port.in_waiting)
    expected_length = 2 if instruction == 1 else data[1] + 2
    expected_head = bytes((255, 255, address, expected_length))
    for start in range(max(0, len(frame) - 5)):
        if frame[start:start + 4] != expected_head:
            continue
        end = start + expected_length + 4
        packet = frame[start:end]
        if end <= len(frame) and packet != sent and sum(packet[2:]) & 255 == 255:
            return packet[4:-1], bool(frame)
    return None, bool(frame)


def set_rate(device, rate):
    try:
        device.baudrate = rate
        return True
    except (ValueError, serial.SerialException) as error:
        print(f"Cannot select {rate}: {error}", flush=True)
        return False


def confirm(device, addresses):
    found = {}
    for address in addresses:
        valid, _ = read_reply(device, address, 1)
        if valid is None:
            continue
        readings = []
        for _ in range(3):
            reply, _ = read_reply(device, address, 2, (56, 2))
            if reply is not None:
                readings.append({"status":reply[0], "value":int.from_bytes(reply[1:],"little")})
        found[address] = {"ping_status":valid[0], "positions":readings}
    return found


report = {"port":PORT, "scanned_rates":[], "responses":{}, "bytes_without_valid_reply":{}}
with serial.Serial(PORT, RATES[0], timeout=.003, write_timeout=.1) as device:
    for rate in RATES:
        if set_rate(device, rate):
            quick = confirm(device, COMMON)
            if quick:
                report["responses"][rate] = quick
                break
    rates = tuple(report["responses"]) or RATES
    for rate in rates:
        if not set_rate(device, rate):
            continue
        report["scanned_rates"].append(rate)
        seen = []
        noise = 0
        for address in range(254):
            reply, has_bytes = read_reply(device, address, 1)
            if reply is not None:
                seen.append(address)
            elif has_bytes:
                noise += 1
        print(f"{rate} bps: {len(seen)} ID(s), {noise} malformed reply window(s)", flush=True)
        if noise:
            report["bytes_without_valid_reply"][rate] = noise
        if seen:
            report["responses"][rate] = confirm(device, seen)
            if report["responses"][rate]:
                break
print("SCAN_REPORT " + json.dumps(report), flush=True)


