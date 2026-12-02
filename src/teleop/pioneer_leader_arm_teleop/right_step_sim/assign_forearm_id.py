import json
import time
import serial

PORT = "COM3"
BAUD = 1_000_000
OLD = 4
NEW = 8
ID_REGISTER = 5
BAUD_REGISTER = 6
LOCK_REGISTER = 55
POSITION_REGISTER = 56


def exchange(device, address, operation, parameters, width, accepted_ids=None):
    accepted_ids = {address} if accepted_ids is None else accepted_ids
    body = bytes((address, len(parameters) + 2, operation, *parameters))
    sent = b"\xff\xff" + body + bytes(((255 - sum(body)) & 255,))
    device.reset_input_buffer()
    device.write(sent)
    time.sleep(.008)
    incoming = device.read(device.in_waiting)
    replies = []
    expected_length = width + 2
    for start in range(max(0, len(incoming) - 5)):
        if incoming[start:start + 2] != b"\xff\xff" or incoming[start + 2] not in accepted_ids:
            continue
        if incoming[start + 3] != expected_length:
            continue
        end = start + expected_length + 4
        frame = incoming[start:end]
        if end <= len(incoming) and frame != sent and sum(frame[2:]) & 255 == 255:
            replies.append((frame[2], frame[4], frame[5:-1]))
    return replies, bool(incoming)


def read_register(device, address, register, size=1):
    answers, _ = exchange(device, address, 2, (register, size), size)
    if len(answers) != 1 or answers[0][1] != 0:
        raise RuntimeError(f"No clean read of register {register} on ID {address}")
    return int.from_bytes(answers[0][2], "little")


def write_register(device, address, register, value):
    # An ID write can acknowledge on either address or switch before sending an acknowledgement.
    return exchange(device, address, 3, (register, value), 0, {address, NEW})


with serial.Serial(PORT, BAUD, timeout=.003, write_timeout=.1) as device:
    found = {}
    unexpected_bytes = []
    for address in range(254):
        replies, received = exchange(device, address, 1, (), 0)
        if replies:
            found[address] = [entry[1] for entry in replies]
        elif received:
            unexpected_bytes.append(address)
    print(f"Before write: ping responses {found}; unverified replies {unexpected_bytes}", flush=True)
    if found != {OLD: [0]} or unexpected_bytes:
        raise RuntimeError("Required one healthy response at ID 4 and no other replies. No setting changed.")
    if read_register(device, OLD, ID_REGISTER) != OLD or read_register(device, OLD, BAUD_REGISTER) != 0:
        raise RuntimeError("The isolated motor's settings differ from the expected ID and baud. No setting changed.")
    existing_lock = read_register(device, OLD, LOCK_REGISTER)
    if existing_lock not in (0, 1):
        raise RuntimeError(f"Unexpected EEPROM lock value {existing_lock}. No setting changed.")
    before = read_register(device, OLD, POSITION_REGISTER, 2)

    relock_address = OLD
    try:
        write_register(device, OLD, LOCK_REGISTER, 0)
        if read_register(device, OLD, LOCK_REGISTER) != 0:
            raise RuntimeError("The EEPROM did not unlock.")
        write_register(device, OLD, ID_REGISTER, NEW)
        time.sleep(.06)
        replies, _ = exchange(device, NEW, 1, (), 0)
        if replies == [(NEW, 0, b"")]:
            relock_address = NEW
        else:
            raise RuntimeError("The new ID did not answer a clean ping.")
        if read_register(device, NEW, ID_REGISTER) != NEW:
            raise RuntimeError("The ID register did not confirm ID 8.")
    finally:
        # If a response was dropped after changing the address, find the responding address before relocking.
        for address in (relock_address, NEW if relock_address == OLD else OLD):
            try:
                if read_register(device, address, ID_REGISTER) != address:
                    continue
                write_register(device, address, LOCK_REGISTER, 1)
                if read_register(device, address, LOCK_REGISTER) == 1:
                    print(f"EEPROM relocked at ID {address}.", flush=True)
                    break
            except RuntimeError:
                continue
        else:
            raise RuntimeError("Could not verify the EEPROM relock. Keep the motor isolated.")

    if exchange(device, OLD, 1, (), 0)[1]:
        raise RuntimeError("The old address still produced a response. Keep the motor isolated.")
    positions = [read_register(device, NEW, POSITION_REGISTER, 2) for _ in range(3)]
    if read_register(device, NEW, LOCK_REGISTER) != 1:
        raise RuntimeError("The new ID is responding, but the EEPROM lock could not be confirmed.")
    print("ID_CHANGE " + json.dumps({"old_id":OLD, "new_id":NEW, "baud":BAUD,
                                     "old_position":before, "new_positions":positions, "locked":True}), flush=True)

