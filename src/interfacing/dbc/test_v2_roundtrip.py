import os
import random
from pathlib import Path

import cantools
import pytest
import yaml

HERE = Path(__file__).resolve().parent
DBC = os.environ.get("DBC", str(HERE / "humanoid.dbc"))
_ROOT = yaml.safe_load((HERE.parent / "can/config/mit_profiles.yaml").read_text())
PROFILES = {**_ROOT["upper"], **_ROOT["lower"]}
V2_IDS = [key for key, prof in PROFILES.items() if prof["family"] == "akv2"]

NAMES = ("MIT_Position", "MIT_Velocity", "MIT_KP", "MIT_KD", "MIT_Torque")
BITS = (16, 12, 12, 12, 12)


@pytest.fixture(scope="module")
def mit():
    db = cantools.database.load_file(DBC, strict=True)
    return db.get_message_by_name("MITControlCmd")


def reference_pack(codes):
    """Independent of the DBC: p16 v12 kp12 kd12 t12, most significant first."""
    p, v, kp, kd, t = codes
    return ((p << 48) | (v << 36) | (kp << 24) | (kd << 12) | t).to_bytes(8, "big")


def dbc_encode(mit, codes):
    return mit.encode(dict(zip(NAMES, codes)))


def dbc_decode(mit, data):
    decoded = mit.decode(data)
    return tuple(decoded[name] for name in NAMES)


# --- Physical <-> raw: a Python copy of the math in mit_protocol.cpp ---

def ranges(prof):
    return [(prof["p_min"], prof["p_max"]), (prof["v_min"], prof["v_max"]),
            (0.0, prof["kp_max"]), (0.0, prof["kd_max"]), (prof["t_min"], prof["t_max"])]


def to_codes(values, prof):
    codes = []
    for i, (x, (lo, hi), bits) in enumerate(zip(values, ranges(prof), BITS)):
        raw = (x - lo) * ((1 << bits) / (hi - lo))
        # Gains (index 2, 3) round to nearest; the others truncate.
        code = int(raw + 0.5) if i in (2, 3) else int(raw)
        codes.append(min(code, (1 << bits) - 1))
    return tuple(codes)


def to_physical(codes, prof):
    values = []
    for i, (code, (lo, hi), bits) in enumerate(zip(codes, ranges(prof), BITS)):
        steps = (1 << bits) if i in (2, 3) else (1 << bits) - 1
        values.append(code * (hi - lo) / steps + lo)
    return values


# --- Tests ---

def test_v2_motors_exist():
    assert V2_IDS, "no akv2 profiles, so the per-motor tests would be skipped"


def test_frame_header(mit):
    assert mit.frame_id == 0          # the motor id is added when sending
    assert not mit.is_extended_frame
    assert mit.length == 8


@pytest.mark.parametrize("index, expected", [
    (0, "FF FF 00 00 00 00 00 00"),
    (1, "00 00 FF F0 00 00 00 00"),
    (2, "00 00 00 0F FF 00 00 00"),
    (3, "00 00 00 00 00 FF F0 00"),
    (4, "00 00 00 00 00 00 0F FF"),
])
def test_one_field_at_a_time(mit, index, expected):
    codes = [0] * 5
    codes[index] = (1 << BITS[index]) - 1
    assert dbc_encode(mit, codes) == bytes.fromhex(expected)


def test_random_raw_roundtrip(mit):
    rng = random.Random(0)  # fixed seed: failures repeat
    for _ in range(10_000):
        codes = tuple(rng.randrange(1 << bits) for bits in BITS)
        data = dbc_encode(mit, codes)
        assert data == reference_pack(codes), codes
        assert dbc_decode(mit, data) == codes


@pytest.mark.parametrize("index", range(5))
def test_out_of_range_raw_codes_are_rejected(mit, index):
    for bad in (-1, 1 << BITS[index]):
        codes = [0] * 5
        codes[index] = bad
        with pytest.raises(Exception):
            dbc_encode(mit, codes)


# Hand-calculated for AK80-64 ranges: p +-12.5, v +-8, kp 500, kd 5, t +-144.
@pytest.mark.parametrize("motor_id", V2_IDS)
@pytest.mark.parametrize("values, expected", [
    ((0.5, 0.0, 10.0, 1.0, 0.0), "85 1E 80 00 52 33 38 00"),
    ((-3.0, 4.0, 123.0, 4.3, -35.0), "61 47 C0 03 F0 DC 36 0E"),
])
def test_golden_vectors(mit, motor_id, values, expected):
    codes = to_codes(values, PROFILES[motor_id])
    assert dbc_encode(mit, codes) == bytes.fromhex(expected)


@pytest.mark.parametrize("motor_id", V2_IDS)
def test_physical_roundtrip(mit, motor_id):
    prof = PROFILES[motor_id]
    limits = ranges(prof)
    rng = random.Random(0)
    cases = [[lo for lo, _ in limits], [hi for _, hi in limits]]
    cases += [[rng.uniform(lo, hi) for lo, hi in limits] for _ in range(2_000)]
    for values in cases:
        data = dbc_encode(mit, to_codes(values, prof))
        back = to_physical(dbc_decode(mit, data), prof)
        for name, sent, got, (lo, hi), bits in zip(NAMES, values, back, limits, BITS):
            step = (hi - lo) / ((1 << bits) - 1)
            assert abs(got - sent) <= step + 1e-9, (name, sent, got)