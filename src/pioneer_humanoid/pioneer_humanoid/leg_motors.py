"""The leg motors as the joints feel them: reflected rotor inertia, friction and no-load speed. No Isaac imports: shared by
the Isaac config (leg_only.py) and the MuJoCo check (sim2sim_mujoco.py).

Datasheet values from CubeMars' product pages (rotor inertia, back-drive torque, no-load speed at 48 V). Through a reduction
N the rotor inertia grows by N^2, friction by N, and the speed falls by N.

The ankle is two AK60-39 driving the foot through pushrods, so each joint moves both motors. Lengths measured in the CAD
meshes, ankle at zero; change ANKLE_CRANK here if the crank changes. Its ratios vary with the ankle angle (these are at zero),
and its reach is less than the URDF's ankle range: about 27 deg toes down, and only 10 deg either way at 15 deg of roll.
"""
import math

BUS_VOLTAGE = 41.0  # V, the battery in service

# (rotor inertia kg m^2, gear ratio, back-drive torque Nm at the output, no-load speed rad/s at BUS_VOLTAGE)
_RPM = math.pi / 30.0 * BUS_VOLTAGE / 48.0
_AKH70_48 = (1170e-7, 48, 2.22, 35 * _RPM)
_AK80_64 = (564.5e-7, 64, 4.7, 60 * _RPM)  # listed 75 rpm, but KV 80 x 48 V / 64 gives 60: the lower one
_AK60_39 = (305e-7, 39, 1.4, 98 * _RPM)

ANKLE_CRANK = 0.0175  # m, motor axis to rod
ANKLE_FOOT_LEVER = 0.035  # m, ankle pitch axis to rod
ANKLE_ROD_OFFSET = 0.045  # m, ankle roll axis to rod


def _joint(motor, ratio=1.0, count=1):
    """(armature, friction, no-load speed) at a joint driven by ``count`` motors through a further reduction ``ratio``"""
    inertia, gear, friction, speed = motor
    return count * inertia * (gear * ratio) ** 2, count * friction * ratio, speed / ratio


_JOINTS = {
    "Hip_F": _joint(_AKH70_48),
    "Hip_A": _joint(_AK80_64),
    "Hip_R": _joint(_AK80_64),
    "Knee": _joint(_AKH70_48),
    "Ankle_P": _joint(_AK60_39, ANKLE_FOOT_LEVER / ANKLE_CRANK, 2),
    "Ankle_R": _joint(_AK60_39, ANKLE_ROD_OFFSET / ANKLE_CRANK, 2),
}
ARMATURE = {j: v[0] for j, v in _JOINTS.items()}  # kg m^2
FRICTION = {j: v[1] for j, v in _JOINTS.items()}  # Nm
SPEED = {j: v[2] for j, v in _JOINTS.items()}  # rad/s
