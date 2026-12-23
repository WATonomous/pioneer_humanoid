#pragma once

#include <array>
#include <cstddef>

// The arm's revolute joints, in ArmPose order: shoulder pitch, roll, yaw, elbow, forearm roll,
// wrist pitch, wrist yaw (pioneer_bimanual_arm_8dof).
constexpr size_t kArmJoints = 7;
using ArmAngles = std::array<double, kArmJoints>;

// Static gravity hold torque (N.m) of one arm (ArmPose order) from the URDF's link masses, base
// upright. q_urdf_rad is the URDF's convention, which the cmd frame matches (in radians).
// The masses are ESTIMATES until the links are weighed: keep gravity_ff_scale at 0 until then.

// LEFT arm, left_shoulder_pitch..left_wrist_yaw.
ArmAngles leftArmGravityHoldTorque(const ArmAngles& q_urdf_rad);

// RIGHT arm, right_shoulder_pitch..right_wrist_yaw.
ArmAngles rightArmGravityHoldTorque(const ArmAngles& q_urdf_rad);
