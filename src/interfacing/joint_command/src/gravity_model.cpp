#include "gravity_model.hpp"

#include <cmath>

namespace {

using Vec3 = std::array<double, 3>;
using Mat3 = std::array<Vec3, 3>; // row-major

struct Link {
  Vec3 origin; // joint origin in the parent link frame (every URDF rpy here is 0)
  Vec3 axis;   // joint axis in the parent frame
  double mass; // child link, kg
  Vec3 com;    // child link COM in the child frame
};

// From assets/pioneer_bimanual_arm_8dof's URDF: each joint's origin and axis in its parent frame,
// its child link's mass and COM. The masses are the URDF's ESTIMATES (the STEP has none): update
// these once the links are weighed. The wrist-yaw link includes both fingers (at 0, open).
constexpr std::array<Link, kArmJoints> kLeftArm = {{
    {{0.021570, 0.163325, 0.060480}, {0, -1, 0}, 1.150000, {-0.001963, 0.074403, 0.000162}},
    {{0.000000, 0.115675, 0.000000}, {1, 0, 0}, 0.750000, {-0.015494, 0.000324, -0.063434}},
    {{-0.007000, 0.000000, -0.116000}, {0, 0, 1}, 0.850000, {-0.000017, 0.000324, -0.106438}},
    {{0.000000, 0.000000, -0.185000}, {0, -1, 0}, 0.750000, {0.000264, 0.000324, -0.048545}},
    {{0.001000, 0.000000, -0.107000}, {0, 0, -1}, 0.450000, {-0.000737, 0.000250, -0.038096}},
    {{-0.001000, 0.000000, -0.054000}, {0, -1, 0}, 0.400000, {0.000637, 0.000325, -0.038447}},
    {{0.000000, 0.000000, -0.060000}, {1, 0, 0}, 0.480000, {0.006401, 0.000619, -0.077121}},
}};

constexpr std::array<Link, kArmJoints> kRightArm = {{
    {{0.021570, -0.163325, 0.060480}, {0, -1, 0}, 1.150000, {-0.001963, -0.074403, 0.000162}},
    {{0.000000, -0.115675, 0.000000}, {-1, 0, 0}, 0.750000, {-0.015494, -0.000324, -0.063434}},
    {{-0.007000, 0.000000, -0.116000}, {0, 0, -1}, 0.850000, {-0.000017, -0.000324, -0.106438}},
    {{0.000000, 0.000000, -0.185000}, {0, -1, 0}, 0.750000, {0.000264, -0.000324, -0.048545}},
    {{0.001000, 0.000000, -0.107000}, {0, 0, 1}, 0.450000, {-0.000737, -0.000250, -0.038096}},
    {{-0.001000, 0.000000, -0.054000}, {0, -1, 0}, 0.400000, {0.000637, -0.000325, -0.038447}},
    {{0.000000, 0.000000, -0.060000}, {-1, 0, 0}, 0.480000, {0.006401, -0.000619, -0.077121}},
}};

constexpr double kGravity = 9.81;

Vec3 add(const Vec3& a, const Vec3& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Vec3 sub(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double dot(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3 mul(const Mat3& m, const Vec3& v) {
  return {dot(m[0], v), dot(m[1], v), dot(m[2], v)};
}

Mat3 mul(const Mat3& a, const Mat3& b) {
  Mat3 out{};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
    }
  }
  return out;
}

// Rodrigues: rotation by q about unit axis k.
Mat3 axisAngle(const Vec3& k, double q) {
  const double s = std::sin(q);
  const double c = 1.0 - std::cos(q);
  const Mat3 K = {{{0, -k[2], k[1]}, {k[2], 0, -k[0]}, {-k[1], k[0], 0}}};
  const Mat3 KK = mul(K, K);
  Mat3 R{};
  for (int r = 0; r < 3; ++r) {
    for (int col = 0; col < 3; ++col) {
      R[r][col] = (r == col ? 1.0 : 0.0) + s * K[r][col] + c * KK[r][col];
    }
  }
  return R;
}

ArmAngles holdTorque(const std::array<Link, kArmJoints>& arm, const ArmAngles& q_urdf_rad) {
  // Forward kinematics in the base frame: joint positions, world axes, link COMs.
  std::array<Vec3, kArmJoints> joint_pos{};
  std::array<Vec3, kArmJoints> joint_axis{};
  std::array<Vec3, kArmJoints> com{};
  Mat3 R = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
  Vec3 p = {0, 0, 0};
  for (size_t i = 0; i < arm.size(); ++i) {
    p = add(p, mul(R, arm[i].origin));
    joint_pos[i] = p;
    joint_axis[i] = mul(R, arm[i].axis);
    R = mul(R, axisAngle(arm[i].axis, q_urdf_rad[i]));
    com[i] = add(p, mul(R, arm[i].com));
  }

  // Gravity's moment about joint i from every link it carries; the joint must cancel it.
  ArmAngles tau{};
  for (size_t i = 0; i < arm.size(); ++i) {
    Vec3 moment = {0, 0, 0};
    for (size_t j = i; j < arm.size(); ++j) {
      const Vec3 weight = {0, 0, -arm[j].mass * kGravity};
      moment = add(moment, cross(sub(com[j], joint_pos[i]), weight));
    }
    tau[i] = -dot(joint_axis[i], moment);
  }
  return tau;
}

} // namespace

ArmAngles leftArmGravityHoldTorque(const ArmAngles& q_urdf_rad) {
  return holdTorque(kLeftArm, q_urdf_rad);
}

ArmAngles rightArmGravityHoldTorque(const ArmAngles& q_urdf_rad) {
  return holdTorque(kRightArm, q_urdf_rad);
}
