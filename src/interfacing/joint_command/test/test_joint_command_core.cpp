// Does the moderation pipeline actually enforce what arm_actuators.yaml claims?
//
// These run against the SHIPPED config files (CONFIG_DIR), not fixtures, so a future edit that
// turns the position clamp off or raises a velocity past 2 rad/s fails here.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "gravity_model.hpp"
#include "joint_command_core.hpp"

namespace {

constexpr double kRateHz = 50.0;
constexpr int kMit = common_msgs::msg::MotorCmd::MIT_CONTROL;
constexpr int kPositionLoop = common_msgs::msg::MotorCmd::POSITION_LOOP;
// ArmPose slots of the fixture's two GL40 wrist joints; the gripper (when configured) comes after.
constexpr size_t kWrist = 5;
constexpr size_t kWristYaw = 6;

// The shipped config (what the node loads).
std::string configPath(const std::string& name) {
  return std::string(CONFIG_DIR) + "/" + name;
}

// test/config: a calibrated, active 7-joint arm + gripper. The shipped arm config can have every
// joint inactive and uncalibrated (a new arm before its bench calibration), which exercises
// nothing.
std::string fixturePath(const std::string& name) {
  return std::string(TEST_CONFIG_DIR) + "/" + name;
}

common_msgs::msg::ArmPose makePose(double shoulder_pitch, double shoulder_roll, double shoulder_yaw,
                                   double elbow_pitch, double elbow_yaw, double wrist_pitch,
                                   double wrist_yaw = 0.0) {
  common_msgs::msg::ArmPose pose;
  pose.shoulder.position = {shoulder_pitch, shoulder_roll, shoulder_yaw};
  pose.elbow.position = {elbow_pitch, elbow_yaw};
  pose.wrist.position = {wrist_pitch, wrist_yaw};
  return pose;
}

// Every joint commanded to the same angle -- enough for limit/velocity behaviour.
common_msgs::msg::ArmPose uniformPose(double deg) {
  return makePose(deg, deg, deg, deg, deg, deg, deg);
}

// A core loaded from the fixture config (test/config).
class ArmFixture : public ::testing::Test {
protected:
  void SetUp() override {
    ASSERT_TRUE(core.loadFromYaml(YAML::LoadFile(fixturePath("arm_calibration.yaml")), "left"));
    ASSERT_TRUE(core.loadSafetyFromYaml(YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"],
                                        kRateHz))
        << core.lastError();
  }

  // Motor-frame feedback for a COMMAND-frame angle (inverse calibration). Motor-frame 0 would
  // put joints far outside their limits.
  std::map<int, double> feedbackForCommandFrame(double cmd_deg) {
    std::map<int, double> feedback;
    for (size_t i = 0; i < core.jointCount(); ++i) {
      const double dir = core.joint(i).direction == 0 ? 1.0 : core.joint(i).direction;
      feedback[static_cast<int>(core.motorId(i))] = dir * (cmd_deg - core.joint(i).zero_offset);
    }
    return feedback;
  }

  // Seed every joint at command-frame 0, which is inside every joint's limits.
  void seedAtCommandZero() {
    const SeedReport report = core.seedPrevTargetsFromFeedback(feedbackForCommandFrame(0.0));
    ASSERT_TRUE(report.out_of_range.empty())
        << "command-frame 0 should be inside every configured limit";
  }

  size_t jointOf(int motor_id) {
    for (size_t i = 0; i < core.jointCount(); ++i) {
      if (static_cast<int>(core.motorId(i)) == motor_id) {
        return i;
      }
    }
    ADD_FAILURE() << "no joint for motor " << motor_id;
    return 0;
  }

  // Healthy feedback for every MIT joint at its last commanded position.
  std::map<int, MotorFeedbackSample> healthyMitFeedback() {
    std::map<int, MotorFeedbackSample> fb;
    for (size_t i = 0; i < core.jointCount(); ++i) {
      if (!core.isMitJoint(i)) {
        continue;
      }
      MotorFeedbackSample s;
      s.position_deg = core.lastMotorCmdDeg()[i];
      s.torque_nm = 0.05;
      s.temperature_c = 30.0;
      s.status = core.safety(i).mit_family == MitDriveFamily::Ak ? 0 : 1; // AK ok / GL II Enable
      s.age_s = 0.01;
      fb[static_cast<int>(core.motorId(i))] = s;
    }
    return fb;
  }

  JointCommandCore core;
};

// Every arm block in the shipped arm_actuators.yaml.
std::vector<std::string> shippedArms() {
  std::vector<std::string> arms;
  for (const auto& kv : YAML::LoadFile(configPath("arm_actuators.yaml"))["safety"]) {
    const std::string key = kv.first.as<std::string>();
    if (key != "units" && key != "global") {
      arms.push_back(key);
    }
  }
  return arms;
}

// One shipped arm, so the safety checks below hold for every arm, not just the left. An arm
// arm_calibration.yaml does not list yet (ids not assigned) borrows the left's mapping: these
// checks are about its arm_actuators.yaml values.
class ShippedArm : public ::testing::TestWithParam<std::string> {
protected:
  void SetUp() override {
    YAML::Node mapping = YAML::LoadFile(configPath("arm_calibration.yaml"));
    if (!mapping[GetParam()]) {
      mapping[GetParam()] = mapping["left"];
    }
    ASSERT_TRUE(core.loadFromYaml(mapping, GetParam()));
    ASSERT_TRUE(core.loadSafetyFromYaml(YAML::LoadFile(configPath("arm_actuators.yaml"))["safety"],
                                        kRateHz))
        << core.lastError();
  }

  JointCommandCore core;
};

} // namespace

INSTANTIATE_TEST_SUITE_P(EveryArm, ShippedArm, ::testing::ValuesIn(shippedArms()),
                         [](const auto& info) { return info.param; });

// ---------------------------------------------------------------------------
// Position limits
// ---------------------------------------------------------------------------

TEST_P(ShippedArm, PositionClampIsEnabledInTheShippedConfig) {
  for (size_t i = 0; i < core.jointCount(); ++i) {
    EXPECT_TRUE(core.safety(i).enable_position_clamp)
        << "joint " << core.jointName(i)
        << " ships with the position clamp DISABLED -- limits would not be enforced";
  }
}

// A joint whose zero or direction is still null must ship inactive (the load above would refuse
// it otherwise), and an inactive joint is never commanded or entered.
TEST_P(ShippedArm, UncalibratedJointsShipInactiveAndGetNoCommand) {
  std::map<int, double> fb;
  for (size_t i = 0; i < core.jointCount(); ++i) {
    if (!core.joint(i).calibrated) {
      EXPECT_FALSE(core.isActive(i)) << core.jointName(i);
    }
    fb[static_cast<int>(core.motorId(i))] = 0.0;
  }
  core.seedPrevTargetsFromFeedback(fb);
  for (const auto& cmd : core.armPoseToMotorCmds(uniformPose(10.0), kMit)) {
    EXPECT_TRUE(core.joint(0).calibrated || cmd.motor_id != core.motorId(0));
    for (size_t i = 0; i < core.jointCount(); ++i) {
      if (cmd.motor_id == core.motorId(i)) {
        EXPECT_TRUE(core.joint(i).calibrated && core.isActive(i)) << core.jointName(i);
      }
    }
  }
}

TEST(ShippedLimbs, MotorIdsAreUniqueAcrossEveryArmAndLeg) {
  std::vector<JointCommandCore> limbs;
  const YAML::Node arm_safety = YAML::LoadFile(configPath("arm_actuators.yaml"))["safety"];
  const YAML::Node leg_safety = YAML::LoadFile(configPath("leg_actuators.yaml"))["safety"];
  for (const std::string side : {"left", "right"}) {
    JointCommandCore arm;
    ASSERT_TRUE(arm.loadFromYaml(YAML::LoadFile(configPath("arm_calibration.yaml")), side));
    ASSERT_TRUE(arm.loadSafetyFromYaml(arm_safety, kRateHz)) << arm.lastError();
    limbs.push_back(arm);
    JointCommandCore leg;
    ASSERT_TRUE(leg.loadFromYaml(YAML::LoadFile(configPath("leg_calibration.yaml")), side, true));
    ASSERT_TRUE(leg.loadSafetyFromYaml(leg_safety, kRateHz)) << leg.lastError();
    limbs.push_back(leg);
  }
  std::vector<const JointCommandCore*> all;
  for (const auto& limb : limbs) {
    all.push_back(&limb);
  }
  const auto clash = findDuplicateMotorIds(all);
  EXPECT_FALSE(clash.has_value()) << *clash;
}

TEST_F(ArmFixture, CommandsNeverLeaveTheConfiguredJointLimits) {
  seedAtCommandZero();
  // Ask for something absurd in both directions and run long enough to get there.
  for (const double target : {+720.0, -720.0}) {
    for (int tick = 0; tick < 2000; ++tick) {
      const auto cmds = core.armPoseToMotorCmds(uniformPose(target), kPositionLoop);
      for (size_t i = 0; i < cmds.size(); ++i) {
        if (!core.joint(i).limit_range) {
          continue;
        }
        const double cmd_frame = core.prevTargets()[i];
        EXPECT_GE(cmd_frame, core.joint(i).lower_limit - 1e-6)
            << core.jointName(i) << " went below its lower limit on tick " << tick;
        EXPECT_LE(cmd_frame, core.joint(i).upper_limit + 1e-6)
            << core.jointName(i) << " went above its upper limit on tick " << tick;
      }
    }
  }
}

TEST_F(ArmFixture, ClampHoldsAfterSmoothing) {
  // The low-pass runs between the two clamps; the second clamp is what guarantees the final
  // value is inside the limits regardless of what smoothing did.
  seedAtCommandZero();
  for (int tick = 0; tick < 500; ++tick) {
    core.armPoseToMotorCmds(uniformPose(1e6), kPositionLoop);
  }
  for (size_t i = 0; i < core.jointCount(); ++i) {
    if (core.joint(i).limit_range) {
      EXPECT_LE(core.prevTargets()[i], core.joint(i).upper_limit + 1e-6) << core.jointName(i);
    }
  }
}

// ---------------------------------------------------------------------------
// Velocity limits -- the number this whole exercise is meant to pin down
// ---------------------------------------------------------------------------

TEST_F(ArmFixture, VelocityMaxIsADegreesPerSecondBound) {
  seedAtCommandZero();
  const size_t joint = 0; // shoulder.pitch
  const double velocity_max = core.safety(joint).velocity_max;
  const double per_tick = velocity_max / kRateHz;

  // Target far outside the limits so the velocity limiter -- not the target -- is what binds.
  double previous = core.prevTargets()[joint];
  double travelled = 0.0;
  const int ticks = static_cast<int>(kRateHz); // exactly one second
  for (int tick = 0; tick < ticks; ++tick) {
    core.armPoseToMotorCmds(uniformPose(1e6), kPositionLoop);
    const double now = core.prevTargets()[joint];
    const double step = std::abs(now - previous);
    EXPECT_LE(step, per_tick + 1e-9) << "tick " << tick << " moved " << step
                                     << " deg, more than velocity_max/rate (" << per_tick << ")";
    travelled += step;
    previous = now;
  }
  // It should also reach the configured speed (the old ordering crawled at 15% of it).
  const double limit_room = core.joint(joint).upper_limit - 0.0;
  const double expected = std::min(velocity_max, limit_room);
  EXPECT_NEAR(travelled, expected, std::max(0.5, per_tick * 2))
      << "one second of streaming moved " << travelled << " deg; velocity_max is " << velocity_max
      << " deg/s";
}

TEST_F(ArmFixture, SpeedDoesNotDependOnHowOftenArmPoseArrives) {
  // The pipeline advances per tick: same ticks, same result, however many poses arrived.
  JointCommandCore other;
  ASSERT_TRUE(other.loadFromYaml(YAML::LoadFile(fixturePath("arm_calibration.yaml")), "left"));
  ASSERT_TRUE(other.loadSafetyFromYaml(YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"],
                                       kRateHz));
  seedAtCommandZero();
  other.seedPrevTargetsFromFeedback(feedbackForCommandFrame(0.0));

  for (int tick = 0; tick < 100; ++tick) {
    core.armPoseToMotorCmds(uniformPose(30.0), kPositionLoop);
    other.armPoseToMotorCmds(uniformPose(30.0), kPositionLoop);
  }
  for (size_t i = 0; i < core.jointCount(); ++i) {
    EXPECT_DOUBLE_EQ(core.prevTargets()[i], other.prevTargets()[i]) << core.jointName(i);
  }
}

TEST_F(ArmFixture, DeltaLimitBindsWhenItIsTighterThanTheVelocityLimit) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  cfg["global"]["velocity_max"] = 1000.0; // effectively disable the velocity limiter
  cfg["global"]["delta_max"] = 0.05;
  cfg["global"]["enable_low_pass"] = false;
  for (const auto& group : {"shoulder", "elbow", "wrist"}) {
    for (auto joint : cfg["left"][group]) {
      joint.second["velocity_max"] = 1000.0;
      joint.second["delta_max"] = 0.05;
    }
  }
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  seedAtCommandZero();

  double previous = core.prevTargets()[0];
  for (int tick = 0; tick < 50; ++tick) {
    core.armPoseToMotorCmds(uniformPose(1e6), kPositionLoop);
    const double now = core.prevTargets()[0];
    EXPECT_LE(std::abs(now - previous), 0.05 + 1e-9) << "delta_max not enforced on tick " << tick;
    previous = now;
  }
}

TEST_P(ShippedArm, ShippedVelocitiesStayUnderTwoRadPerSecond) {
  // 2 rad/s = 114.6 deg/s per joint while the arm is being brought up.
  constexpr double kCeilingDps = 114.59;
  for (size_t i = 0; i < core.jointCount(); ++i) {
    EXPECT_LE(core.safety(i).velocity_max, kCeilingDps)
        << core.jointName(i) << " ships with velocity_max above 2 rad/s";
    EXPECT_GT(core.safety(i).velocity_max, 0.0) << core.jointName(i);
  }
}

// ---------------------------------------------------------------------------
// Seeding from real feedback
// ---------------------------------------------------------------------------

TEST_F(ArmFixture, FirstCommandRampsFromTheMeasuredPoseNotFromZero) {
  // The arm is parked at command-frame +2 deg, nowhere near 0 in the motor frame.
  const double parked = 2.0;
  const SeedReport report = core.seedPrevTargetsFromFeedback(feedbackForCommandFrame(parked));
  EXPECT_EQ(report.matched, core.jointCount());
  EXPECT_TRUE(report.out_of_range.empty());

  for (size_t i = 0; i < core.jointCount(); ++i) {
    // The inverse mapping must recover the command-frame pose, including direction = -1.
    EXPECT_NEAR(core.prevTargets()[i], parked, 1e-9)
        << core.jointName(i) << " (direction " << core.joint(i).direction << ", zero_offset "
        << core.joint(i).zero_offset << ")";
  }

  // The first tick must move no further than one velocity step from that seeded pose.
  const std::vector<double> before = core.prevTargets();
  core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  for (size_t i = 0; i < core.jointCount(); ++i) {
    const double step = std::abs(core.prevTargets()[i] - before[i]);
    EXPECT_LE(step, core.safety(i).velocity_max / kRateHz + 1e-9)
        << core.jointName(i) << " jumped " << step << " deg on its first command";
  }
}

TEST_F(ArmFixture, MotorsWithoutFeedbackAreReportedNotSilentlyZeroed) {
  std::map<int, double> feedback;
  const double dir = core.joint(0).direction == 0 ? 1.0 : core.joint(0).direction;
  feedback[static_cast<int>(core.motorId(0))] =
      dir * (0.0 - core.joint(0).zero_offset); // only one joint reporting
  const SeedReport report = core.seedPrevTargetsFromFeedback(feedback);
  EXPECT_EQ(report.matched, 1u);
  EXPECT_EQ(report.unmatched.size(), core.jointCount() - 1);
  EXPECT_NE(report.describe().find("without feedback"), std::string::npos);
}

TEST_F(ArmFixture, UnpoweredJointsAreExcludedUntilTheNextSeed) {
  // One motor powered: silent ones must not be ramped from an assumed 0.
  std::map<int, double> feedback;
  const double dir = core.joint(0).direction == 0 ? 1.0 : core.joint(0).direction;
  feedback[static_cast<int>(core.motorId(0))] = dir * (0.0 - core.joint(0).zero_offset);
  core.seedPrevTargetsFromFeedback(feedback);

  EXPECT_FALSE(core.isBlocked(0));
  for (size_t i = 1; i < core.jointCount(); ++i) {
    EXPECT_TRUE(core.isBlocked(i)) << core.jointName(i);
  }
  const auto cmds = core.armPoseToMotorCmds(uniformPose(10.0), kPositionLoop);
  bool powered_commanded = false;
  for (const auto& cmd : cmds) {
    if (cmd.motor_id == core.motorId(0)) {
      powered_commanded = true;
      continue;
    }
    // Only a silent MIT joint gets anything, and only zero stiffness.
    EXPECT_EQ(cmd.control_type, kMit) << "motor " << static_cast<int>(cmd.motor_id);
    EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
  }
  EXPECT_TRUE(powered_commanded);

  // Re-seeding with every motor reporting lifts the exclusion: it is not sticky.
  core.seedPrevTargetsFromFeedback(feedbackForCommandFrame(0.0));
  for (size_t i = 0; i < core.jointCount(); ++i) {
    EXPECT_FALSE(core.isBlocked(i)) << core.jointName(i);
  }
}

TEST_F(ArmFixture, JointFoundOutsideItsOwnLimitsIsFlaggedAndExcluded) {
  // A joint found outside its limits (stale calibration) must be excluded, not clamped.
  std::map<int, double> feedback = feedbackForCommandFrame(0.0);
  const size_t wrist = kWrist;
  feedback[static_cast<int>(core.motorId(wrist))] = 140.0; // where the real GL40 actually sits

  const SeedReport report = core.seedPrevTargetsFromFeedback(feedback);
  ASSERT_EQ(report.out_of_range.size(), 1u);
  EXPECT_EQ(report.out_of_range[0], wrist);

  core.blockJoints(report.out_of_range);
  EXPECT_TRUE(core.isBlocked(wrist));

  // A blocked MIT joint is still commanded -- but limp (zero gains), never toward a target.
  const auto cmds = core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  for (const auto& cmd : cmds) {
    if (cmd.motor_id == core.motorId(wrist)) {
      EXPECT_EQ(cmd.control_type, kMit);
      EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
      EXPECT_FLOAT_EQ(cmd.kd, 0.0f);
    }
  }
}

// ---------------------------------------------------------------------------
// MIT: per-joint control type, gains, and the watchdog
// ---------------------------------------------------------------------------

TEST_F(ArmFixture, MitJointsUseTheirDriveFamilyAndAkJointsDamp) {
  const size_t wrist = kWrist;
  EXPECT_TRUE(core.isMitJoint(wrist)) << "the GL40 wrist must run MIT_CONTROL";
  EXPECT_EQ(core.safety(wrist).mit_family, MitDriveFamily::Gl2);
  for (size_t i = 0; i < wrist; ++i) {
    if (!core.isMitJoint(i)) {
      continue;
    }
    EXPECT_EQ(core.safety(i).mit_family, MitDriveFamily::Ak) << core.jointName(i);
    EXPECT_EQ(core.safety(i).mit_fault_action, MitFaultAction::Damp)
        << core.jointName(i) << ": a limp AK joint drops the arm";
  }
}

TEST_F(ArmFixture, MitCommandsCarryRadiansAndTheConfiguredGains) {
  seedAtCommandZero();
  const auto cmds = core.armPoseToMotorCmds(uniformPose(10.0), kPositionLoop);

  for (size_t i = 0; i < core.jointCount(); ++i) {
    const auto cmd = std::find_if(cmds.begin(), cmds.end(),
                                  [&](const auto& c) { return c.motor_id == core.motorId(i); });
    ASSERT_NE(cmd, cmds.end()) << "no command for " << core.jointName(i);
    if (!core.isMitJoint(i)) {
      EXPECT_EQ(cmd->control_type, kPositionLoop) << "non-MIT joints keep the node default";
      continue;
    }
    EXPECT_EQ(cmd->control_type, kMit) << core.jointName(i);
    EXPECT_FLOAT_EQ(cmd->kp, static_cast<float>(core.safety(i).mit_kp));
    EXPECT_FLOAT_EQ(cmd->kd, static_cast<float>(core.safety(i).mit_kd));
    // Position must be radians for MIT (degrees for POSITION_LOOP).
    EXPECT_NEAR(cmd->position, core.lastMotorCmdDeg()[i] * M_PI / 180.0, 1e-5);
  }
}

TEST_P(ShippedArm, ShippedMitGainsSatisfyTheStallTorqueRule) {
  for (size_t i = 0; i < core.jointCount(); ++i) {
    if (!core.isMitJoint(i)) {
      continue;
    }
    const auto& s = core.safety(i);
    EXPECT_GT(s.mit_kp, 0.0) << core.jointName(i);
    EXPECT_GT(s.mit_kd, 0.0) << core.jointName(i) << ": kd = 0 makes a GL II oscillate";
    const double worst =
        JointCommandCore::quantiseKp(s.mit_kp) * s.mit_max_track_err * M_PI / 180.0;
    EXPECT_LE(worst, s.mit_peak_torque.value_or(s.mit_max_torque))
        << core.jointName(i) << ": a stalled joint would pull " << worst << " N.m";
  }
}

TEST_F(ArmFixture, UnsafeMitGainsAreRefusedAtLoadTime) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  // 1.46 N.m/rad * 12 deg = 0.306 N.m, over the 0.3 ceiling -> must be refused.
  cfg["left"]["wrist"]["pitch"]["mit_kp"] = 1.46;
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("exceeds mit_max_torque"), std::string::npos) << core.lastError();

  // 1.34 (raw 11 = 1.3428) * 12 deg = 0.281 N.m -> allowed.
  cfg["left"]["wrist"]["pitch"]["mit_kp"] = 1.34;
  EXPECT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();

  // kd = 0 is refused outright, whatever kp is.
  cfg["left"]["wrist"]["pitch"]["mit_kd"] = 0.0;
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("mit_kd"), std::string::npos) << core.lastError();
}

TEST_F(ArmFixture, GainQuantisationMatchesWhatTheDriveApplies) {
  // 12-bit codes over 0..500 (kp) and 0..5 (kd): the drive can only apply multiples.
  EXPECT_NEAR(JointCommandCore::quantiseKp(1.22), 10 * (500.0 / 4096), 1e-9);
  EXPECT_NEAR(JointCommandCore::quantiseKp(0.61), 5 * (500.0 / 4096), 1e-9);
  EXPECT_NEAR(JointCommandCore::quantiseKd(0.0098), 8 * (5.0 / 4096), 1e-9);
}

TEST_F(ArmFixture, MitWatchdogCatchesEveryFaultCondition) {
  seedAtCommandZero();
  const size_t wrist = kWrist;
  const int id = static_cast<int>(core.motorId(wrist));
  core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  const auto healthy_all = healthyMitFeedback();
  EXPECT_FALSE(core.checkMitFaults(healthy_all).has_value());
  const MotorFeedbackSample healthy = healthy_all.at(id);

  // Fault only the wrist; every other MIT joint stays healthy.
  auto expectFault = [&](MotorFeedbackSample sample, const std::string& needle) {
    auto fb = healthy_all;
    fb[id] = sample;
    const auto fault = core.checkMitFaults(fb);
    ASSERT_TRUE(fault.has_value()) << "expected a fault mentioning " << needle;
    EXPECT_NE(fault->find(needle), std::string::npos) << *fault;
  };

  MotorFeedbackSample over_torque = healthy;
  over_torque.torque_nm = 0.45; // above mit_max_torque 0.3
  expectFault(over_torque, "torque");

  MotorFeedbackSample lagging = healthy;
  lagging.position_deg = healthy.position_deg + 30.0; // above mit_max_track_err 12
  expectFault(lagging, "tracking error");

  MotorFeedbackSample stale = healthy;
  stale.age_s = 0.5; // above mit_feedback_timeout 0.2
  expectFault(stale, "old");

  MotorFeedbackSample faulted = healthy;
  faulted.status = 0xA; // over-current
  expectFault(faulted, "fault status");

  // No feedback at all for a MIT joint is itself a fault.
  const auto missing = core.checkMitFaults({});
  ASSERT_TRUE(missing.has_value());
  EXPECT_NE(missing->find("no MIT feedback"), std::string::npos) << *missing;
}

TEST_F(ArmFixture, SafeMitCommandsHaveZeroStiffnessSoTheyCannotMoveAnything) {
  const auto safe = core.mitSafeCommands();
  ASSERT_FALSE(safe.empty());
  for (const auto& cmd : safe) {
    const auto& s = core.safety(jointOf(cmd.motor_id));
    EXPECT_EQ(cmd.control_type, kMit);
    EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
    // Limp joints (the GL40 wrist) get no damping; damped AK joints get mit_fault_kd.
    const double kd = s.mit_fault_action == MitFaultAction::Damp ? s.mit_fault_kd : 0.0;
    EXPECT_FLOAT_EQ(cmd.kd, static_cast<float>(kd));
    EXPECT_FLOAT_EQ(cmd.torque, 0.0f);
  }
  const auto enter = core.mitModeCommands(common_msgs::msg::MotorCmd::MIT_ENTER);
  ASSERT_EQ(enter.size(), safe.size());
  EXPECT_EQ(enter[0].control_type, common_msgs::msg::MotorCmd::MIT_ENTER);
}

// ---------------------------------------------------------------------------
// MIT on an AK (gravity-loaded) joint. Elbow yaw is pinned to known MIT values in a copy of the
// shipped config, so these don't depend on bench tuning.
// ---------------------------------------------------------------------------

namespace {

constexpr size_t kElbowRoll = 4;

YAML::Node configWithAkElbowRollOnMit(bool with_fault_kd = true) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  YAML::Node j = cfg["left"]["elbow"]["yaw"];
  j["control_type"] = 0;
  j["mit_family"] = "ak";
  j["mit_kp"] = 8.0; // quantised 8.06 * 12 deg = 1.69 N.m <= 5
  j["mit_kd"] = 0.4;
  j["mit_max_torque"] = 5.0;
  j["mit_max_track_err"] = 12.0; // pinned: the fixture's global may be looser
  j.remove("mit_peak_torque");
  if (with_fault_kd) {
    j["mit_fault_kd"] = 0.5;
  } else {
    j.remove("mit_fault_kd");
    cfg["global"].remove("mit_fault_kd"); // or the joint inherits the global one
  }
  return cfg;
}

} // namespace

TEST_F(ArmFixture, AkMitJointDefaultsToDampAndRequiresAFaultKd) {
  EXPECT_FALSE(core.loadSafetyFromYaml(configWithAkElbowRollOnMit(false), kRateHz));
  EXPECT_NE(core.lastError().find("mit_fault_kd"), std::string::npos) << core.lastError();

  ASSERT_TRUE(core.loadSafetyFromYaml(configWithAkElbowRollOnMit(), kRateHz)) << core.lastError();
  EXPECT_EQ(core.safety(kElbowRoll).mit_fault_action, MitFaultAction::Damp);
  EXPECT_EQ(core.safety(kWrist).mit_fault_action, MitFaultAction::Limp)
      << "the GL40 wrist keeps its limp default";
  EXPECT_TRUE(core.hasDampedMitJoints());
}

TEST_F(ArmFixture, DampedJointIsHeldWithDampingNotDroppedOrExited) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithAkElbowRollOnMit(), kRateHz)) << core.lastError();
  const int elbow = static_cast<int>(core.motorId(kElbowRoll));
  const int wrist = static_cast<int>(core.motorId(kWrist));

  bool saw_elbow = false;
  for (const auto& cmd : core.mitSafeCommands()) {
    EXPECT_FLOAT_EQ(cmd.kp, 0.0f) << "a safe command must never have stiffness";
    if (cmd.motor_id == elbow) {
      saw_elbow = true;
      EXPECT_FLOAT_EQ(cmd.kd, 0.5f);
    }
  }
  EXPECT_TRUE(saw_elbow);

  const auto damped = core.mitSafeCommands(/*damped_only=*/true);
  EXPECT_TRUE(std::any_of(damped.begin(), damped.end(),
                          [&](const auto& c) { return c.motor_id == elbow; }));
  for (const auto& cmd : damped) {
    EXPECT_NE(cmd.motor_id, wrist) << "the GL40 wrist is limp, not damped";
  }

  // The fault path exits only Limp joints (the GL40s): exiting the elbow would cut its damping.
  std::vector<int> exited;
  for (const auto& cmd : core.mitModeCommands(common_msgs::msg::MotorCmd::MIT_EXIT, true)) {
    exited.push_back(cmd.motor_id);
  }
  std::vector<int> limp = {wrist, static_cast<int>(core.motorId(kWristYaw))};
  if (core.hasGripper()) {
    limp.push_back(core.motorId(JointCommandCore::kGripperJoint));
  }
  EXPECT_EQ(exited, limp);
}

TEST_F(ArmFixture, AkStatusOneIsOverTemperatureNotEnable) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithAkElbowRollOnMit(), kRateHz)) << core.lastError();
  seedAtCommandZero();
  core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  const int elbow = static_cast<int>(core.motorId(kElbowRoll));

  // AK status 0 = no fault, GL II status 1 = Enable.
  auto fb = healthyMitFeedback();
  EXPECT_FALSE(core.checkMitFaults(fb).has_value());

  fb[elbow].status = 1; // AK: motor over-temperature
  const auto fault = core.checkMitFaults(fb);
  ASSERT_TRUE(fault.has_value());
  EXPECT_NE(fault->find("elbow.yaw"), std::string::npos) << *fault;
  EXPECT_NE(fault->find("AK error code"), std::string::npos) << *fault;
}

TEST_F(ArmFixture, BlockedAkJointGetsDampingInsteadOfGoingLimp) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithAkElbowRollOnMit(), kRateHz)) << core.lastError();
  seedAtCommandZero();
  core.blockJoints({kElbowRoll});
  const int elbow = static_cast<int>(core.motorId(kElbowRoll));
  bool seen = false;
  for (const auto& cmd : core.armPoseToMotorCmds(uniformPose(5.0), kPositionLoop)) {
    if (cmd.motor_id == elbow) {
      seen = true;
      EXPECT_EQ(cmd.control_type, kMit);
      EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
      EXPECT_FLOAT_EQ(cmd.kd, 0.5f);
    }
  }
  EXPECT_TRUE(seen);
}

TEST_F(ArmFixture, UnknownMitFamilyOrFaultActionIsRefused) {
  YAML::Node cfg = configWithAkElbowRollOnMit();
  cfg["left"]["elbow"]["yaw"]["mit_family"] = "ak80";
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("mit_family"), std::string::npos) << core.lastError();

  cfg = configWithAkElbowRollOnMit();
  cfg["left"]["elbow"]["yaw"]["mit_fault_action"] = "brake";
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("mit_fault_action"), std::string::npos) << core.lastError();
}

TEST_F(ArmFixture, RejectsAMalformedArmPose) {
  seedAtCommandZero();
  common_msgs::msg::ArmPose pose;
  pose.shoulder.position = {1.0}; // too few
  EXPECT_THROW(core.armPoseToMotorCmds(pose, kPositionLoop), std::runtime_error);

  // The old arm's 6-joint pose (no wrist yaw) is refused, not padded with 0.
  pose = uniformPose(0.0);
  pose.wrist.position = {0.0};
  EXPECT_THROW(core.armPoseToMotorCmds(pose, kPositionLoop), std::runtime_error);
}

// ---------------------------------------------------------------------------
// Gravity feed-forward
// ---------------------------------------------------------------------------

namespace {

constexpr size_t kShoulderPitch = 0;
constexpr double kDeg = 3.14159265358979323846 / 180.0;

ArmAngles degToRad(const ArmAngles& deg) {
  ArmAngles rad{};
  for (size_t i = 0; i < deg.size(); ++i) {
    rad[i] = deg[i] * kDeg;
  }
  return rad;
}

// Shoulder pitch pinned to known AK MIT values (independent of bench tuning) with gravity
// feed-forward.
YAML::Node configWithShoulderPitchFf(double scale = 1.0, double max_torque = 5.5) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  YAML::Node j = cfg["left"]["shoulder"]["pitch"];
  j["control_type"] = 0;
  j["mit_family"] = "ak";
  j["mit_kp"] = 15.0; // quantised 15.01 * 12 deg = 3.14 N.m
  j["mit_kd"] = 0.8;
  j["mit_max_torque"] = 10.0;
  j["mit_max_track_err"] = 12.0; // pinned: the fixture's global may be looser
  j.remove("mit_peak_torque");   // the cap below is mit_max_torque
  j["mit_fault_kd"] = 1.0;
  j["gravity_ff_scale"] = scale;
  j["gravity_ff_max_torque"] = max_torque;
  return cfg;
}

} // namespace

// Reference values from an independent numpy evaluation of the 8dof URDF chain, itself checked
// against MuJoCo's gravity torque (qfrc_bias at rest) on the compiled 8dof model.
TEST(GravityModel, MatchesTheUrdfReference) {
  const auto hang = leftArmGravityHoldTorque(degToRad({0, 0, 0, 0, 0, 0, 0}));
  for (const double t : hang) {
    EXPECT_LT(std::abs(t), 0.35) << "arm hanging straight down carries almost no joint load";
  }

  const auto out = leftArmGravityHoldTorque(degToRad({90, 0, 0, 0, 0, 0, 0}));
  EXPECT_NEAR(out[0], 11.646, 0.01) << "4.83 kg arm straight out forward";
  EXPECT_NEAR(out[3], 3.184, 0.01);
  EXPECT_NEAR(out[5], 0.797, 0.01);

  const auto back = leftArmGravityHoldTorque(degToRad({-30, 0, 0, 0, 0, 0, 0}));
  EXPECT_NEAR(back[0], -6.084, 0.01) << "swung back: the holding torque flips sign";

  const auto elbow = leftArmGravityHoldTorque(degToRad({0, 0, 0, 90, 0, 0, 0}));
  EXPECT_NEAR(elbow[0], 2.847, 0.01);
  EXPECT_NEAR(elbow[3], 3.184, 0.01) << "forearm out level";

  const ArmAngles expected = {4.782, 3.908, 1.319, 1.756, 0.217, 0.233, 0.303};
  const auto mixed = leftArmGravityHoldTorque(degToRad({20, 30, -40, 50, 10, -20, 15}));
  for (size_t i = 0; i < kArmJoints; ++i) {
    EXPECT_NEAR(mixed[i], expected[i], 0.01) << "joint " << i;
  }
}

// The right arm is the left mirrored, with axes chosen so the same angles give the mirror pose:
// its own link table, the same hold torques.
TEST(GravityModel, RightArmMirrorsTheLeft) {
  const ArmAngles expected = {4.645, -3.723, -1.307, 1.756, -0.048, 0.384, -0.090};
  const ArmAngles q = degToRad({20, -30, 40, 50, 10, -20, 15});
  const auto right = rightArmGravityHoldTorque(q);
  const auto left = leftArmGravityHoldTorque(q);
  for (size_t i = 0; i < kArmJoints; ++i) {
    EXPECT_NEAR(right[i], expected[i], 0.01) << "joint " << i;
    EXPECT_NEAR(right[i], left[i], 1e-9) << "joint " << i;
  }
}

TEST_F(ArmFixture, ShippedFeedForwardOnlyWhereEnabledAndWithinItsCap) {
  seedAtCommandZero();
  for (int tick = 0; tick < 60; ++tick) {
    for (const auto& cmd : core.armPoseToMotorCmds(makePose(30, 0, -30, 30, 0, 0), kPositionLoop)) {
      const auto& s = core.safety(jointOf(cmd.motor_id));
      if (s.gravity_ff_scale <= 0.0) {
        EXPECT_FLOAT_EQ(cmd.torque, 0.0f) << "motor " << static_cast<int>(cmd.motor_id);
      } else {
        EXPECT_LE(std::abs(cmd.torque), s.gravity_ff_max_torque + 1e-6)
            << "motor " << static_cast<int>(cmd.motor_id);
      }
    }
  }
}

TEST_F(ArmFixture, FeedForwardRampsInAfterSeedingAndMatchesTheModel) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchFf(), kRateHz)) << core.lastError();
  const auto pose = makePose(20, 0, 0, 0, 0, 0);
  std::map<int, double> fb = feedbackForCommandFrame(0.0);
  fb[core.motorId(kShoulderPitch)] =
      core.joint(kShoulderPitch).direction * (20.0 - core.joint(kShoulderPitch).zero_offset);
  ASSERT_TRUE(core.seedPrevTargetsFromFeedback(fb).out_of_range.empty());

  const double full = core.joint(kShoulderPitch).direction * 3.699; // numpy reference
  const int id = core.motorId(kShoulderPitch);
  auto torqueOf = [&](const std::vector<common_msgs::msg::MotorCmd>& cmds) {
    for (const auto& cmd : cmds) {
      if (cmd.motor_id == id) {
        return static_cast<double>(cmd.torque);
      }
    }
    ADD_FAILURE() << "no command for shoulder pitch";
    return 0.0;
  };

  EXPECT_NEAR(torqueOf(core.armPoseToMotorCmds(pose, kPositionLoop)), full / kRateHz, 1e-3)
      << "first tick after a seed carries 1/50 of the feed-forward, not all of it";
  double t = 0.0;
  for (int tick = 0; tick < 60; ++tick) {
    t = torqueOf(core.armPoseToMotorCmds(pose, kPositionLoop));
  }
  EXPECT_NEAR(t, full, 0.01);
  EXPECT_NEAR(core.lastGravityTorqueMotor()[kShoulderPitch], full, 0.01);

  core.seedPrevTargetsFromFeedback(fb);
  EXPECT_LT(std::abs(torqueOf(core.armPoseToMotorCmds(pose, kPositionLoop))), 0.1)
      << "a re-seed restarts the ramp";
}

TEST_F(ArmFixture, FeedForwardIsClampedAndFollowsTheMotorDirection) {
  const auto pose = makePose(20, 0, 0, 0, 0, 0);
  const int dir = core.joint(kShoulderPitch).direction;
  const int id = core.motorId(kShoulderPitch);
  auto seedAtPitch20 = [&]() {
    std::map<int, double> fb = feedbackForCommandFrame(0.0);
    fb[id] = core.joint(kShoulderPitch).direction * (20.0 - core.joint(kShoulderPitch).zero_offset);
    ASSERT_TRUE(core.seedPrevTargetsFromFeedback(fb).out_of_range.empty());
  };
  auto settle = [&]() {
    float torque = 0.0f;
    for (int tick = 0; tick < 60; ++tick) {
      for (const auto& cmd : core.armPoseToMotorCmds(pose, kPositionLoop)) {
        if (cmd.motor_id == id) {
          torque = cmd.torque;
        }
      }
    }
    return torque;
  };

  // cmd 20 = URDF 20: 3.70 N.m wanted, clamped to 1.0.
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchFf(1.0, 1.0), kRateHz))
      << core.lastError();
  seedAtPitch20();
  EXPECT_FLOAT_EQ(settle(), static_cast<float>(dir * 1.0));

  // Flipping the motor's direction flips the torque it is sent.
  YAML::Node mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  mapping["left"]["shoulder"]["pitch"]["direction"] = -dir;
  ASSERT_TRUE(core.loadFromYaml(mapping, "left"));
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchFf(1.0, 1.0), kRateHz))
      << core.lastError();
  seedAtPitch20();
  EXPECT_FLOAT_EQ(settle(), static_cast<float>(-dir * 1.0));
}

TEST_F(ArmFixture, RemovedUrdfMappingKeysAreRefused) {
  // The command frame is the URDF frame; a leftover key (even an identity one) is refused so a
  // stale -1 can never be silently ignored.
  for (const char* key : {"urdf_direction", "urdf_offset_deg"}) {
    YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
    cfg["left"]["elbow"]["pitch"][key] = 1;
    EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz)) << key;
    EXPECT_NE(core.lastError().find(key), std::string::npos) << core.lastError();

    cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
    cfg["global"][key] = 1;
    EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz)) << "global " << key;
  }
}

TEST_F(ArmFixture, BlockedJointZeroesAllFeedForward) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchFf(), kRateHz)) << core.lastError();
  // Shoulder pitch at 20 deg: a real load (3.70 N.m) that blocking must still zero.
  std::map<int, double> fb = feedbackForCommandFrame(0.0);
  fb[core.motorId(kShoulderPitch)] =
      core.joint(kShoulderPitch).direction * (20.0 - core.joint(kShoulderPitch).zero_offset);
  ASSERT_TRUE(core.seedPrevTargetsFromFeedback(fb).out_of_range.empty());
  core.blockJoints({kElbowRoll});
  for (int tick = 0; tick < 60; ++tick) {
    for (const auto& cmd : core.armPoseToMotorCmds(makePose(20, 0, 0, 0, 0, 0), kPositionLoop)) {
      EXPECT_FLOAT_EQ(cmd.torque, 0.0f) << "an unknown joint angle makes every load unknown";
    }
  }
}

TEST_F(ArmFixture, UnsafeGravityFeedForwardConfigIsRefused) {
  EXPECT_FALSE(core.loadSafetyFromYaml(configWithShoulderPitchFf(1.0, 7.0), kRateHz))
      << "3.14 N.m of PD + 7 N.m of feed-forward exceeds the 10 N.m ceiling";
  EXPECT_NE(core.lastError().find("gravity_ff_max_torque"), std::string::npos) << core.lastError();

  EXPECT_FALSE(core.loadSafetyFromYaml(configWithShoulderPitchFf(1.0, 0.0), kRateHz));

  // The scale may reach 5x the model (the clamp still caps the torque), not more.
  EXPECT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchFf(5.0, 0.5), kRateHz))
      << core.lastError();
  EXPECT_FALSE(core.loadSafetyFromYaml(configWithShoulderPitchFf(5.1, 0.5), kRateHz));
  EXPECT_NE(core.lastError().find("gravity_ff_scale must be in [0, 5]"), std::string::npos)
      << core.lastError();

  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  cfg["left"]["elbow"]["pitch"]["control_type"] = kPositionLoop;
  cfg["left"]["elbow"]["pitch"]["gravity_ff_scale"] = 1.0;
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("POSITION_LOOP"), std::string::npos) << core.lastError();
}

// The right arm runs the right-arm model (the same torques as the left for the same angles: the
// arms are mirrored, see GravityModel.RightArmMirrorsTheLeft).
TEST_F(ArmFixture, RightArmFeedForwardUsesTheRightArmModel) {
  YAML::Node mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  mapping["right"] = mapping["left"];
  ASSERT_TRUE(core.loadFromYaml(mapping, "right"));
  YAML::Node right_ff = configWithShoulderPitchFf();
  right_ff["right"] = right_ff["left"];
  ASSERT_TRUE(core.loadSafetyFromYaml(right_ff, kRateHz)) << core.lastError();
  seedAtCommandZero();
  for (int tick = 0; tick < 120; ++tick) {
    core.armPoseToMotorCmds(makePose(30, 0, 0, 0, 0, 0), kPositionLoop);
  }
  const double right = rightArmGravityHoldTorque(degToRad({30, 0, 0, 0, 0, 0, 0}))[kShoulderPitch];
  EXPECT_NEAR(right, 5.562, 0.01);
  EXPECT_NEAR(core.lastGravityTorqueMotor()[kShoulderPitch],
              core.joint(kShoulderPitch).direction * right, 0.01);
}

TEST_F(ArmFixture, UnpoweredJointUsesItsGravityAssumptionOnlyWhenSet) {
  constexpr size_t kElbowPitch = 3;
  const auto pose = makePose(20, 0, 0, 0, 0, 0);
  const int pitch_id = core.motorId(kShoulderPitch);
  auto seedWithElbowPitchSilent = [&]() {
    std::map<int, double> fb = feedbackForCommandFrame(0.0);
    fb[pitch_id] =
        core.joint(kShoulderPitch).direction * (20.0 - core.joint(kShoulderPitch).zero_offset);
    fb.erase(core.motorId(kElbowPitch));
    const SeedReport report = core.seedPrevTargetsFromFeedback(fb);
    ASSERT_EQ(report.unmatched.size(), 1u);
  };
  auto settledTorque = [&]() {
    double t = 0.0;
    for (int tick = 0; tick < 60; ++tick) {
      for (const auto& cmd : core.armPoseToMotorCmds(pose, kPositionLoop)) {
        if (cmd.motor_id == pitch_id) {
          t = cmd.torque;
        }
      }
    }
    return t;
  };

  // Elbow pitch: no assumption, whatever the shipped file says.
  YAML::Node cfg = configWithShoulderPitchFf();
  cfg["left"]["elbow"]["pitch"].remove("gravity_assume_deg");
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  seedWithElbowPitchSilent();
  EXPECT_FLOAT_EQ(settledTorque(), 0.0f) << "unpowered with no assumption: angle unknown";

  cfg["left"]["elbow"]["pitch"]["gravity_assume_deg"] = -90.0;
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  seedWithElbowPitchSilent();
  EXPECT_NEAR(settledTorque(), core.joint(kShoulderPitch).direction * -0.403, 0.01)
      << "reference: pitch 20, elbow assumed -90";

  // Out of range is a calibration mismatch, not an unpowered joint: never assumed.
  core.seedPrevTargetsFromFeedback(feedbackForCommandFrame(0.0));
  core.blockJoints({kElbowPitch});
  EXPECT_FLOAT_EQ(settledTorque(), 0.0f);
}

// ---------------------------------------------------------------------------
// Gripper (GL40, after the wrist): position 0 open .. 1 closed, driven only when the pose asks
// ---------------------------------------------------------------------------

namespace {

constexpr size_t kGripper = JointCommandCore::kGripperJoint;

common_msgs::msg::ArmPose poseWithGripper(double position) {
  common_msgs::msg::ArmPose pose = uniformPose(0.0);
  pose.include_gripper = true;
  pose.gripper_position = position;
  return pose;
}

} // namespace

TEST_F(ArmFixture, GripperPositionMapsOpenToZeroAndClosedToTheUpperLimit) {
  seedAtCommandZero();
  const double closed = core.joint(kGripper).upper_limit;
  auto settle = [&](double position) {
    for (int tick = 0; tick < 2000; ++tick) {
      core.armPoseToMotorCmds(poseWithGripper(position), kPositionLoop);
    }
    return core.prevTargets()[kGripper];
  };

  core.armPoseToMotorCmds(poseWithGripper(1.0), kPositionLoop);
  EXPECT_LE(core.prevTargets()[kGripper], core.safety(kGripper).velocity_max / kRateHz + 1e-9)
      << "rate-limited like any joint";

  EXPECT_NEAR(settle(1.0), closed, 1e-6);
  EXPECT_NEAR(settle(0.5), closed / 2, 1e-6);
  EXPECT_NEAR(settle(0.0), 0.0, 1e-6);
  EXPECT_NEAR(settle(5.0), closed, 1e-6) << "position is clamped to [0, 1]";
  EXPECT_NEAR(settle(-1.0), 0.0, 1e-6);
}

TEST_F(ArmFixture, GripperHoldsWhereItIsUnlessThePoseIncludesIt) {
  std::map<int, double> fb = feedbackForCommandFrame(0.0);
  fb[core.motorId(kGripper)] =
      core.joint(kGripper).direction * (30.0 - core.joint(kGripper).zero_offset);
  ASSERT_TRUE(core.seedPrevTargetsFromFeedback(fb).out_of_range.empty());

  for (int tick = 0; tick < 200; ++tick) {
    core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop); // include_gripper false
  }
  EXPECT_DOUBLE_EQ(core.prevTargets()[kGripper], 30.0) << "not opened: that would drop the object";

  auto nan_pose = poseWithGripper(std::numeric_limits<double>::quiet_NaN());
  for (int tick = 0; tick < 200; ++tick) {
    core.armPoseToMotorCmds(nan_pose, kPositionLoop);
  }
  EXPECT_DOUBLE_EQ(core.prevTargets()[kGripper], 30.0);
}

TEST_F(ArmFixture, ClosingOnAnObjectDoesNotFaultTheArm) {
  seedAtCommandZero();
  const JointConfig& g = core.joint(kGripper);
  const double squeeze = *core.safety(kGripper).mit_squeeze_err;
  const int id = core.motorId(kGripper);
  // Fingers stopped by an object at the open end, told to close all the way.
  const double stalled_motor_deg = g.direction * (0.0 - g.zero_offset);
  for (int tick = 0; tick < 2000; ++tick) {
    core.recordFeedback(id, stalled_motor_deg, tick * 0.02);
    core.armPoseToMotorCmds(poseWithGripper(1.0), kPositionLoop);
  }
  EXPECT_NEAR(core.prevTargets()[kGripper], squeeze, 1e-9)
      << "the target leads the fingers by mit_squeeze_err, not the whole travel";

  auto fb = healthyMitFeedback();
  fb[id].position_deg = stalled_motor_deg;
  fb[id].torque_nm = JointCommandCore::quantiseKp(core.safety(kGripper).mit_kp) * squeeze * kDeg;
  EXPECT_FALSE(core.checkMitFaults(fb).has_value()) << *core.checkMitFaults(fb);

  // Opening is not held back by the limit: the target heads straight for open.
  core.armPoseToMotorCmds(poseWithGripper(0.0), kPositionLoop);
  EXPECT_LT(core.prevTargets()[kGripper], squeeze);
}

TEST_F(ArmFixture, GripperClosingFreelyIsNotSlowedByTheSqueezeLimit) {
  seedAtCommandZero();
  const JointConfig& g = core.joint(kGripper);
  const int id = core.motorId(kGripper);
  // Fingers follow the target exactly: the limit never bites, so it reaches closed.
  for (int tick = 0; tick < 2000; ++tick) {
    core.recordFeedback(id, g.direction * (core.prevTargets()[kGripper] - g.zero_offset),
                        tick * 0.02);
    core.armPoseToMotorCmds(poseWithGripper(1.0), kPositionLoop);
  }
  EXPECT_NEAR(core.prevTargets()[kGripper], g.upper_limit, 1e-6);
}

TEST_F(ArmFixture, GripperSqueezeLimitNeverCommandsPastOpen) {
  seedAtCommandZero();
  const JointConfig& g = core.joint(kGripper);
  const double squeeze = *core.safety(kGripper).mit_squeeze_err;
  // Fingers pushed far past open (by hand): the target stays at the open end, not beyond it.
  const double past_open = g.lower_limit - 3 * squeeze;
  core.recordFeedback(core.motorId(kGripper), g.direction * (past_open - g.zero_offset), 0.0);
  for (int tick = 0; tick < 200; ++tick) {
    core.armPoseToMotorCmds(poseWithGripper(1.0), kPositionLoop);
  }
  EXPECT_NEAR(core.prevTargets()[kGripper], g.lower_limit, 1e-9);
}

TEST_F(ArmFixture, UnsafeGripperConfigIsRefused) {
  auto expectRefused = [&](const YAML::Node& cfg, const std::string& needle) {
    EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz)) << needle;
    EXPECT_NE(core.lastError().find(needle), std::string::npos) << core.lastError();
  };
  auto shipped = [&]() { return YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"]; };

  YAML::Node cfg = shipped();
  cfg["left"]["gripper"]["open_close"].remove("control_type"); // inherits POSITION_LOOP
  expectRefused(cfg, "MIT");

  cfg = shipped();
  cfg["left"]["gripper"]["open_close"].remove("mit_squeeze_err");
  expectRefused(cfg, "mit_squeeze_err");

  cfg = shipped();
  cfg["left"]["gripper"]["open_close"]["mit_squeeze_err"] =
      cfg["left"]["gripper"]["open_close"]["mit_max_track_err"].as<double>();
  expectRefused(cfg, "mit_squeeze_err");

  cfg = shipped();
  cfg["left"]["gripper"]["open_close"]["gravity_ff_scale"] = 0.5;
  cfg["left"]["gripper"]["open_close"]["gravity_ff_max_torque"] = 0.01;
  expectRefused(cfg, "gravity model");

  cfg = shipped();
  cfg["left"]["gripper"]["open_close"]["mit_peak_torque"] = 0.5;
  cfg["left"]["gripper"]["open_close"]["mit_max_temperature"] = 60.0;
  expectRefused(cfg, "squeeze limit");

  // Calibrated with closing negative: upper_limit is the open end.
  YAML::Node mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  mapping["left"]["gripper"]["open_close"]["lower_limit"] = -100.0;
  mapping["left"]["gripper"]["open_close"]["upper_limit"] = 0.0;
  ASSERT_TRUE(core.loadFromYaml(mapping, "left"));
  expectRefused(shipped(), "closing is positive");

  mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  mapping["left"].remove("gripper");
  ASSERT_TRUE(core.loadFromYaml(mapping, "left"));
  expectRefused(shipped(), "arm_calibration");
}

TEST_F(ArmFixture, WithoutAGripperBlockTheArmIsItsSevenJoints) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  cfg["left"].remove("gripper");
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  EXPECT_FALSE(core.hasGripper());
  EXPECT_EQ(core.jointCount(), kArmJoints);
  seedAtCommandZero();
  const auto cmds = core.armPoseToMotorCmds(poseWithGripper(1.0), kPositionLoop);
  EXPECT_EQ(cmds.size(), kArmJoints);
  for (const auto& cmd : cmds) {
    EXPECT_NE(cmd.motor_id, 22) << "an unconfigured gripper is never commanded";
  }
}

// ---------------------------------------------------------------------------
// active: which actuators a run uses (arm_actuators.yaml, per joint)
// ---------------------------------------------------------------------------

namespace {

// The shipped config with only `names` active.
YAML::Node configWithOnlyActive(const std::vector<std::string>& names) {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  for (auto group : cfg["left"]) {
    for (auto joint : group.second) {
      const std::string name = group.first.as<std::string>() + "." + joint.first.as<std::string>();
      joint.second["active"] = std::find(names.begin(), names.end(), name) != names.end();
    }
  }
  return cfg;
}

} // namespace

TEST_F(ArmFixture, AnInactiveJointIsNeverCommandedEnteredOrWatched) {
  constexpr size_t kElbowPitch = 3;
  const int elbow = core.motorId(kElbowPitch);
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithOnlyActive({"elbow.pitch"}), kRateHz))
      << core.lastError();
  seedAtCommandZero();

  const auto cmds = core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  ASSERT_EQ(cmds.size(), 1u);
  EXPECT_EQ(cmds[0].motor_id, elbow);
  for (const auto& batch :
       {core.mitModeCommands(common_msgs::msg::MotorCmd::MIT_ENTER), core.mitSafeCommands()}) {
    ASSERT_EQ(batch.size(), 1u);
    EXPECT_EQ(batch[0].motor_id, elbow);
  }
  EXPECT_EQ(core.mitMotorIds(), std::vector<int>{elbow});

  // Only the active joint reports: the silent inactive ones are not a fault.
  std::map<int, MotorFeedbackSample> fb;
  fb[elbow] = healthyMitFeedback().at(elbow);
  EXPECT_FALSE(core.checkMitFaults(fb).has_value()) << *core.checkMitFaults(fb);
}

TEST_F(ArmFixture, AnArmWithNoActiveJointLoadsButIsNotDriven) {
  // The node skips such an arm, and refuses to start only when no arm has an active joint.
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithOnlyActive({}), kRateHz)) << core.lastError();
  EXPECT_FALSE(core.anyActive());
  EXPECT_TRUE(core.mitMotorIds().empty());
  EXPECT_TRUE(core.mitModeCommands(common_msgs::msg::MotorCmd::MIT_ENTER).empty());
  EXPECT_TRUE(core.mitSafeCommands().empty());
}

TEST_F(ArmFixture, MotorIdsMustBeUniqueAcrossArms) {
  YAML::Node mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  mapping["right"] = YAML::Clone(mapping["left"]);
  const YAML::Node safety = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  JointCommandCore right;
  ASSERT_TRUE(right.loadFromYaml(mapping, "right"));
  ASSERT_TRUE(right.loadSafetyFromYaml(safety, kRateHz)) << right.lastError();

  // The right arm on the left's ids: feedback from one arm would seed and watch the other.
  const auto clash = findDuplicateMotorIds({&core, &right});
  ASSERT_TRUE(clash.has_value());
  EXPECT_NE(clash->find("left shoulder.pitch and right shoulder.pitch"), std::string::npos)
      << *clash;

  // Its own ids: no clash.
  for (auto group : mapping["right"]) {
    for (auto joint : group.second) {
      joint.second["can_id"] = joint.second["can_id"].as<int>() + 16;
    }
  }
  ASSERT_TRUE(right.loadFromYaml(mapping, "right"));
  ASSERT_TRUE(right.loadSafetyFromYaml(safety, kRateHz)) << right.lastError();
  EXPECT_FALSE(findDuplicateMotorIds({&core, &right}).has_value())
      << *findDuplicateMotorIds({&core, &right});

  // Within one arm too.
  mapping["right"]["elbow"]["yaw"]["can_id"] = mapping["right"]["elbow"]["pitch"]["can_id"];
  ASSERT_TRUE(right.loadFromYaml(mapping, "right"));
  ASSERT_TRUE(right.loadSafetyFromYaml(safety, kRateHz)) << right.lastError();
  EXPECT_TRUE(findDuplicateMotorIds({&right}).has_value());
}

TEST_F(ArmFixture, InactiveArmJointIsUnknownToTheGravityModel) {
  const int pitch_id = core.motorId(kShoulderPitch);
  auto settledTorque = [&]() {
    std::map<int, double> fb = feedbackForCommandFrame(0.0);
    fb[pitch_id] =
        core.joint(kShoulderPitch).direction * (20.0 - core.joint(kShoulderPitch).zero_offset);
    core.seedPrevTargetsFromFeedback(fb);
    double t = 0.0;
    for (int tick = 0; tick < 60; ++tick) {
      for (const auto& cmd : core.armPoseToMotorCmds(makePose(20, 0, 0, 0, 0, 0), kPositionLoop)) {
        if (cmd.motor_id == pitch_id) {
          t = cmd.torque;
        }
      }
    }
    return t;
  };

  YAML::Node cfg = configWithShoulderPitchFf();
  cfg["left"]["elbow"]["pitch"]["active"] = false;
  cfg["left"]["elbow"]["pitch"].remove("gravity_assume_deg");
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  EXPECT_FLOAT_EQ(settledTorque(), 0.0f) << "inactive, no assumption: its angle is unknown";

  cfg["left"]["elbow"]["pitch"]["gravity_assume_deg"] = 0.0;
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  EXPECT_NEAR(settledTorque(), core.joint(kShoulderPitch).direction * 3.699, 0.01)
      << "with an assumed angle the feed-forward still runs";
}

// ---------------------------------------------------------------------------
// Peak torque and temperature
// ---------------------------------------------------------------------------

// shoulder.pitch (AK10-9) may go above its rated 18 N.m, up to 30 N.m, while below 60 C.
YAML::Node configWithShoulderPitchPeak() {
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  YAML::Node j = cfg["left"]["shoulder"]["pitch"];
  j["mit_kp"] = 60.0; // pinned: 60.06 (quantised) x 10 deg = 10.5 N.m, under rated
  j["mit_max_track_err"] = 10.0;
  j["mit_max_torque"] = 18.0;
  j["mit_peak_torque"] = 30.0;
  j["mit_max_temperature"] = 60.0;
  return cfg;
}

TEST_F(ArmFixture, AboveRatedTorqueIsAllowedOnlyWhileTheMotorIsCool) {
  ASSERT_TRUE(core.loadSafetyFromYaml(configWithShoulderPitchPeak(), kRateHz)) << core.lastError();
  seedAtCommandZero();
  core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  const int id = static_cast<int>(core.motorId(kShoulderPitch));
  const auto healthy = healthyMitFeedback();

  auto withShoulder = [&](double torque, double temperature) {
    auto fb = healthy;
    fb[id].torque_nm = torque;
    fb[id].temperature_c = temperature;
    return fb;
  };
  auto expectFault = [&](double torque, double temperature, const std::string& needle) {
    const auto fault = core.checkMitFaults(withShoulder(torque, temperature));
    ASSERT_TRUE(fault.has_value()) << torque << " N.m at " << temperature << " C";
    EXPECT_NE(fault->find("shoulder.pitch"), std::string::npos) << *fault;
    EXPECT_NE(fault->find(needle), std::string::npos) << *fault;
  };

  // Above rated, below peak, cool: allowed, either sign.
  EXPECT_FALSE(core.checkMitFaults(withShoulder(25.0, 40.0)).has_value())
      << *core.checkMitFaults(withShoulder(25.0, 40.0));
  EXPECT_FALSE(core.checkMitFaults(withShoulder(-25.0, 40.0)).has_value())
      << *core.checkMitFaults(withShoulder(-25.0, 40.0));

  expectFault(25.0, 60.0, "mit_max_temperature");   // hot
  expectFault(1.0, 60.0, "mit_max_temperature");    // hot at a light load
  expectFault(-31.0, 40.0, "mit_peak_torque");      // over the peak while cool
  expectFault(25.0, 0.0, "no temperature reading"); // no reading: the rated cap applies
}

TEST_F(ArmFixture, WithoutAPeakRatedTorqueStaysTheHardCap) {
  // A temperature limit alone adds the temperature fault but keeps the rated cap.
  YAML::Node cfg = configWithShoulderPitchPeak();
  cfg["left"]["shoulder"]["pitch"].remove("mit_peak_torque");
  ASSERT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();
  seedAtCommandZero();
  core.armPoseToMotorCmds(uniformPose(0.0), kPositionLoop);
  const int id = static_cast<int>(core.motorId(kShoulderPitch));

  auto fb = healthyMitFeedback();
  fb[id].torque_nm = 19.0;
  fb[id].temperature_c = 40.0;
  auto fault = core.checkMitFaults(fb);
  ASSERT_TRUE(fault.has_value());
  EXPECT_NE(fault->find("exceeds mit_max_torque"), std::string::npos) << *fault;

  fb[id].torque_nm = 1.0;
  fb[id].temperature_c = 60.0;
  fault = core.checkMitFaults(fb);
  ASSERT_TRUE(fault.has_value());
  EXPECT_NE(fault->find("mit_max_temperature"), std::string::npos) << *fault;
}

TEST_F(ArmFixture, UnsafePeakTorqueOrTemperatureConfigIsRefused) {
  auto expectRefused = [&](const YAML::Node& cfg, const std::string& needle) {
    EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz)) << needle;
    EXPECT_NE(core.lastError().find(needle), std::string::npos) << core.lastError();
  };

  YAML::Node cfg = configWithShoulderPitchPeak();
  cfg["left"]["shoulder"]["pitch"]["mit_peak_torque"] = 10.0; // below rated 18
  expectRefused(cfg, "must be >= mit_max_torque");

  cfg = configWithShoulderPitchPeak();
  cfg["left"]["shoulder"]["pitch"].remove("mit_max_temperature");
  cfg["global"].remove("mit_max_temperature"); // or the joint inherits the global one
  expectRefused(cfg, "needs mit_max_temperature");

  cfg = configWithShoulderPitchPeak();
  cfg["left"]["shoulder"]["pitch"]["mit_max_temperature"] = 200.0; // beyond int8
  expectRefused(cfg, "(0, 127]");
}

TEST_F(ArmFixture, StartupRuleChecksAgainstThePeakWhenOneIsSet) {
  // 20.02 N.m/rad (quantised) x 40 deg + 7 N.m = 20.98 N.m: over rated 18, under peak 30.
  YAML::Node cfg = configWithShoulderPitchPeak();
  YAML::Node j = cfg["left"]["shoulder"]["pitch"];
  j["mit_kp"] = 20.0;
  j["mit_max_track_err"] = 40.0;
  j["gravity_ff_scale"] = 1.0;
  j["gravity_ff_max_torque"] = 7.0;
  EXPECT_TRUE(core.loadSafetyFromYaml(cfg, kRateHz)) << core.lastError();

  j["mit_peak_torque"] = 20.0;
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("exceeds mit_peak_torque"), std::string::npos)
      << core.lastError();

  j.remove("mit_peak_torque");
  EXPECT_FALSE(core.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(core.lastError().find("exceeds mit_max_torque"), std::string::npos) << core.lastError();
}

namespace {
class LegConfig : public ::testing::Test {
protected:
  void SetUp() override {
    mapping = YAML::LoadFile(configPath("leg_calibration.yaml"));
    safety = YAML::LoadFile(configPath("leg_actuators.yaml"))["safety"];
    for (const auto& group : mapping["left"]) {
      for (const auto& joint : group.second) {
        auto node = joint.second;
        node["direction"] = -1;
        node["zero_offset"] = 5.0;
      }
    }
    // The URDF knee range, independent of whatever calibration the repo holds.
    mapping["left"]["knee"]["pitch"]["lower_limit"] = -140.0;
    mapping["left"]["knee"]["pitch"]["upper_limit"] = 0.0;
    // The URDF knee range, independent of whatever calibration the repo holds.
    mapping["left"]["knee"]["pitch"]["lower_limit"] = -140.0;
    mapping["left"]["knee"]["pitch"]["upper_limit"] = 0.0;
    for (const auto& group : safety["left"]) {
      for (const auto& joint : group.second) {
        auto node = joint.second;
        node["active"] = true;
        node["mit_kp"] = 1.0;
        node["mit_kd"] = 0.1;
      }
    }
    ASSERT_TRUE(core.loadFromYaml(mapping, "left", true));
    ASSERT_TRUE(core.loadSafetyFromYaml(safety, kRateHz)) << core.lastError();
  }
  YAML::Node mapping, safety;
  JointCommandCore core;
};

common_msgs::msg::LegPose legPose(double angle) {
  common_msgs::msg::LegPose pose;
  pose.hip.position = {angle, angle, angle};
  pose.knee.position = {angle};
  pose.ankle.position = {angle, angle};
  return pose;
}
} // namespace

TEST_F(LegConfig, LoadsLegOrderAndProducesCalibratedMitCommands) {
  const std::vector<std::string> names = {"hip.pitch",  "hip.roll",    "hip.yaw",
                                          "knee.pitch", "ankle.pitch", "ankle.roll"};
  EXPECT_FALSE(core.hasGripper());
  EXPECT_FALSE(core.hasGravityModel());
  const auto cmds = core.legPoseToMotorCmds(legPose(10.0), kMit);
  ASSERT_EQ(cmds.size(), 6u);
  for (size_t i = 0; i < cmds.size(); ++i) {
    EXPECT_EQ(core.jointName(i), names[i]);
    const auto dot = names[i].find('.');
    EXPECT_EQ(
        cmds[i].motor_id,
        mapping["left"][names[i].substr(0, dot)][names[i].substr(dot + 1)]["can_id"].as<int>());
    EXPECT_EQ(cmds[i].control_type, kMit);
    // Knee cannot move above zero; other joints are limited to 0.6 deg per tick.
    const double target = i == 3 ? 0.0 : 0.6;
    EXPECT_NEAR(core.prevTargets()[i], target, 1e-9);
    EXPECT_NEAR(cmds[i].position, (5.0 - target) * M_PI / 180.0, 1e-6);
    EXPECT_FLOAT_EQ(cmds[i].kp, 1.0f);
    EXPECT_FLOAT_EQ(cmds[i].kd, 0.1f);
    EXPECT_FLOAT_EQ(cmds[i].torque, 0.0f);
  }
}

TEST_F(LegConfig, SmoothingAndLimitsMatchArmProcessing) {
  auto arm_mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  YAML::Node arm_safety = YAML::Clone(safety);
  arm_safety.remove("left");
  const std::vector<std::pair<std::string, std::string>> arms = {
      {"shoulder", "pitch"}, {"shoulder", "roll"}, {"shoulder", "yaw"},
      {"elbow", "pitch"},    {"elbow", "yaw"},     {"wrist", "pitch"}};
  // The arm has a 7th joint (wrist.yaw, last); the comparison is over the six the leg also has.
  const std::vector<std::pair<std::string, std::string>> legs = {
      {"hip", "pitch"},  {"hip", "roll"},    {"hip", "yaw"},
      {"knee", "pitch"}, {"ankle", "pitch"}, {"ankle", "roll"}};
  for (size_t i = 0; i < arms.size(); ++i) {
    arm_mapping["left"][arms[i].first][arms[i].second] =
        YAML::Clone(mapping["left"][legs[i].first][legs[i].second]);
    arm_safety["left"][arms[i].first][arms[i].second] =
        YAML::Clone(safety["left"][legs[i].first][legs[i].second]);
  }
  JointCommandCore arm;
  ASSERT_TRUE(arm.loadFromYaml(arm_mapping, "left"));
  ASSERT_TRUE(arm.loadSafetyFromYaml(arm_safety, kRateHz)) << arm.lastError();
  for (const double angle : {0.1, 1000.0, -1000.0, 2.0, 0.0}) {
    for (int tick = 0; tick < 200; ++tick) {
      const auto arm_cmds = arm.armPoseToMotorCmds(uniformPose(angle), kMit);
      const auto leg_cmds = core.legPoseToMotorCmds(legPose(angle), kMit);
      ASSERT_EQ(arm_cmds.size(), leg_cmds.size() + 1);
      for (size_t i = 0; i < leg_cmds.size(); ++i) {
        EXPECT_FLOAT_EQ(arm_cmds[i].position, leg_cmds[i].position);
      }
    }
  }
}

TEST_F(LegConfig, ArmFixtureLoadsAndGravityIsRejected) {
  // Inactive joints may be uncalibrated (null) and have zero MIT gains.
  JointCommandCore shipped;
  ASSERT_TRUE(
      shipped.loadFromYaml(YAML::LoadFile(configPath("leg_calibration.yaml")), "left", true));
  EXPECT_TRUE(shipped.loadSafetyFromYaml(YAML::LoadFile(configPath("leg_actuators.yaml"))["safety"],
                                         kRateHz))
      << shipped.lastError();
  safety["global"]["gravity_ff_scale"] = 1.0;
  safety["global"]["gravity_ff_max_torque"] = 0.1;
  EXPECT_FALSE(core.loadSafetyFromYaml(safety, kRateHz));
}

TEST_F(LegConfig, UncalibratedJointOnlyAllowedInactive) {
  mapping["left"]["hip"]["pitch"]["zero_offset"] = YAML::Node(YAML::NodeType::Null);
  mapping["left"]["ankle"]["roll"]["direction"] = YAML::Node(YAML::NodeType::Null);
  JointCommandCore leg;
  ASSERT_TRUE(leg.loadFromYaml(mapping, "left", true));
  EXPECT_FALSE(leg.loadSafetyFromYaml(safety, kRateHz));
  EXPECT_NE(leg.lastError().find("hip.pitch"), std::string::npos) << leg.lastError();
  EXPECT_NE(leg.lastError().find("ankle.roll"), std::string::npos) << leg.lastError();

  safety["left"]["hip"]["pitch"]["active"] = false;
  safety["left"]["ankle"]["roll"]["active"] = false;
  // Zero gains are fine on an inactive joint: it is never entered or commanded.
  safety["left"]["hip"]["pitch"]["mit_kp"] = 0.0;
  safety["left"]["hip"]["pitch"]["mit_kd"] = 0.0;
  ASSERT_TRUE(leg.loadSafetyFromYaml(safety, kRateHz)) << leg.lastError();
  const std::vector<int> mit = leg.mitMotorIds();
  EXPECT_EQ(mit.size(), 4u);
  const auto cmds = leg.legPoseToMotorCmds(legPose(10.0), kMit);
  ASSERT_EQ(cmds.size(), 4u);
  for (const auto& cmd : cmds) {
    EXPECT_NE(cmd.motor_id, leg.motorId(0));
    EXPECT_NE(cmd.motor_id, leg.motorId(5));
  }
  for (const auto& cmd : leg.mitModeCommands(common_msgs::msg::MotorCmd::MIT_ENTER)) {
    EXPECT_NE(cmd.motor_id, leg.motorId(0));
    EXPECT_NE(cmd.motor_id, leg.motorId(5));
  }

  // An active MIT joint with zero gains is still refused.
  safety["left"]["knee"]["pitch"]["mit_kp"] = 0.0;
  EXPECT_FALSE(leg.loadSafetyFromYaml(safety, kRateHz));
  EXPECT_NE(leg.lastError().find("mit_kp"), std::string::npos) << leg.lastError();

  // A missing key is not "uncalibrated": it still throws.
  mapping["left"]["hip"]["yaw"].remove("zero_offset");
  JointCommandCore missing;
  EXPECT_THROW(missing.loadFromYaml(mapping, "left", true), YAML::Exception);
}

TEST_F(ArmFixture, UncalibratedArmJointOnlyAllowedInactive) {
  auto arm_mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  arm_mapping["left"]["shoulder"]["pitch"]["zero_offset"] = YAML::Node(YAML::NodeType::Null);
  arm_mapping["left"]["wrist"]["yaw"]["direction"] = YAML::Node(YAML::NodeType::Null);
  YAML::Node cfg = YAML::LoadFile(fixturePath("arm_actuators.yaml"))["safety"];
  JointCommandCore arm;
  ASSERT_TRUE(arm.loadFromYaml(arm_mapping, "left"));
  EXPECT_FALSE(arm.loadSafetyFromYaml(cfg, kRateHz));
  EXPECT_NE(arm.lastError().find("shoulder.pitch"), std::string::npos) << arm.lastError();
  EXPECT_NE(arm.lastError().find("wrist.yaw"), std::string::npos) << arm.lastError();

  cfg["left"]["shoulder"]["pitch"]["active"] = false;
  cfg["left"]["wrist"]["yaw"]["active"] = false;
  ASSERT_TRUE(arm.loadSafetyFromYaml(cfg, kRateHz)) << arm.lastError();
  std::map<int, double> fb;
  for (size_t i = 0; i < arm.jointCount(); ++i) {
    const double dir = arm.joint(i).direction == 0 ? 1.0 : arm.joint(i).direction;
    fb[static_cast<int>(arm.motorId(i))] = dir * (0.0 - arm.joint(i).zero_offset);
  }
  arm.seedPrevTargetsFromFeedback(fb);
  for (const auto& cmd : arm.armPoseToMotorCmds(uniformPose(10.0), kMit)) {
    EXPECT_NE(cmd.motor_id, arm.motorId(0)) << "an uncalibrated joint is never commanded";
    EXPECT_NE(cmd.motor_id, arm.motorId(kWristYaw));
  }
  for (const auto& cmd : arm.mitModeCommands(common_msgs::msg::MotorCmd::MIT_ENTER)) {
    EXPECT_NE(cmd.motor_id, arm.motorId(0));
    EXPECT_NE(cmd.motor_id, arm.motorId(kWristYaw));
  }

  // A missing key is not "uncalibrated": it still throws.
  arm_mapping["left"]["elbow"]["pitch"].remove("zero_offset");
  JointCommandCore missing;
  EXPECT_THROW(missing.loadFromYaml(arm_mapping, "left"), YAML::Exception);
}

TEST_F(LegConfig, ExcludesUnpoweredJointsAndRejectsMalformedPoses) {
  const auto report = core.seedPrevTargetsFromFeedback({{40, 5.0}});
  EXPECT_EQ(report.unmatched.size(), 5u);
  const auto cmds = core.legPoseToMotorCmds(legPose(10.0), kMit);
  ASSERT_EQ(cmds.size(), 6u);
  EXPECT_GT(cmds[0].kp, 0.0f);
  for (size_t i = 1; i < cmds.size(); ++i) {
    EXPECT_FLOAT_EQ(cmds[i].kp, 0.0f);
  }
  auto pose = legPose(0.0);
  pose.ankle.position.clear();
  EXPECT_THROW(core.legPoseToMotorCmds(pose, kMit), std::runtime_error);
  pose = legPose(std::numeric_limits<double>::quiet_NaN());
  EXPECT_THROW(core.legPoseToMotorCmds(pose, kMit), std::runtime_error);
}

TEST_F(LegConfig, InactiveLegProducesNoCommands) {
  for (const auto& group : safety["left"]) {
    for (const auto& joint : group.second) {
      auto node = joint.second;
      node["active"] = false;
    }
  }
  ASSERT_TRUE(core.loadSafetyFromYaml(safety, kRateHz));
  EXPECT_FALSE(core.anyActive());
  EXPECT_TRUE(core.legPoseToMotorCmds(legPose(10.0), kMit).empty());
  EXPECT_TRUE(core.mitMotorIds().empty());
}

TEST_F(LegConfig, DetectsMotorIdsSharedWithAnArm) {
  auto arm_mapping = YAML::LoadFile(fixturePath("arm_calibration.yaml"));
  arm_mapping["left"]["shoulder"]["pitch"]["can_id"] = 40;
  JointCommandCore arm;
  ASSERT_TRUE(arm.loadFromYaml(arm_mapping, "left"));
  const auto clash = findDuplicateMotorIds({&arm, &core});
  ASSERT_TRUE(clash.has_value());
  EXPECT_NE(clash->find("hip.pitch"), std::string::npos);
  EXPECT_NE(clash->find("shoulder.pitch"), std::string::npos);
}

// ---------------------------------------------------------------------------
// Runaway watch: a drive with a bad encoder calibration pushes its joint AWAY from the target,
// faster and faster. Positions are motor-frame degrees; the
// numbers replay runaway #2 (2026-11-18), shifted into this fixture's calibrated range.
// ---------------------------------------------------------------------------

namespace {
constexpr size_t kKnee = 3;
constexpr double kKneeTarget = 30.0; // motor deg; runaway #2's target was -3.3, the knee at -5.1

// Seed every leg joint (motor 0, the knee at kKneeTarget) so the knee's target is kKneeTarget.
void seedLeg(JointCommandCore& core) {
  std::map<int, double> positions;
  for (size_t i = 0; i < core.jointCount(); ++i) {
    positions[core.motorId(i)] = i == kKnee ? kKneeTarget : 0.0;
  }
  const SeedReport report = core.seedPrevTargetsFromFeedback(positions);
  ASSERT_EQ(report.matched, core.jointCount());
}

// Feed knee samples 20 ms apart, as the drive's 50 Hz status frames arrive.
void feedKnee(JointCommandCore& core, const std::vector<double>& positions, double t0 = 0.0) {
  for (size_t k = 0; k < positions.size(); ++k) {
    core.recordFeedback(core.motorId(kKnee), positions[k], t0 + 0.02 * k);
  }
}
} // namespace

TEST_F(LegConfig, RunawayAwayFromTheTargetIsCaughtAndHeldLimp) {
  seedLeg(core);
  // Away from the target at 5, 25, 100 deg/s: counts at 25 and 100.
  feedKnee(core, {28.2, 28.1, 27.6});
  EXPECT_FALSE(core.checkMitRunaway().has_value()) << "one sample is not enough";
  core.recordFeedback(core.motorId(kKnee), 25.6, 0.06);
  const auto runaway = core.checkMitRunaway();
  ASSERT_TRUE(runaway.has_value());
  EXPECT_NE(runaway->find("knee.pitch"), std::string::npos) << *runaway;
  EXPECT_NE(runaway->find("RUNAWAY"), std::string::npos) << *runaway;
  EXPECT_NE(runaway->find("upper computer"), std::string::npos) << *runaway;
  EXPECT_TRUE(core.isRunaway(kKnee));
  EXPECT_FALSE(core.checkMitRunaway().has_value()) << "each joint is reported once";

  // The knee is held limp; every other joint keeps its own fault action (damped, for AK).
  bool saw_knee = false;
  for (const auto& cmd : core.mitSafeCommands(/*damped_only=*/true)) {
    EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
    if (cmd.motor_id == core.motorId(kKnee)) {
      saw_knee = true;
      EXPECT_FLOAT_EQ(cmd.kd, 0.0f);
    } else {
      size_t j = 0;
      while (core.motorId(j) != cmd.motor_id) {
        ++j;
      }
      EXPECT_FLOAT_EQ(cmd.kd, static_cast<float>(core.safety(j).mit_fault_kd));
    }
  }
  EXPECT_TRUE(saw_knee);
}

TEST_F(LegConfig, OvershootThatSlowsDownIsNotARunaway) {
  seedLeg(core);
  // Past the target, moving away at 40, 30, 20, 10 deg/s: the restoring push is winning.
  feedKnee(core, {31.0, 31.8, 32.4, 32.8, 33.0});
  EXPECT_FALSE(core.checkMitRunaway().has_value());
}

TEST_F(LegConfig, MovingFastTowardTheTargetIsNotARunaway) {
  seedLeg(core);
  feedKnee(core, {20.0, 22.0, 25.0, 29.0});
  EXPECT_FALSE(core.checkMitRunaway().has_value());
}

TEST_F(LegConfig, DriftingAwayBelowTheSpeedThresholdIsNotARunaway) {
  seedLeg(core);
  // 10, 12, 14, 16, 18 deg/s away: speeding up, but slower than a runaway.
  feedKnee(core, {28.0, 27.8, 27.56, 27.28, 26.96, 26.6});
  EXPECT_FALSE(core.checkMitRunaway().has_value());
}

TEST_F(LegConfig, RunawaySamplesNeedTheirTimeToAdvance) {
  seedLeg(core);
  feedKnee(core, {28.2, 28.1, 27.6});
  // Same timestamp as the last sample: not a new reading, so no velocity from it.
  core.recordFeedback(core.motorId(kKnee), 25.6, 0.04);
  EXPECT_FALSE(core.checkMitRunaway().has_value());
  core.recordFeedback(core.motorId(kKnee), 25.6, 0.06);
  EXPECT_TRUE(core.checkMitRunaway().has_value());
}

TEST_F(LegConfig, RunawayWatchStartsOnlyAfterASeedAndRestartsOnReseed) {
  // Unseeded: no real target yet, so nothing counts.
  feedKnee(core, {28.2, 28.1, 27.6, 25.6});
  EXPECT_FALSE(core.checkMitRunaway().has_value());

  seedLeg(core);
  feedKnee(core, {28.2, 28.1, 27.6}); // one counting sample
  seedLeg(core);                      // new targets: history cleared
  core.recordFeedback(core.motorId(kKnee), 25.6, 0.06);
  EXPECT_FALSE(core.checkMitRunaway().has_value());
}

TEST_F(ArmFixture, RunawayLimpsALimpActionJointWithExplicitFrames) {
  // The GL40 wrist is a Limp joint: normally it gets no frames after a fault. A runaway one must,
  // because a drive keeps running its last frame.
  seedAtCommandZero();
  const int id = static_cast<int>(core.motorId(kWrist));
  ASSERT_EQ(core.safety(kWrist).mit_fault_action, MitFaultAction::Limp);
  const double target = core.lastMotorCmdDeg()[kWrist];
  for (const auto& cmd : core.mitSafeCommands(/*damped_only=*/true)) {
    EXPECT_NE(cmd.motor_id, id) << "a Limp joint gets no frames after an ordinary fault";
  }
  const std::vector<double> away = {-1.8, -1.9, -2.4, -4.4}; // 5, 25, 100 deg/s
  for (size_t k = 0; k < away.size(); ++k) {
    core.recordFeedback(id, target + away[k], 0.02 * k);
  }
  ASSERT_TRUE(core.checkMitRunaway().has_value());
  bool saw_wrist = false;
  for (const auto& cmd : core.mitSafeCommands(/*damped_only=*/true)) {
    if (cmd.motor_id == id) {
      saw_wrist = true;
      EXPECT_FLOAT_EQ(cmd.kp, 0.0f);
      EXPECT_FLOAT_EQ(cmd.kd, 0.0f);
    }
  }
  EXPECT_TRUE(saw_wrist);
}
