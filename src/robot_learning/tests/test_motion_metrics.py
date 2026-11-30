import unittest

import numpy as np
from humanoid_robot_learning.sim.motion_metrics import MotionMetrics


class TestMotionMetrics(unittest.TestCase):
    def test_motion_in_both_directions_counts_toward_travel(self):
        wrist = np.zeros(3)
        joints = np.zeros(2)
        motion = MotionMetrics(wrist, joints)

        # MuJoCo updates these buffers in place between frames.
        wrist[:] = (0.03, 0.04, 0)
        joints[:] = (0.2, -0.3)
        motion.sample(wrist, joints)
        wrist[:] = 0
        joints[:] = 0
        motion.sample(wrist, joints)

        result = motion.result(1.2, success=True)
        self.assertAlmostEqual(result["wrist_travel_cm"], 10.0)
        self.assertAlmostEqual(result["joint_travel_rad"], 1.0)
        self.assertEqual(result["time_to_success_s"], 1.2)

    def test_failed_episode_reports_travel_and_elapsed_time(self):
        motion = MotionMetrics(np.zeros(3), np.zeros(2))
        motion.sample(np.array([0.0, 0.0, 0.05]), np.array([0.25, 0.0]))

        result = motion.result(4.0, success=False)
        self.assertIsNone(result["time_to_success_s"])
        self.assertEqual(result["elapsed_s"], 4.0)
        self.assertAlmostEqual(result["wrist_travel_cm"], 5.0)
        self.assertAlmostEqual(result["joint_travel_rad"], 0.25)
