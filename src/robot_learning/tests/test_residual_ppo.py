import unittest

from humanoid_robot_learning.sim.residual_selection import (
    MAX_SUCCESS_MOTION_COST, benchmark_result, compare_trials, passes_gate, success_motion_cost,
)


def score(*trials):
    return {"trials": [
        {"seed": seed, "success": success, "wrist_travel_cm": wrist, "joint_travel_rad": joints}
        for seed, success, wrist, joints in trials
    ]}


class MotionGateTests(unittest.TestCase):
    def test_more_successes_do_not_offset_a_baseline_regression(self):
        baseline = score((10, True, 20, 2), (11, False, 100, 10), (12, False, 100, 10))
        candidate = score((10, False, 10, 1), (11, True, 10, 1), (12, True, 10, 1))
        comparison = compare_trials(baseline, candidate)
        self.assertEqual(comparison["gains"], [11, 12])
        self.assertEqual(comparison["regressions"], [10])
        self.assertFalse(passes_gate(comparison, select_for_motion=False))

    def test_motion_comparison_uses_paired_successes_and_both_measures(self):
        baseline = score((10, True, 20, 2), (11, False, 100, 10))
        candidate = score((10, True, 18, 2), (11, True, 30, 3))
        comparison = compare_trials(baseline, candidate)
        self.assertEqual(comparison["shared_successes"], 1)
        self.assertEqual(comparison["mean_travel"]["wrist_travel_cm"], {"reference": 20, "candidate": 18})
        self.assertTrue(passes_gate(comparison, select_for_motion=True))

        more_joint_travel = score((10, True, 18, 3), (11, True, 30, 3))
        comparison = compare_trials(baseline, more_joint_travel)
        self.assertTrue(passes_gate(comparison, select_for_motion=False))
        self.assertFalse(passes_gate(comparison, select_for_motion=True))
        self.assertFalse(passes_gate(compare_trials(baseline, baseline), select_for_motion=True))

    def test_first_success_has_no_travel_comparison(self):
        baseline = score((10, False, 100, 10))
        candidate = score((10, True, 20, 2))
        comparison = compare_trials(baseline, candidate)
        self.assertIsNone(comparison["mean_travel"])
        self.assertTrue(passes_gate(comparison, select_for_motion=True))
        self.assertFalse(passes_gate(compare_trials(baseline, baseline), select_for_motion=True))

    def test_unpaired_layouts_are_rejected(self):
        with self.assertRaises(ValueError):
            compare_trials(score((10, True, 20, 2)), score((11, True, 20, 2)))

    def test_benchmark_requires_both_policies_to_reach_the_floor(self):
        for trial_count, minimum in ((24, 3), (40, 4)):
            with self.subTest(trial_count=trial_count):
                below_floor = score(*[(seed, seed < minimum - 1, 30, 3) for seed in range(trial_count)])
                baseline = score(*[(seed, seed < minimum, 30, 3) for seed in range(trial_count)])
                candidate = score(*[(seed, seed < minimum, 20, 2) for seed in range(trial_count)])
                comparison = benchmark_result(below_floor, candidate)
                self.assertEqual(comparison["regressions"], [])
                self.assertFalse(comparison["passed"])

                comparison = benchmark_result(baseline, candidate)
                self.assertEqual(comparison["accuracy"], dict.fromkeys(("normal", "reduced"), minimum / trial_count))
                self.assertTrue(comparison["passed"])

    def test_benchmark_rejects_equal_travel_and_success_swaps_at_the_floor(self):
        failed = [(seed, False, 100, 10) for seed in range(2, 10)]
        baseline = score((0, True, 30, 3), (1, False, 100, 10), *failed)
        candidate = score((0, False, 100, 10), (1, True, 20, 2), *failed)
        self.assertFalse(benchmark_result(baseline, baseline)["passed"])
        self.assertFalse(benchmark_result(baseline, candidate)["passed"])

    def test_success_deduction_distinguishes_travel_above_old_cap(self):
        self.assertEqual(success_motion_cost(0), 0)
        self.assertEqual(success_motion_cost(0.18), 0.18)
        self.assertEqual(success_motion_cost(0.20), 0.20)
        self.assertLess(success_motion_cost(0.20), success_motion_cost(0.22))
        self.assertLess(success_motion_cost(0.8), success_motion_cost(0.9))
        self.assertLess(success_motion_cost(0.9), MAX_SUCCESS_MOTION_COST)


if __name__ == "__main__":
    unittest.main()
