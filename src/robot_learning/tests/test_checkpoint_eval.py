import unittest

from humanoid_robot_learning.sim.checkpoint_eval import (
    parse_checkpoint_eval,
    prefer_checkpoint,
)


def report(*trials):
    return {
        "success_count": sum(trial[1] for trial in trials),
        "episodes": [{"seed": seed, "success": success, "wrist_travel_cm": wrist, "joint_travel_rad": joint}
                     for seed, success, wrist, joint in trials],
    }


class TestCheckpointSelection(unittest.TestCase):
    def test_a_shorter_failed_rollout_loses_to_success(self):
        succeeded = report((1, True, 50, 10), (2, False, 0, 0))
        gave_up = report((1, False, 0, 0), (2, False, 0, 0))
        self.assertTrue(prefer_checkpoint(succeeded, gave_up))
        self.assertFalse(prefer_checkpoint(gave_up, succeeded))
        self.assertFalse(prefer_checkpoint(report((1, False, 0, 0)), report((1, False, 3, 1))))

    def test_motion_compares_shared_successes(self):
        candidate = report((1, True, 20, 100), (2, False, 0, 0), (3, True, 200, 20))
        incumbent = report((1, True, 30, 2), (2, True, 1, 1), (3, False, 0, 0))
        self.assertTrue(prefer_checkpoint(candidate, incumbent))

    def test_joint_travel_breaks_a_wrist_tie(self):
        self.assertTrue(prefer_checkpoint(report((1, True, 20, 5)), report((1, True, 20, 6))))

    def test_disjoint_successes_keep_the_incumbent(self):
        self.assertFalse(prefer_checkpoint(report((1, True, 20, 5)), report((2, True, 30, 6))))

    def test_training_args_are_forwarded(self):
        suite, remaining = parse_checkpoint_eval(["--steps=200", "--sim_eval_scene=peg_insert", "--sim_eval_episodes", "10"])
        self.assertEqual(suite.scene, "peg_insert")
        self.assertEqual(suite.episodes, 10)
        self.assertEqual(remaining, ["--steps=200"])
