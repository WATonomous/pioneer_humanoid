import unittest

import numpy as np
from humanoid_mujoco_scenes import list_scenes, scene_success
from humanoid_robot_learning.sim.evaluate import ACTION_DIM, SceneEnv


class SceneArmLayoutTests(unittest.TestCase):
    def test_scored_scenes_initialize_progress_on_seeded_reset(self):
        for scene in list_scenes():
            if scene_success(scene) is None:
                continue
            with self.subTest(scene=scene):
                env = SceneEnv(scene, {})
                try:
                    env.reset(0)
                    env.instruction()
                    env.success(env.model, env.data)
                finally:
                    env.close()

    def test_two_arm_state_and_commands_follow_dataset_order(self):
        env = SceneEnv("bimanual_sorting", {}, arms="bimanual")
        self.addCleanup(env.close)
        env.reset(0)
        action = env.state()
        self.assertEqual(action.shape, (2 * ACTION_DIM,))

        action[0] = 0.2
        action[ACTION_DIM] = -0.2
        action[ACTION_DIM - 1] = 0.25
        action[-1] = 0.75
        env.step(action, control_steps=0)
        np.testing.assert_allclose(env.data.ctrl[env.arm_acts], np.r_[action[:7], action[8:15]])
        np.testing.assert_allclose(env.data.ctrl[env.grip_acts], env.grip_closed * [0.25, 0.75])

        env.data.qpos[env.arm_qpos] = env.data.ctrl[env.arm_acts]
        env.data.qpos[env.grip_qpos] = env.data.ctrl[env.grip_acts]
        np.testing.assert_allclose(env.state(), action)

    def test_right_only_leaves_left_actuators_at_home(self):
        env = SceneEnv("color_sort", {}, arms="right")
        self.addCleanup(env.close)
        env.reset(0)
        left_shoulder = env.model.actuator("left_shoulder_pitch").id
        right_shoulder = env.model.actuator("right_shoulder_pitch").id
        left_home = env.data.ctrl[left_shoulder]
        action = env.state()
        action[0] = 0.2
        env.step(action, control_steps=0)
        self.assertEqual(env.data.ctrl[left_shoulder], left_home)
        self.assertAlmostEqual(env.data.ctrl[right_shoulder], 0.2)
        with self.assertRaisesRegex(ValueError, "expected 8 action values"):
            env.step(np.zeros(7), control_steps=1)
