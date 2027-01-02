"""make_model builds each scene into the robot's spec: no empty-prefix attach warning, and the spec's radians hold."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pioneer_humanoid")]

import mujoco  # noqa: E402
from humanoid_mujoco_scenes import list_scenes, make_model  # noqa: E402


class MakeModelTests(unittest.TestCase):
    def test_every_scene_builds_without_mujoco_warnings(self):
        seen = []
        mujoco.set_mju_user_warning(seen.append)
        self.addCleanup(mujoco.set_mju_user_warning, None)
        for name in list_scenes():
            for robot in ("v2", "8dof"):
                with self.subTest(scene=name, robot=robot), warnings.catch_warnings(record=True) as raised:
                    warnings.simplefilter("always")
                    make_model(name, robot=robot, visuals=False)
                    self.assertEqual([str(w.message) for w in raised], [])
        self.assertEqual(seen, [])

    def test_joint_limits_are_the_urdf_radians_in_every_scene(self):
        # Compiling the rig's spec in degrees (MuJoCo's default) would read these radians as degrees.
        from pioneer_humanoid.arm_8dof_params import urdf_limits
        limits = urdf_limits()
        for name in list_scenes():
            model = make_model(name, robot="8dof")
            for joint, (lo, hi) in limits.items():
                with self.subTest(scene=name, joint=joint):
                    np.testing.assert_allclose(model.joint(joint).range, (lo, hi), atol=1e-9)

    def test_the_default_robot_is_v2(self):
        model = make_model("bare", visuals=False)
        self.assertGreaterEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_gripper"), 0)
        self.assertEqual(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_link7"), -1)

    def test_v2_gripper_keeps_hold_of_a_peg(self):
        # Without the no-slip pass a peg turned about 1 deg a second in v2's jaws, which touch it with their edges.
        from pioneer_humanoid.mujoco_bimanual_arm_8dof import set_home
        model = make_model("peg_insert", visuals=False)
        data = mujoco.MjData(model)
        set_home(model, data)
        mujoco.mj_forward(model, data)
        peg, hand = model.body("peg").id, model.body("l_gripper").id
        start = model.jnt_qposadr[model.body_jntadr[peg]]
        # Square to the open jaws, its middle 4 cm up from their tips; hold it there until they have closed on it.
        rot = data.xmat[hand].reshape(3, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.flatten())
        data.qpos[start:start + 7] = [*(data.xpos[hand] + rot @ [0.0, 0.0, -0.194]), *quat]
        held = data.qpos[start:start + 7].copy()
        dof = model.body_dofadr[peg]
        data.ctrl[model.actuator("left_gripper").id] = model.joint("left_gripper").range[1]
        for _ in range(600):
            data.qpos[start:start + 7], data.qvel[dof:dof + 6] = held, 0
            mujoco.mj_step(model, data)

        def in_hand():
            r = data.xmat[hand].reshape(3, 3)
            return r.T @ data.xmat[peg].reshape(3, 3), r.T @ (data.xpos[peg] - data.xpos[hand])
        mujoco.mj_step(model, data, nstep=500)
        turn0, pos0 = in_hand()
        mujoco.mj_step(model, data, nstep=3000)
        turn1, pos1 = in_hand()
        angle = np.degrees(np.arccos(np.clip((np.trace(turn0.T @ turn1) - 1) / 2, -1, 1)))
        self.assertLess(angle, 0.5)
        self.assertLess(np.linalg.norm(pos1 - pos0), 0.0005)

    def test_zip_tie_strap_springs_rest_straight(self):
        # springref is given in radians: each bend spring relaxes at minus its threaded bend (a straight strap).
        from humanoid_mujoco_scenes.zip_tie.scene import _PATH, _wrap
        model = make_model("zip_tie", visuals=False)
        for i in range(1, len(_PATH)):
            joint = model.joint(f"strap{i}_bend")
            self.assertAlmostEqual(model.qpos_spring[joint.qposadr[0]], -_wrap(_PATH[i][2] - _PATH[i - 1][2]), places=9)


if __name__ == "__main__":
    unittest.main()
