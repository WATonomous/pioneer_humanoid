"""make_model builds each scene into the rig's spec: no empty-prefix attach warning, and the spec's radians hold."""
from pathlib import Path
import sys
import unittest
import warnings

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pioneer_humanoid")]

import mujoco  # noqa: E402
from humanoid_mujoco_scenes import list_scenes, make_model, scene_step, scene_success  # noqa: E402


class MakeModelTests(unittest.TestCase):
    def test_every_scene_builds_without_mujoco_warnings(self):
        seen = []
        mujoco.set_mju_user_warning(seen.append)
        self.addCleanup(mujoco.set_mju_user_warning, None)
        for name in list_scenes():
            with self.subTest(scene=name), warnings.catch_warnings(record=True) as raised:
                warnings.simplefilter("always")
                make_model(name)
                self.assertEqual([str(w.message) for w in raised], [])
        self.assertEqual(seen, [])

    def test_joint_limits_are_the_urdf_radians_in_every_scene(self):
        # Compiling the rig's spec in degrees (MuJoCo's default) would read these radians as degrees.
        from pioneer_humanoid.arm_8dof_params import urdf_limits
        limits = urdf_limits()
        for name in list_scenes():
            model = make_model(name)
            for joint, (lo, hi) in limits.items():
                with self.subTest(scene=name, joint=joint):
                    np.testing.assert_allclose(model.joint(joint).range, (lo, hi), atol=1e-9)

    def test_zip_tie_strap_springs_rest_straight(self):
        # springref is given in radians: each bend spring relaxes at minus its threaded bend (a straight strap).
        from humanoid_mujoco_scenes.zip_tie.scene import _PATH, _wrap
        model = make_model("zip_tie")
        for i in range(1, len(_PATH)):
            joint = model.joint(f"strap{i}_bend")
            self.assertAlmostEqual(model.qpos_spring[joint.qposadr[0]], -_wrap(_PATH[i][2] - _PATH[i - 1][2]), places=9)

    def test_bowling_caps_mark_the_scored_end_without_changing_contacts_or_mass(self):
        from humanoid_mujoco_scenes.bowling.scene import BOTTLE_HEIGHT, BOTTLE_MASS, BOTTLE_NAMES

        model = make_model("bowling")
        for name in BOTTLE_NAMES:
            with self.subTest(bottle=name):
                body, cap, shell = model.body(name), model.geom(f"{name}_cap"), model.geom(name)
                self.assertEqual(int(cap.bodyid[0]), body.id)
                self.assertGreater(cap.pos[2] + cap.size[2], BOTTLE_HEIGHT / 2)
                self.assertGreater(cap.pos[2] - cap.size[2], 0)
                self.assertFalse(np.allclose(cap.rgba, shell.rgba))
                self.assertEqual(int(cap.contype[0]), 0)
                self.assertEqual(int(cap.conaffinity[0]), 0)
                self.assertAlmostEqual(float(body.mass[0]), BOTTLE_MASS)

    def test_rubiks_pick_and_place_requires_lift_and_table_contact(self):
        from humanoid_mujoco_scenes.rubiks_markers.scene import LIFT_MIN
        from pioneer_humanoid.mujoco_bimanual_arm_8dof import set_home

        scene_name = "rubiks_markers"
        model = make_model(scene_name)
        data = mujoco.MjData(model)
        track_lift, success = scene_step(scene_name), scene_success(scene_name)
        set_home(model, data)
        mujoco.mj_step(model, data, nstep=100)
        self.assertFalse(success(model, data))

        cube_z = model.joint("rubiks_cube").qposadr[0] + 2
        resting_z = data.qpos[cube_z]
        data.qpos[cube_z] = resting_z + LIFT_MIN + 0.01
        mujoco.mj_forward(model, data)
        track_lift(model, data)
        self.assertFalse(success(model, data))

        # The cube is within the resting height tolerance, but the table is still below it.
        data.qpos[cube_z] = resting_z + 0.004
        mujoco.mj_forward(model, data)
        self.assertFalse(success(model, data))
        mujoco.mj_step(model, data, nstep=200)
        self.assertTrue(success(model, data))

        mujoco.mj_resetData(model, data)
        self.assertEqual(data.userdata[0], 0.0)


if __name__ == "__main__":
    unittest.main()
