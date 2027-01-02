"""No ROS, robot or GPU: pytest src/robot_learning/tests (needs pioneer_humanoid and humanoid_robot_learning on the path, and mujoco)."""
import math
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from humanoid_robot_learning.deploy import real_arm
from humanoid_robot_learning.deploy.arm_state import GRIPPER, MIT_CONTROL, N_ARM, ArmState
from humanoid_robot_learning.deploy.real_arm import RealArmRunner, ReplayPolicy, WavePolicy, lens_failures, sim_focal_px
from humanoid_robot_learning.deploy.rehearse import POSE_PATHS, write_overlay
from humanoid_robot_learning.recording.arm_pose_io import arm_pose_to_vector_deg, vector_to_arm_pose
from joint_config import cmd_to_motor_deg, find_actuators, find_calibration

HOME = np.array([0.0, 10, 0, 90, 0, 0, 0])


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class FakeArm:
    """joint_command + motors: tracks the last pose perfectly, unless told not to."""

    def __init__(self, tmp_path, side="left", inactive=(), **runner_args):
        calibration, actuators = write_overlay(tmp_path / "overlay", side)
        if inactive:
            cfg = yaml.safe_load(actuators.read_text())
            for slot in inactive:
                group, joint = POSE_PATHS[slot]
                cfg["safety"][side][group][joint]["active"] = False
            actuators.write_text(yaml.safe_dump(cfg))
        self.clock, self.q, self.sent, self.frozen, self.dead, self.driving = Clock(), HOME.copy(), [], False, False, True
        self.setpoint_offset, self.sag = 0.0, 0.0
        self.hold_steps = 0
        self.state = ArmState(calibration, actuators, side, use_gripper=False, clock=self.clock)
        self.runner_args = runner_args
        self.feedback()

    def feedback(self):
        if not self.dead:
            for j, q in zip(self.state.joints, self.q):
                self.state.on_feedback(NS(motor_id=j["motor_id"], position=cmd_to_motor_deg(j, q)))

    def publish(self, pose, gripper):
        self.sent.append(np.array(pose))
        if self.driving:
            for j, q, a in zip(self.state.joints, pose, self.state.active):
                if a:
                    self.state.on_motor_cmd(NS(motor_id=j["motor_id"], control_type=MIT_CONTROL, kp=50.0,
                                               position=math.radians(cmd_to_motor_deg(j, q + self.setpoint_offset))))
        if not self.frozen:
            self.q = np.where(self.state.active, pose - self.sag, self.q)

    def sleep(self, s):
        self.clock.t += max(s, 1e-3)
        self.feedback()
        if self.holding():
            self.hold_steps += 1
            if self.hold_steps > 5:
                raise KeyboardInterrupt

    def holding(self):
        return getattr(self, "runner", None) is not None and self.runner_stopped

    def run(self, policy, live=True, **run_args):
        self.runner = RealArmRunner(self.state, policy, fps=25, publish=self.publish if live else None, clock=self.clock, sleep=self.sleep,
                                    **{"box_deg": 5.0, **self.runner_args})
        self.runner_stopped = False
        hold = self.runner.hold

        def spy(reason):
            self.runner_stopped = True
            hold(reason)
        self.runner.hold = spy
        return self.runner.run(**{"max_s": 2.0, **run_args})


def target(q_deg, grip=0.0):
    return lambda obs: np.append(np.radians(q_deg), grip)


@pytest.mark.parametrize("side", ["left", "right"])
def test_arm_pose_round_trip(side):
    def msg_type():
        return NS(shoulder=NS(), elbow=NS(), wrist=NS())
    q = np.arange(1.0, 8.0)
    msg = vector_to_arm_pose(msg_type, q, is_left=side == "left", gripper=1.4)
    assert msg.is_left == (side == "left") and msg.include_gripper and msg.gripper_position == 1.0
    assert (msg.shoulder.position, msg.elbow.position, msg.wrist.position) == ([1, 2, 3], [4, 5], [6, 7])
    np.testing.assert_allclose(arm_pose_to_vector_deg(msg), q)
    assert not vector_to_arm_pose(msg_type, q).include_gripper
    with pytest.raises(ValueError):
        vector_to_arm_pose(msg_type, q[:6])


@pytest.mark.parametrize("side", ["left", "right"])
def test_shipped_config_is_refused(side):
    """Nothing is calibrated or active in the repo, so a live run must not start. Changes once the arm is calibrated."""
    state = ArmState(find_calibration(None), find_actuators(None), side)
    failures = " ".join(state.config_failures(live=True))
    if all(j["calibrated"] for j in state.joints):
        pytest.skip("the arm has been calibrated")
    assert failures.count("is not calibrated: run") == N_ARM + 1 and GRIPPER in failures


@pytest.mark.parametrize("side", ["left", "right"])
def test_live_run_seeds_from_the_measured_pose_and_holds(tmp_path, side):
    arm = FakeArm(tmp_path, side)
    assert arm.state.config_failures(live=True) == []
    np.testing.assert_allclose(arm.state.snapshot()[1], HOME, atol=1e-9)
    assert arm.run(WavePolicy(25)).startswith("done")
    np.testing.assert_allclose(arm.sent[0], HOME, atol=1e-6)
    assert np.abs(np.array(arm.sent) - HOME).max() <= 5.0 + 1e-6
    assert arm.hold_steps and np.allclose(arm.sent[-1], arm.sent[-3])


def test_dry_run_publishes_nothing(tmp_path):
    arm = FakeArm(tmp_path)
    assert arm.run(WavePolicy(25), live=False).startswith("done")
    assert arm.sent == []


def test_far_first_target_is_refused(tmp_path):
    arm = FakeArm(tmp_path)
    assert "first target" in arm.run(target(HOME + 20))
    assert np.allclose(arm.sent, HOME)


def test_box_limits_and_inactive_joints(tmp_path):
    arm = FakeArm(tmp_path, inactive=(1, 2), box_deg=5.0)
    arm.run(target(HOME + 12))
    np.testing.assert_allclose(np.array(arm.sent).max(axis=0), HOME + np.where(arm.state.active, 5.0, 0.0), atol=1e-6)
    arm = FakeArm(tmp_path / "limits", box_deg=None)
    arm.q = np.array([0.0, 0, 0, 125, 0, 0, 0])
    arm.feedback()
    arm.run(target(arm.q + 10))
    assert np.array(arm.sent)[:, 3].max() == pytest.approx(130.0)


@pytest.mark.parametrize("bad", [np.full(8, np.nan), np.zeros(7)])
def test_bad_actions_stop(tmp_path, bad):
    assert "bad action" in FakeArm(tmp_path).run(lambda obs: bad)


def test_lost_feedback_stops_and_still_holds(tmp_path):
    arm = FakeArm(tmp_path)

    def policy(obs):
        arm.dead = arm.clock.t > 2.5
        return np.append(np.radians(HOME), 0)
    assert "lost data" in arm.run(policy, max_s=10)
    assert arm.hold_steps and np.isfinite(arm.sent[-1]).all()


def test_wrong_setpoint_or_undriven_joint_stops_the_seed(tmp_path):
    arm = FakeArm(tmp_path)
    arm.setpoint_offset = 10.0
    assert "setpoint is not the measured pose" in arm.run(WavePolicy(25))
    arm = FakeArm(tmp_path / "undriven")
    arm.driving = False
    assert "not driving" in arm.run(WavePolicy(25))
    assert np.allclose(arm.sent, HOME)


def test_arm_left_behind_stops(tmp_path):
    arm = FakeArm(tmp_path, box_deg=None, max_speed_dps=20.0)
    arm.frozen = True
    step = iter(range(1000))
    assert "left the arm behind" in arm.run(lambda obs: np.append(np.radians(HOME + next(step)), 0), max_s=5)


def test_setpoint_never_steps_to_the_sagged_pose(tmp_path):
    """The policy asks for the measured pose, 4 deg under the setpoint holding the arm up: get there at --max-speed."""
    arm = FakeArm(tmp_path, max_speed_dps=10.0)
    arm.sag = 4.0
    arm.run(lambda obs: np.append(obs["observation.state"][:N_ARM], 0), home_deg=HOME, max_s=0.3)
    assert np.abs(np.diff(np.array(arm.sent), axis=0)).max() <= 10.0 / 25 + 1e-6


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_every_exit_holds(tmp_path, error):
    arm = FakeArm(tmp_path)

    def policy(obs):
        raise error()
    if error is KeyboardInterrupt:
        assert arm.run(policy) == "Ctrl-C"
    else:
        with pytest.raises(error):
            arm.run(policy)
    assert arm.hold_steps


def test_home_ramp(tmp_path):
    arm = FakeArm(tmp_path)
    start, goal = HOME.copy(), HOME + np.array([10.0, 0, 0, -20, 0, 0, 0])
    arm.run(WavePolicy(25), home_deg=goal, home_rate=10.0)
    steps = np.abs(np.diff(np.array(arm.sent)[:60], axis=0)).max()
    assert steps <= 10.0 / 25 + 1e-6
    assert min(np.abs(np.array(arm.sent) - goal).max(axis=1)) < 1e-6 and np.allclose(arm.sent[0], start)


def test_lens():
    want = sim_focal_px("wrist_left", 640)
    assert lens_failures("wrist_left", want, 640) == [] and lens_failures("wrist_left", None, 640)
    assert "48 deg" in lens_failures("wrist_left", 723.0, 640)[0]


def test_gripper_left_out_by_joint_command(tmp_path):
    """joint_command leaves a joint out when it starts outside its limits; an open gripper at -0.0 deg with lower_limit 0 is."""
    def state(lower):
        calibration, actuators = write_overlay(tmp_path / f"o{len(list(tmp_path.iterdir()))}", "left", gripper=True)
        cal = yaml.safe_load(calibration.read_text())
        cal["left"]["gripper"]["open_close"]["lower_limit"] = lower
        calibration.write_text(yaml.safe_dump(cal))
        s = ArmState(calibration, actuators, "left", clock=Clock())
        s.on_feedback(NS(motor_id=s.gripper["motor_id"], position=cmd_to_motor_deg(s.gripper, -0.01)))
        return s
    assert "gripper" in state(0.0).limit_failures(HOME)[0] and state(-2.0).limit_failures(HOME) == []
    s = state(-2.0)
    assert s.undriven()[-1] == GRIPPER
    s.on_motor_cmd(NS(motor_id=s.gripper["motor_id"], control_type=MIT_CONTROL, kp=9.0, position=0.0))
    assert GRIPPER not in s.undriven()


def test_v2_scene_robot_is_the_v2_model():
    """mujoco_pioneer_v2 renames and re-zeroes the joints; every link must still be where pioneer_v2_humanoid puts it."""
    mujoco = pytest.importorskip("mujoco")
    from pioneer_humanoid import mujoco_pioneer_v2 as rig, pioneer_v2_arms as v2
    model, original = rig.arm_spec(visuals=False).compile(), v2.humanoid_spec().compile()
    d, o = mujoco.MjData(model), mujoco.MjData(original)
    mujoco.mj_resetDataKeyframe(original, o, original.key("stand").id)
    rng = np.random.default_rng(0)
    for _ in range(10):
        for side in ("left", "right"):
            names = [f"{side}_{j}" for j in rig.ARM_JOINT_SUFFIXES]
            q = np.array([rng.uniform(*model.joint(n).range) for n in names])
            for n, m, a, b in zip(names, v2.joint_names(side), q, v2.command_to_v2(q)):
                d.joint(n).qpos[0], o.joint(m).qpos[0] = a, b
        mujoco.mj_forward(model, d)
        mujoco.mj_forward(original, o)
        for b in range(1, original.nbody):
            want = rig._R @ o.xpos[b] + [rig.RIG_SHOULDER[0], 0.0, -rig.GROUND_BELOW_BASE]
            assert np.allclose(d.body(original.body(b).name).xpos, want, atol=1e-9)


def test_v2_head_camera_looks_down_at_the_table():
    mujoco = pytest.importorskip("mujoco")
    from pioneer_humanoid import mujoco_pioneer_v2 as rig
    model = rig.arm_spec({"ego": (480, 640)}, visuals=False).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera = data.cam("ego")
    looking = -camera.xmat.reshape(3, 3)[:, 2]
    assert model.body(model.cam("ego").bodyid[0]).name == "head"
    assert np.allclose(looking, [math.cos(math.radians(50)), 0.0, -math.sin(math.radians(50))], atol=0.01)
    hit = np.array([-1], dtype=np.int32)
    assert mujoco.mj_ray(model, data, camera.xpos, looking, None, 1, -1, hit) < 0  # nothing of the robot in front of the lens


def test_replay_policy(tmp_path):
    actions = np.arange(16.0).reshape(2, 8)
    np.savez(tmp_path / "a.npz", actions=actions, cameras=np.array(["ego"]), sizes=np.array([[4, 6]]))
    policy = ReplayPolicy(tmp_path / "a.npz")
    obs = {"observation.images.ego": np.zeros((4, 6, 3), np.uint8)}
    assert policy.cameras == {"ego": (4, 6)} and [policy(obs)[0] for _ in range(3)] == [0.0, 8.0, 8.0]
    policy.reset()
    assert policy(obs)[0] == 0.0
    with pytest.raises(ValueError, match="camera ego"):
        policy({"observation.images.ego": np.zeros((6, 4, 3), np.uint8)})


@pytest.mark.parametrize("side", ["left", "right"])
def test_scene_overlay_meets_joint_commands_startup_rules(tmp_path, side):
    """kp x tracking fault + feed-forward <= the torque cap, and the gripper's fault covers its travel (joint_command_core.cpp)."""
    calibration, actuators = (yaml.safe_load(p.read_text()) for p in write_overlay(tmp_path / "o", side, gripper=True, gravity_ff=True))
    safety = actuators["safety"][side]
    for group, joint in POSE_PATHS:
        j = safety[group][joint]
        assert j["gravity_ff_max_torque"] > 0
        assert j["mit_kp"] * math.radians(j["mit_max_track_err"]) + j["gravity_ff_max_torque"] <= j["mit_max_torque"]
    gripper, limits = safety["gripper"]["open_close"], calibration[side]["gripper"]["open_close"]
    assert gripper["mit_max_track_err"] >= limits["upper_limit"] - limits["lower_limit"]
    assert gripper["mit_kp"] * math.radians(gripper["mit_max_track_err"]) <= gripper["mit_max_torque"]


def test_dry_run_creates_no_publisher():
    import inspect
    assert "create_publisher(ArmPose, self.topic, 10) if live else None" in inspect.getsource(real_arm.RosIO.__init__)


# ---- the whole humanoid's arms ------------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["left", "right"])
def test_humanoid_arm_matches_the_8dof_arm(side):
    """The same command turns both models' grippers the same way, to the 0.3 deg the v2 CAD's shoulder_roll axis is off its upper arm."""
    mujoco = pytest.importorskip("mujoco")
    from pioneer_humanoid import pioneer_v2_arms as v2
    from pioneer_humanoid.arm_8dof_params import ARM_JOINT_SUFFIXES
    from pioneer_humanoid.mujoco_bimanual_arm_8dof import arm_spec

    a, b = arm_spec().compile(), v2.humanoid_spec().compile()
    da, db = mujoco.MjData(a), mujoco.MjData(b)
    world = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])  # the 8dof model faces +x, the humanoid -y
    limits = v2.command_limits(side)
    rng = np.random.default_rng(0)

    def rotations(q):
        da.qpos[[a.joint(f"{side}_{j}").qposadr[0] for j in ARM_JOINT_SUFFIXES]] = q
        db.qpos[[b.joint(n).qposadr[0] for n in v2.joint_names(side)]] = v2.command_to_v2(q)
        mujoco.mj_forward(a, da)
        mujoco.mj_forward(b, db)
        return world @ da.body(f"{side}_link7").xmat.reshape(3, 3), db.body(f"{side[0]}_gripper").xmat.reshape(3, 3)
    ra, rb = rotations(np.zeros(N_ARM))
    fixed = ra.T @ rb  # the two link frames are drawn differently: a constant turn
    for q in rng.uniform(limits[:, 0], limits[:, 1], (50, N_ARM)):
        np.testing.assert_allclose(v2.v2_to_command(v2.command_to_v2(q)), q, atol=1e-12)
        ra, rb = rotations(q)
        angle = math.degrees(math.acos(np.clip((np.trace((ra @ fixed).T @ rb) - 1) / 2, -1, 1)))
        assert angle < 0.7, (np.degrees(q).round(), angle)
