"""Rehearse real_arm.py with no robot: the real joint_command node drives the whole humanoid in MuJoCo.

    python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/r1                       # seed, home, a small wave, hold
    python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/r2 --scenario <...>

Scenarios: `drop-motor` (one motor goes silent mid-run), `ctrl-c`, `sudden-release` (whoever supports the arm lets go at once
instead of easing it down: joint_command's watchdog can take the drop for a runaway and limp the arm; not every time).

Needs ROS with joint_command built and sourced, and mujoco. Real: real_arm.py --live, joint_command, its gains, limits and
watchdog from arm_actuators.yaml. Simulated: the motors (an ideal MIT drive each: kp, kd, torque cap), the CAN bus, and the
arm (pioneer_v2_humanoid's estimated masses; no gear friction or backlash). The calibration is invented, since the arm has
none yet, and every joint but the gripper is made active, in copies of the two config files: the shipped ones aren't touched.

It can't reach a real arm: its own ROS domain, localhost only, and MotorCmd on a topic can_node doesn't listen to. It proves
the software path, not the arm: masses, friction, calibration and motor directions are only settled on the bench.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from pioneer_humanoid import pioneer_v2_arms as v2
from pioneer_humanoid.arm_8dof_params import ARM_ARMATURE

from humanoid_robot_learning.deploy.arm_state import GRIPPER, N_ARM, load_joint_map
from humanoid_robot_learning.deploy.real_arm import MAX_SPEED_DPS

from joint_config import ARM_POSE_JOINTS, cmd_to_motor_deg, find_actuators, find_calibration, motor_to_cmd_deg  # noqa: E402  (path set by arm_state)

MOTOR_TOPIC = "/rehearsal/motorCMD"
FEEDBACK_HZ = 100.0
START_DEG = np.array([10.0, 16.0, 0.0, 30.0, 0.0, 0.0, 0.0])  # command frame: near hanging, clear of the hips
SUPPORT_S = 1.2  # a person eases the arm onto its drives over this long, within real_arm.py's seed
POSE_PATHS = ARM_POSE_JOINTS


def write_overlay(folder: Path, side: str, seed: int = 0) -> tuple[Path, Path]:
    """A joint_command share folder whose config is the shipped one, calibrated (invented) and active. -> its two files"""
    share = folder / "share"
    config = share / "joint_command" / "config"
    config.mkdir(parents=True)
    index = share / "ament_index" / "resource_index" / "packages"
    index.mkdir(parents=True)
    (index / "joint_command").touch()
    calibration = yaml.safe_load(find_calibration(None).read_text())
    actuators = yaml.safe_load(find_actuators(None).read_text())
    rng = np.random.default_rng(seed)
    for group, joint in POSE_PATHS:
        calibration[side][group][joint].update(direction=int(rng.choice([-1, 1])), zero_offset=float(rng.uniform(-90, 90)))
        actuators["safety"][side][group][joint]["active"] = True
    (config / "arm_calibration.yaml").write_text(yaml.safe_dump(calibration))
    (config / "arm_actuators.yaml").write_text(yaml.safe_dump(actuators))
    return config / "arm_calibration.yaml", config / "arm_actuators.yaml"


class SimArm:
    """One arm of the humanoid behind ideal MIT drives, in the motor frame of a calibration. The rest of the robot holds still."""

    def __init__(self, calibration: Path, side: str, support_s: float = SUPPORT_S) -> None:
        import mujoco

        self._mj = mujoco
        joints = {info["slot"]: dict(info, motor_id=i) for i, info in load_joint_map(calibration, side).items() if info["name"] != GRIPPER}
        self.joints = [joints[i] for i in range(N_ARM)]
        spec = v2.humanoid_spec()
        for geom in [g for g in spec.geoms if not (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(geom)  # the visual meshes: about 1 GB that physics doesn't use (each link's mass is written in the .xml)
        used = {g.meshname for g in spec.geoms}
        for mesh in [m for m in spec.meshes if m.name not in used]:
            spec.delete(mesh)
        for name in v2.joint_names(side):
            spec.joint(name).armature = ARM_ARMATURE
        spec.option.timestep = 0.001
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        names = v2.joint_names(side)
        self.qadr = [self.model.joint(n).qposadr[0] for n in names]
        self.act = [self.model.actuator(n).id for n in names]
        self.dof = [self.model.joint(n).dofadr[0] for n in names]
        # Someone holds the arm until joint_command drives it, then eases off: a stiff spring (the model's own gains) that fades.
        self._held = v2.command_to_v2(np.radians(START_DEG))
        self._support_gains = self.model.actuator_gainprm[self.act, 0].copy(), -self.model.actuator_biasprm[self.act, 2].copy()
        self._support_s, self._driven_at = support_s, None
        self.data.qpos[self.qadr] = self._held
        self.model.actuator_gainprm[self.act, 0] = 0.0
        self.model.actuator_biasprm[self.act, :3] = 0.0
        self.model.actuator_ctrllimited[self.act] = 0
        mujoco.mj_forward(self.model, self.data)

    def command(self, motor_id: int, position_rad: float, kp: float, kd: float, torque: float) -> None:
        slot = next((i for i, j in enumerate(self.joints) if j["motor_id"] == motor_id), None)
        if slot is None:
            return
        if kp > 0 and self._driven_at is None:
            self._driven_at = self.data.time
        a, joint = self.act[slot], self.joints[slot]
        q = np.zeros(N_ARM)
        q[slot] = np.radians(motor_to_cmd_deg(joint, np.degrees(position_rad)))
        self.data.ctrl[a] = v2.command_to_v2(q)[slot]
        self.model.actuator_gainprm[a, 0] = kp
        self.model.actuator_biasprm[a, :3] = [torque * joint["direction"] * v2.SIGN[slot], -kp, -kd]

    def step(self) -> None:
        held = 1.0 if self._driven_at is None else 1.0 - (self.data.time - self._driven_at) / max(self._support_s, 1e-6)
        kp, kd = self._support_gains
        self.data.qfrc_applied[self.dof] = max(held, 0.0) * (kp * (self._held - self.data.qpos[self.qadr]) - kd * self.data.qvel[self.dof])
        self._mj.mj_step(self.model, self.data)

    def feedback(self) -> list[tuple[int, float, float]]:
        """(motor id, deg, N.m) in the motor frame."""
        q = np.degrees(v2.v2_to_command(self.data.qpos[self.qadr]))
        tau = self.data.actuator_force[self.act] * v2.SIGN
        return [(j["motor_id"], cmd_to_motor_deg(j, q[i]), tau[i] * j["direction"]) for i, j in enumerate(self.joints)]


def simulate(arm: SimArm, stop: threading.Event, dropped: set[int], trace: list) -> None:
    """Real-time physics + the bus: MotorCmd in, MotorFeedback out."""
    import rclpy
    from common_msgs.msg import MotorCmd, MotorFeedback
    from rclpy.node import Node

    node = Node("rehearsal_motors")
    lock = threading.Lock()

    def on_cmd(msg) -> None:
        if msg.control_type == MotorCmd.MIT_CONTROL and msg.motor_id not in dropped:
            with lock:
                arm.command(int(msg.motor_id), msg.position, msg.kp, msg.kd, msg.torque)
    node.create_subscription(MotorCmd, MOTOR_TOPIC, on_cmd, 100)
    pub = node.create_publisher(MotorFeedback, "/interfacing/motorFeedback", 100)
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    t0, next_feedback = time.monotonic(), 0.0
    while not stop.is_set():
        now = time.monotonic() - t0
        with lock:
            if now - arm.data.time > 0.5:
                print("[REHEARSAL] the simulation can't keep real time: timing results are not valid", flush=True)
                t0 += now - arm.data.time
                now = arm.data.time
            while arm.data.time < now:
                arm.step()
            samples = arm.feedback()
        if now >= next_feedback:
            next_feedback = now + 1.0 / FEEDBACK_HZ
            trace.append(np.concatenate([[now], arm.data.qpos]))
            for motor_id, deg, torque in samples:
                if motor_id not in dropped:
                    pub.publish(MotorFeedback(motor_id=motor_id, position=deg, torque=torque, temperature=30))
        time.sleep(0.001)
    executor.shutdown()
    spinner.join(timeout=2.0)
    node.destroy_node()


def main() -> None:
    p = argparse.ArgumentParser(description="Rehearse real_arm.py --live against the whole humanoid in MuJoCo, through the real joint_command.")
    p.add_argument("--side", choices=["left", "right"], default="left")
    p.add_argument("--scenario", choices=["normal", "drop-motor", "ctrl-c", "sudden-release"], default="normal")
    p.add_argument("--policy", default="wave", help="as for real_arm.py; only policies without cameras")
    p.add_argument("--max-s", type=float, default=8.0)
    p.add_argument("--max-speed", type=float, default=MAX_SPEED_DPS, help="deg/s, as for real_arm.py; try 15 to see joint_command fault")
    p.add_argument("--home-rate", type=float, default=8.0, help="deg/s of the ramp to home")
    p.add_argument("--out", required=True, type=Path, help="a new folder for the logs")
    p.add_argument("--ros-domain", default="87", help="must be unused; one per rehearsal running at the same time")
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    node_binary = next((d / "lib/joint_command/joint_command_node" for d in map(Path, os.environ.get("AMENT_PREFIX_PATH", "").split(":"))
                        if (d / "lib/joint_command/joint_command_node").exists()), None)
    if node_binary is None:
        raise SystemExit("joint_command is not built: colcon build --packages-up-to joint_command, then source install/setup.bash")
    calibration, actuators = write_overlay(args.out / "joint_command_overlay", args.side)

    localhost = {"ROS_LOCALHOST_ONLY": "1"} if os.environ.get("ROS_DISTRO") == "humble" else {"ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST"}
    os.environ.update(ROS_DOMAIN_ID=args.ros_domain, **localhost)
    env = dict(os.environ, AMENT_PREFIX_PATH=f"{args.out / 'joint_command_overlay'}:{os.environ['AMENT_PREFIX_PATH']}")
    import rclpy
    rclpy.init()
    probe = rclpy.create_node("rehearsal_probe")
    time.sleep(1.0)
    others = [n for n in probe.get_node_names() if n != "rehearsal_probe"]
    probe.destroy_node()
    if others:
        raise SystemExit(f"ROS domain {args.ros_domain} is in use ({', '.join(others)}): not starting")

    arm, stop, dropped, trace = SimArm(calibration, args.side, 0.0 if args.scenario == "sudden-release" else SUPPORT_S), threading.Event(), set(), []
    sim = threading.Thread(target=simulate, args=(arm, stop, dropped, trace), daemon=True)
    sim.start()
    jc_log = (args.out / "joint_command.log").open("w")
    joint_command = subprocess.Popen([str(node_binary), "--ros-args", "-p", f"arms:=[{args.side}]", "-p", "control_type:=0",
                                      "-p", f"motor_cmd_topic:={MOTOR_TOPIC}"], env=env, stdout=jc_log, stderr=subprocess.STDOUT)
    runner = None
    try:
        time.sleep(1.5)
        runner = subprocess.Popen(
            [sys.executable, "-u", "-m", "humanoid_robot_learning.deploy.real_arm", "--policy", args.policy, "--live", "--no-gripper", "--home",
             "--home-rate", str(args.home_rate), "--side", args.side,
             "--max-s", str(args.max_s), "--max-speed", str(args.max_speed), "--motor-cmd-topic", MOTOR_TOPIC,
             "--calibration", str(calibration), "--actuators", str(actuators), "--log-dir", str(args.out / "runs")],
            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        runner.stdin.write("live\n")
        runner.stdin.flush()

        def interrupt(after_s: float) -> None:
            threading.Timer(after_s, lambda: runner.poll() is None and runner.send_signal(signal.SIGINT)).start()
        policy_started = False
        for line in runner.stdout:
            print(line, end="", flush=True)
            if "[LIVE]" in line and not policy_started:
                policy_started = True
                if args.scenario == "ctrl-c":
                    interrupt(2.0)
                elif args.scenario == "drop-motor":
                    threading.Timer(2.0, lambda: dropped.add(arm.joints[3]["motor_id"])).start()
            if "[HOLD]" in line:
                interrupt(3.0)
        runner.wait(timeout=10)
    finally:
        for process in (runner, joint_command):
            if process is not None and process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
        stop.set()
        sim.join(timeout=5)
        jc_log.close()
        np.savez_compressed(args.out / "qpos.npz", trace=np.array(trace))
        rclpy.try_shutdown()
    print(f"[REHEARSAL] {args.scenario}: runner exit {runner.returncode}; logs in {args.out}")


if __name__ == "__main__":
    main()
