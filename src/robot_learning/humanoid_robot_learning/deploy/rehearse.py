"""Rehearse real_arm.py with no robot: the real joint_command node drives the whole humanoid in MuJoCo, or a task scene.

    python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/r1                       # seed, home, a small wave, hold
    python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/r2 --scenario <...>

A trained policy, in the scene it was trained on (left arm on its stand, with the cameras and the gripper):

    python3 -m humanoid_robot_learning.deploy.rehearse --out /tmp/r3 --scene peg_insert --policy <...>/pretrained_model \\
        --task "insert the peg into the hole" --max-s 30 --max-speed 90 --box 0

`--policy expert` replays the scene's scripted demo for that layout (teleop's synthetic_tasks.py, needs scipy) instead: it solves
the task at the sim's gains, but it is played blind, so it can't correct the errors these gains add, as a policy might. --cameras
adds cameras to it. Without a GPU, --no-shadows renders about 6x faster; a checkpoint then sees images it wasn't trained on.

Options this script doesn't know go to real_arm.py. --gravity-ff turns on joint_command's gravity feed-forward (off in the
shipped config) with a tighter tracking fault, to see what it would buy; its model and the simulated arm share the same masses,
so that is the best case.

Scenarios: `drop-motor` (one motor goes silent mid-run), `ctrl-c`, `sudden-release` (whoever supports the arm lets go at once
instead of easing it down: joint_command's watchdog can take the drop for a runaway and limp the arm; not every time).

Needs ROS with joint_command built and sourced, and mujoco. Real: real_arm.py --live, joint_command, its gains, limits and
watchdog from arm_actuators.yaml. Simulated: the motors (an ideal MIT drive each: kp, kd, torque cap), the CAN bus, and the
arm (pioneer_v2_humanoid's estimated masses; no gear friction or backlash). The calibration is invented, since the arm has
none yet, as is the gripper's whole config (scenes only), and every joint is made active, in copies of
the two config files: the shipped ones aren't touched.

It can't reach a real arm: its own ROS domain, localhost only, and MotorCmd on a topic can_node doesn't listen to. It proves
the software path, not the arm: masses, friction, calibration and motor directions are only settled on the bench.
"""
from __future__ import annotations

import argparse
import array
import json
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
from pioneer_humanoid.arm_8dof_params import ARM_ARMATURE, ARM_JOINT_SUFFIXES, DEFAULT_JOINT_POS, GRIPPER_STROKE

from humanoid_robot_learning.deploy.arm_state import N_ARM, load_joint_map
from humanoid_robot_learning.deploy.real_arm import MAX_SPEED_DPS, REPO, sim_focal_px
from humanoid_robot_learning.recording.schema import load_yaml

from joint_config import ARM_POSE_JOINTS, cmd_to_motor_deg, find_actuators, find_calibration, motor_to_cmd_deg  # noqa: E402  (path set by arm_state)

MOTOR_TOPIC = "/rehearsal/motorCMD"
FEEDBACK_HZ = 100.0
START_DEG = np.array([10.0, 16.0, 0.0, 30.0, 0.0, 0.0, 0.0])  # command frame: near hanging, clear of the hips
SUPPORT_S = 1.2  # a person eases the arm onto its drives over this long, within real_arm.py's seed
POSE_PATHS = ARM_POSE_JOINTS
SCHEMA = REPO / "src/robot_learning/config/pioneer_8dof_dataset_schema.yaml"


# The gripper has no config to copy. Invented: 60 deg of motor for the whole stroke, and the AK40-10's peak
# torque (4.1 N.m): at its rated 1.3 it can't overcome the sim gripper's 25 N of (estimated) friction.
GRIPPER_TRAVEL_DEG = 60.0
GRIPPER_R = GRIPPER_STROKE / np.radians(GRIPPER_TRAVEL_DEG)  # m of finger per rad of motor
GRIPPER_BLOCK = dict(active=True, control_type=0, mit_family="ak",
                     mit_kp=3.7, mit_kd=0.1, mit_max_torque=4.0, mit_max_track_err=61.0, mit_fault_kd=0.5)
FF_TRACK_ERR_DEG = 6.0  # with --gravity-ff: leaves room under the rated torque for the feed-forward (joint_command's stall rule)


def write_overlay(folder: Path, side: str, seed: int = 0, gripper: bool = False, gravity_ff: bool = False) -> tuple[Path, Path]:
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
        block = actuators["safety"][side][group][joint]
        block["active"] = True
        if gravity_ff:
            stall = 1.02 * block["mit_kp"] * np.radians(FF_TRACK_ERR_DEG)  # 2 %: the drive rounds kp
            block.update(mit_max_track_err=FF_TRACK_ERR_DEG, gravity_ff_scale=1.0, gravity_ff_max_torque=float(block["mit_max_torque"] - stall))
    if gripper:
        calibration[side]["gripper"]["open_close"].update(direction=-1, zero_offset=12.0, upper_limit=GRIPPER_TRAVEL_DEG, limit_range=True)
        actuators["safety"][side]["gripper"] = {"open_close": dict(GRIPPER_BLOCK)}
    (config / "arm_calibration.yaml").write_text(yaml.safe_dump(calibration))
    (config / "arm_actuators.yaml").write_text(yaml.safe_dump(actuators))
    return config / "arm_calibration.yaml", config / "arm_actuators.yaml"


def record_expert(scene: str, seed: int, cameras: dict[str, tuple[int, int]], path: Path) -> float:
    """Save the scripted demo of this layout for real_arm.py's ReplayPolicy. -> its length, s"""
    sys.path.insert(0, str(REPO / "src/teleop/pioneer_leader_arm_teleop/synthetic"))
    from synthetic_teleop import run_episode  # adds its own paths

    actions: list[np.ndarray] = []
    ok, seconds, notes, _ = run_episode(scene, seed, lambda action, *_: actions.append(action), record_every=4)  # 100 Hz / 4 = the schema's 25
    if not ok:
        raise SystemExit(f"the scripted demo itself fails on seed {seed} ({'; '.join(notes)}): pick another --seed")
    np.savez(path, actions=np.array(actions), cameras=np.array(list(cameras)), sizes=np.array(list(cameras.values())).reshape(-1, 2))
    return seconds


class SimArm:
    """One arm behind ideal MIT drives, in the motor frame of a calibration: the whole humanoid's (the rest of it holds still),
    or with `scene` the 8dof rig's in that scene, gripper included."""

    def __init__(self, calibration: Path, side: str, support_s: float = SUPPORT_S, scene: str | None = None,
                 cameras: dict[str, tuple[int, int]] | None = None, seed: int = 0) -> None:
        import mujoco

        self._mj = mujoco
        joints = {info["slot"]: dict(info, motor_id=i) for i, info in load_joint_map(calibration, side).items()}
        self.joints = [joints[i] for i in range(N_ARM)]
        self._hook = self._success = self._hold_until = self.succeeded_at = None
        # model coordinate = scale * command (rad) + offset
        if scene is None:
            self.model, names = self._humanoid(side), v2.joint_names(side)
            self.scale, self.offset, start = v2.SIGN, v2.OFFSET, START_DEG
        else:
            from humanoid_mujoco_scenes import make_model, scene_step, scene_success
            self.model, names = make_model(scene, cameras=cameras), [f"{side}_{j}" for j in (*ARM_JOINT_SUFFIXES, "gripper")]
            self._hook, self._success = scene_step(scene), scene_success(scene)
            self.joints.append(joints[None])
            self.scale, self.offset = np.append(np.ones(N_ARM), GRIPPER_R), np.zeros(N_ARM + 1)
            start = np.append(np.degrees([DEFAULT_JOINT_POS[n] for n in names[:N_ARM]]), 0.0)
        self.data = mujoco.MjData(self.model)
        if scene is None:
            mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("stand").id)
        else:
            from humanoid_mujoco_scenes import scene_reset
            from pioneer_humanoid.mujoco_bimanual_arm_8dof import set_home
            set_home(self.model, self.data)
            if scene_reset(scene) is not None:
                scene_reset(scene)(self.model, self.data, np.random.default_rng([seed, 0]))  # the layout sim/evaluate.py gives this seed
        self.qadr = [self.model.joint(n).qposadr[0] for n in names]
        self.act = [self.model.actuator(n).id for n in names]
        self.dof = [self.model.joint(n).dofadr[0] for n in names]
        # Someone holds the arm until joint_command drives it, then eases off: a stiff joint spring and damper (the model's own gains)
        # that fade. MuJoCo integrates joint damping implicitly, so they can't go unstable.
        self._held = self.scale * np.radians(start) + self.offset
        self._support_gains = self.model.actuator_gainprm[self.act, 0].copy(), -self.model.actuator_biasprm[self.act, 2].copy()
        self._support_s, self._driven_at = support_s, None
        self._free = self.model.dof_damping[self.dof].copy()
        self._jnt = [self.model.joint(n).id for n in names]
        self.model.qpos_spring[self.qadr] = self._held
        self.data.qpos[self.qadr] = self._held
        self.model.actuator_gainprm[self.act, 0] = 0.0
        self.model.actuator_biasprm[self.act, :3] = 0.0
        self.model.actuator_ctrllimited[self.act] = 0
        self._hook_every = max(1, round(0.01 / self.model.opt.timestep))  # the scenes' control period
        self._steps = 0
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _humanoid(side: str):
        import mujoco

        spec = v2.humanoid_spec()
        for geom in [g for g in spec.geoms if not (g.contype or g.conaffinity) and g.type == mujoco.mjtGeom.mjGEOM_MESH]:
            spec.delete(geom)  # the visual meshes: about 1 GB that physics doesn't use (each link's mass is written in the .xml)
        used = {g.meshname for g in spec.geoms}
        for mesh in [m for m in spec.meshes if m.name not in used]:
            spec.delete(mesh)
        for name in v2.joint_names(side):
            spec.joint(name).armature = ARM_ARMATURE
        spec.option.timestep = 0.001
        return spec.compile()

    def command(self, motor_id: int, position_rad: float, kp: float, kd: float, torque: float) -> None:
        slot = next((i for i, j in enumerate(self.joints) if j["motor_id"] == motor_id), None)
        if slot is None:
            return
        if kp > 0 and self._driven_at is None:
            self._driven_at = self.data.time
        a, joint, scale = self.act[slot], self.joints[slot], self.scale[slot]
        # kp, kd and torque are per rad of motor; the gripper's model coordinate is m of finger.
        self.data.ctrl[a] = scale * np.radians(motor_to_cmd_deg(joint, np.degrees(position_rad))) + self.offset[slot]
        self.model.actuator_gainprm[a, 0] = kp / scale**2
        self.model.actuator_biasprm[a, :3] = [torque * joint["direction"] / scale, -kp / scale**2, -kd / scale**2]

    def step(self) -> None:
        if self._hook is not None and self._steps % self._hook_every == 0:
            self._hook(self.model, self.data)
        self._steps += 1
        held = 1.0 if self._driven_at is None else 1.0 - (self.data.time - self._driven_at) / max(self._support_s, 1e-6)
        kp, kd = self._support_gains
        # Against the drive's stiffness, this fade lets the arm sag evenly instead of all at the end.
        drive = self.model.actuator_gainprm[self.act, 0]
        self.model.jnt_stiffness[self._jnt] = kp if held >= 1.0 else np.minimum(kp, drive * max(held, 0.0) / (1.0 - held))
        self.model.dof_damping[self.dof] = self._free + max(held, 0.0) * kd
        self._mj.mj_step(self.model, self.data)
        if self._success is not None and self.succeeded_at is None:
            if not self._success(self.model, self.data):
                self._hold_until = self.data.time + 0.4  # success must last, as in sim/evaluate.py
            elif self._hold_until is not None and self.data.time >= self._hold_until:
                self.succeeded_at = self.data.time

    def feedback(self) -> list[tuple[int, float, float]]:
        """(motor id, deg, N.m) in the motor frame."""
        q = np.degrees((self.data.qpos[self.qadr] - self.offset) / self.scale)
        tau = self.data.actuator_force[self.act] * self.scale
        return [(j["motor_id"], cmd_to_motor_deg(j, q[i]), tau[i] * j["direction"]) for i, j in enumerate(self.joints)]


def camera_topic(name: str) -> str:
    return f"/rehearsal/{name}/image_rect"


def film(arm: SimArm, lock: threading.Lock, node, cameras: dict[str, tuple[int, int]], stop: threading.Event, shadows: bool) -> None:
    """Publish what the scene's cameras see, with a camera_info, at about 25 Hz."""
    import mujoco
    from sensor_msgs.msg import CameraInfo, Image

    data = mujoco.MjData(arm.model)
    renderers = {size: mujoco.Renderer(arm.model, *size) for size in set(cameras.values())}
    for renderer in renderers.values():
        for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
            renderer.scene.flags[flag] = shadows
    pubs = {n: (node.create_publisher(Image, camera_topic(n), 2), node.create_publisher(CameraInfo, f"/rehearsal/{n}/camera_info", 2))
            for n in cameras}
    frames, t0 = 0, time.monotonic()
    while not stop.is_set():
        start = time.monotonic()
        with lock:
            data.qpos[:] = arm.data.qpos
        mujoco.mj_forward(arm.model, data)
        for name, (height, width) in cameras.items():
            renderers[height, width].update_scene(data, name)
            pixels = renderers[height, width].render()
            info = CameraInfo(height=height, width=width)
            f = sim_focal_px(name, width)
            info.k = [f, 0.0, width / 2, 0.0, f, height / 2, 0.0, 0.0, 1.0]
            pubs[name][0].publish(Image(height=height, width=width, encoding="rgb8", step=3 * width, data=array.array("B", pixels.tobytes())))
            pubs[name][1].publish(info)
        frames += 1
        time.sleep(max(0.0, 0.04 - (time.monotonic() - start)))
    print(f"[REHEARSAL] cameras ran at {frames / (time.monotonic() - t0):.0f} Hz", flush=True)
    for renderer in renderers.values():
        renderer.close()


def simulate(arm: SimArm, stop: threading.Event, dropped: set[int], trace: list,
             cameras: dict[str, tuple[int, int]] | None = None, shadows: bool = True) -> None:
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
    filming = threading.Thread(target=film, args=(arm, lock, node, cameras, stop, shadows), daemon=True) if cameras else None
    if filming:
        filming.start()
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
    if filming:
        filming.join(timeout=5.0)
    executor.shutdown()
    spinner.join(timeout=2.0)
    node.destroy_node()


def main() -> None:
    p = argparse.ArgumentParser(description="Rehearse real_arm.py --live against the whole humanoid in MuJoCo, through the real joint_command.")
    p.add_argument("--side", choices=["left", "right"], default="left")
    p.add_argument("--scenario", choices=["normal", "drop-motor", "ctrl-c", "sudden-release"], default="normal")
    p.add_argument("--policy", default="wave", help="as for real_arm.py, or `expert` with --scene")
    p.add_argument("--scene", default=None, help="a humanoid_mujoco_scenes scene, instead of the whole humanoid")
    p.add_argument("--seed", type=int, default=1000, help="the scene's layout, as in sim/evaluate.py")
    p.add_argument("--cameras", default="", help="with --policy expert: cameras to run too, e.g. ego,wrist_left")
    p.add_argument("--no-shadows", action="store_true", help="faster, less faithful camera images")
    p.add_argument("--gravity-ff", action="store_true", help="joint_command's gravity feed-forward on (see above)")
    p.add_argument("--max-s", type=float, default=8.0)
    p.add_argument("--max-speed", type=float, default=MAX_SPEED_DPS, help="deg/s, as for real_arm.py; try 15 to see joint_command fault")
    p.add_argument("--home-rate", type=float, default=8.0, help="deg/s of the ramp to home")
    p.add_argument("--out", required=True, type=Path, help="a new folder for the logs")
    p.add_argument("--ros-domain", default="87", help="must be unused; one per rehearsal running at the same time")
    args, runner_args = p.parse_known_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    node_binary = next((d / "lib/joint_command/joint_command_node" for d in map(Path, os.environ.get("AMENT_PREFIX_PATH", "").split(":"))
                        if (d / "lib/joint_command/joint_command_node").exists()), None)
    if node_binary is None:
        raise SystemExit("joint_command is not built: colcon build --packages-up-to joint_command, then source install/setup.bash")
    calibration, actuators = write_overlay(args.out / "joint_command_overlay", args.side, gripper=args.scene is not None, gravity_ff=args.gravity_ff)
    schema, cameras = load_yaml(SCHEMA), {}
    if args.scene is not None:
        if args.policy == "expert":
            sizes = {k: (v["height"], v["width"]) for k, v in schema["images"].items()}
            cameras = {k: sizes[k] for k in args.cameras.split(",") if k}
            seconds = record_expert(args.scene, args.seed, cameras, args.out / "expert.npz")
            print(f"[REHEARSAL] the scripted demo solves seed {args.seed} in {seconds:.1f} s", flush=True)
            args.policy = f"replay:{args.out / 'expert.npz'}"
        elif args.policy != "wave":
            features = json.loads((Path(args.policy) / "config.json").read_text())["input_features"]
            cameras = {k.removeprefix("observation.images."): tuple(f["shape"][1:]) for k, f in features.items() if f["type"] == "VISUAL"}
        for name in cameras:
            schema["images"][name]["topic"] = camera_topic(name)
    (args.out / "schema.yaml").write_text(yaml.safe_dump(schema))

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

    arm = SimArm(calibration, args.side, 0.0 if args.scenario == "sudden-release" else SUPPORT_S, args.scene, cameras, args.seed)
    stop, dropped, trace = threading.Event(), set(), []
    sim = threading.Thread(target=simulate, args=(arm, stop, dropped, trace, cameras, not args.no_shadows), daemon=True)
    sim.start()
    jc_log = (args.out / "joint_command.log").open("w")
    joint_command = subprocess.Popen([str(node_binary), "--ros-args", "-p", f"arms:=[{args.side}]", "-p", "control_type:=0",
                                      "-p", f"motor_cmd_topic:={MOTOR_TOPIC}"], env=env, stdout=jc_log, stderr=subprocess.STDOUT)
    runner = None
    try:
        time.sleep(1.5)
        runner = subprocess.Popen(
            [sys.executable, "-u", "-m", "humanoid_robot_learning.deploy.real_arm", "--policy", args.policy, "--live", "--home",
             *([] if args.scene else ["--no-gripper"]), "--schema", str(args.out / "schema.yaml"),
             "--home-rate", str(args.home_rate), "--side", args.side,
             "--max-s", str(args.max_s), "--max-speed", str(args.max_speed), "--motor-cmd-topic", MOTOR_TOPIC,
             "--calibration", str(calibration), "--actuators", str(actuators), "--log-dir", str(args.out / "runs"), *runner_args],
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
    if args.scene:
        print(f"[REHEARSAL] {args.scene} seed {args.seed}: " + (f"SUCCESS at {arm.succeeded_at:.1f} s" if arm.succeeded_at else "task not done"))
    print(f"[REHEARSAL] {args.scenario}: runner exit {runner.returncode}; logs in {args.out}")


if __name__ == "__main__":
    main()
