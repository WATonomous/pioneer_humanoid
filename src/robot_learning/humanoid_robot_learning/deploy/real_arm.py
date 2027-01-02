"""Run a trained policy on one real pioneer_bimanual_arm_8dof arm, through joint_command.

    python3 -m humanoid_robot_learning.deploy.real_arm --policy <run>/checkpoints/last/pretrained_model          # dry run
    python3 -m humanoid_robot_learning.deploy.real_arm --policy <...>/pretrained_model --live                    # moves the arm

A dry run by default: it reads the motors and cameras, runs the policy and logs its targets, and never creates a
publisher. See README.md here for the steps before --live, and rehearse.py to try a run without the arm.

    policy action (8,)  seven joint targets (rad, URDF frame) + gripper 0..1, the dataset schema's order
      -> box, limits     within --box deg of where the policy started, and the calibrated limits
      -> speed           at most --max-speed, from joint_command's present setpoint (not from the measured pose)
      -> ArmPose         deg, on /arm/<side>/joint_targets
      -> joint_command   clamp, low-pass, speed limit, MIT watchdog -> can_node -> motors

A live run: preflight -> type `live` -> seed (publish the measured pose; joint_command's setpoint must match it) ->
ramp to home with --home -> policy -> hold. Every way out of the run, Ctrl-C and errors included, ends in hold(): going
silent would leave joint_command driving to the last target for command_timeout_sec (10 s).

Why the speed limit starts at the setpoint: at the real gains a joint hangs a few degrees below its setpoint, and that gap is
the torque holding it up. A policy's first target is near the measured pose; stepping there takes the torque away, the arm
drops, and joint_command's watchdog calls it a runaway and limps the arm (seen in rehearse.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from humanoid_robot_learning.deploy.arm_state import N_ARM, ArmState
from humanoid_robot_learning.recording.arm_pose_io import vector_to_arm_pose
from humanoid_robot_learning.recording.observation import fit_image, image_msg_to_hwc

from joint_config import arm_pose_topic, find_actuators, find_calibration  # noqa: E402  (path set by arm_state)

REPO = Path(__file__).resolve().parents[4]
NODE_NAME = "real_arm_policy_runner"
FEEDBACK_TOPIC = "/interfacing/motorFeedback"
ACTION_DIM = N_ARM + 1
START_TOL_DEG = 15.0    # the leader teleop's AGREE_TOL_DEG: the first target must be this close to the arm
MAX_GAP_DEG = 30.0      # 2x that: past the rate limiter's lag, the policy has left the arm behind
SEED_TOL_DEG = 2.0      # roundtrip.py's: joint_command's setpoint vs the measured pose before anything moves
SEED_S = 1.5
SEED_CHECK_S = 1.0      # the last part of the seed: setpoints must be there by then
# joint_command calls it a runaway when a joint moves away from its setpoint at 20 deg/s and speeding up. A joint hangs below
# its setpoint, so any downward move counts: in rehearse.py 8 deg/s passed and 10 faulted (one run each; joints overshoot). Raise it
# only once gravity feed-forward or stiffer gains are bench-tested.
MAX_SPEED_DPS = 5.0
PREFLIGHT_WAIT_S = 5.0
IMAGE_STALE_S = 0.5
LENS_TOL = 0.03         # focal length, real camera_info vs the sim camera the policy was trained on
STATUS_PERIOD_S = 1.0

PolicyFn = Callable[[dict[str, np.ndarray]], np.ndarray]


class RunLog:
    """One folder per run: meta.json and steps.csv, with the four angles whose differences show where motion is lost."""

    def __init__(self, folder: Path | None, names: list[str], meta: dict[str, Any]) -> None:
        self.folder, self._file = folder, None
        if folder is None:
            return
        folder.mkdir(parents=True)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        self._file = (folder / "steps.csv").open("w", newline="")
        self._csv = csv.writer(self._file)
        columns = [f"{kind}_{n}" for kind in ("wanted", "sent", "setpoint", "measured") for n in names]
        self._csv.writerow(["t_s", "phase", "step_ms", *columns, "gripper_wanted", "gripper_measured"])

    def step(self, t_s: float, phase: str, step_s: float, wanted, sent, setpoint, measured, grip_wanted: float, grip: float) -> None:
        if self._file is not None:
            angles = [f"{v:.3f}" for v in (*wanted, *sent, *setpoint, *measured)]
            self._csv.writerow([f"{t_s:.4f}", phase, f"{step_s * 1e3:.1f}", *angles, f"{grip_wanted:.3f}", f"{grip:.3f}"])

    def close(self, outcome: str) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            (self.folder / "outcome.txt").write_text(outcome + "\n")


class RealArmRunner:
    """read -> infer -> check -> command, once per period. `publish` is None in a dry run, so nothing here can reach the arm."""

    def __init__(self, state: ArmState, policy_fn: PolicyFn, *, fps: float, publish: Callable[[np.ndarray, float | None], None] | None,
                 images: Callable[[], dict[str, np.ndarray] | None] = dict, box_deg: float | None = None, max_speed_dps: float = MAX_SPEED_DPS,
                 start_tol_deg: float = START_TOL_DEG, max_gap_deg: float = MAX_GAP_DEG, log: RunLog | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self.state, self.policy_fn, self.period = state, policy_fn, 1.0 / fps
        self._publish, self._images = publish, images
        self.box_deg, self.max_speed, self.start_tol_deg, self.max_gap_deg = box_deg, max_speed_dps, start_tol_deg, max_gap_deg
        self.log = log or RunLog(None, state.names, {})
        self._clock, self._sleep = clock, sleep
        self._t0 = clock()
        self._last_measured: np.ndarray | None = None
        self.late_steps = 0

    # ---- a run --------------------------------------------------------------------------------------------

    def run(self, home_deg: np.ndarray | None = None, home_rate: float = 5.0, max_s: float = 30.0) -> str:
        """-> why the run ended. home_deg: ramp there (active joints, home_rate deg/s) before the policy starts."""
        snapshot = self.state.snapshot()
        if snapshot is None:  # went stale while waiting at the `live` prompt
            return self._close("refused: no fresh feedback from " + ", ".join(self.state.missing()))
        self._last_measured = snapshot[1]
        try:
            reason = None
            if self._publish is not None:
                reason = self._seed(snapshot[1])
                if reason is None and home_deg is not None:
                    reason = self._ramp(snapshot[1], home_deg, home_rate)
            reason = reason or self._policy_loop(max_s)
        except KeyboardInterrupt:
            reason = "Ctrl-C"
        except BaseException as e:
            self._close(f"{type(e).__name__}: {e}")
            self.hold(f"{type(e).__name__}: {e}")
            raise
        self._close(reason)
        self.hold(reason)
        return reason

    def _close(self, reason: str) -> str:
        self.log.close(reason)
        return reason

    def _seed(self, pose: np.ndarray) -> str | None:
        """Publish the measured pose; joint_command must take it up as its setpoint, or its calibration isn't ours."""
        print(f"[SEED] holding the measured pose for {SEED_S:g} s", flush=True)
        start = self._clock()
        while (elapsed := self._clock() - start) < SEED_S:
            reason = self._command(pose, "seed", check_driven=elapsed > SEED_CHECK_S)
            if reason:
                return reason
            self._sleep(self.period)
        off = np.abs(self.state.setpoints() - pose)
        bad = [f"{n} by {d:.1f} deg" for n, d, a in zip(self.state.names, off, self.state.active) if a and d > SEED_TOL_DEG]
        return f"joint_command's setpoint is not the measured pose (another calibration loaded? restart it): {', '.join(bad)}" if bad else None

    def _ramp(self, start: np.ndarray, goal: np.ndarray, rate: float) -> str | None:
        goal = np.where(self.state.active, np.clip(goal, self.state.lower, self.state.upper), start)
        duration = float(np.max(np.abs(goal - start))) / rate
        print(f"[HOME] ramping to home at {rate:g} deg/s: {duration:.0f} s", flush=True)
        t0 = self._clock()
        while (elapsed := self._clock() - t0) < duration + 1.0:  # 1 s to settle
            step = np.clip(goal - start, -rate * elapsed, rate * elapsed)
            reason = self._command(start + step, "home")
            if reason:
                return reason
            self._sleep(self.period)
        return None

    def _command(self, pose: np.ndarray, phase: str, check_driven: bool = True) -> str | None:
        """Publish one scripted pose (gripper left alone); -> why to stop, or None."""
        snapshot = self.state.snapshot()
        if snapshot is None:
            return "lost feedback from " + ", ".join(self.state.missing())
        state, self._last_measured = snapshot
        if check_driven and (reason := self._not_driven()):
            return reason
        self._publish(pose, None)
        self.log.step(self._clock() - self._t0, phase, 0.0, pose, pose, self.state.setpoints(), snapshot[1], math.nan, state[-1])
        return None

    def _not_driven(self) -> str | None:
        idle = [n for n, sp, a in zip(self.state.names, self.state.setpoints(), self.state.active) if a and not np.isfinite(sp)]
        return f"joint_command is not driving {', '.join(idle)} (faulted or left out: see its log)" if idle else None

    def _policy_loop(self, max_s: float) -> str:
        centre, next_status, t_start = None, 0.0, self._clock()
        last_sent = self.hold_pose() if self._publish is not None else self._last_measured
        active, names = self.state.active, self.state.names
        while (t0 := self._clock()) - t_start < max_s:
            # 1. Read: motors and cameras -> the observation the policy was trained on.
            snapshot, images = self.state.snapshot(), self._images()
            if snapshot is None or images is None:
                return "lost data: " + (", ".join(self.state.missing()) or "a camera stopped")
            obs_state, measured = snapshot
            self._last_measured = measured
            if self._publish is not None and (reason := self._not_driven()):
                return reason

            # 2. Infer.
            action = np.asarray(self.policy_fn({"observation.state": obs_state, **{f"observation.images.{k}": v for k, v in images.items()}}),
                                dtype=np.float64).reshape(-1)

            # 3. Check.
            if action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
                return f"bad action: expected {ACTION_DIM} finite values, got {action.tolist()}"
            wanted = np.degrees(action[:N_ARM])
            if centre is None:
                far = [f"{n} {w - m:+.1f} deg" for n, w, m, a in zip(names, wanted, measured, active) if a and abs(w - m) > self.start_tol_deg]
                if far:
                    return f"the first target is not where the arm is ({', '.join(far)}): start from the pose the demos start at (--home)"
                centre = measured
            sent = wanted if self.box_deg is None else np.clip(wanted, centre - self.box_deg, centre + self.box_deg)
            step = self.max_speed * self.period
            sent = np.clip(np.clip(sent, self.state.lower, self.state.upper), last_sent - step, last_sent + step)
            sent = last_sent = np.where(active, sent, measured)
            far = [f"{n} {s - m:+.1f} deg" for n, s, m in zip(names, sent, measured) if abs(s - m) > self.max_gap_deg]
            if far:
                return f"the target left the arm behind: {', '.join(far)}"

            # 4. Command.
            if self._publish is not None:
                self._publish(sent, float(action[N_ARM]) if self.state.gripper else None)

            # 5. Log and pace.
            step_s = self._clock() - t0
            self.late_steps += step_s > self.period
            self.log.step(t0 - self._t0, "policy", step_s, wanted, sent, self.state.setpoints(), measured, action[N_ARM], obs_state[-1])
            if t0 >= next_status:
                next_status = t0 + STATUS_PERIOD_S
                self._print_status(wanted, sent, measured, action[N_ARM], step_s)
            self._sleep(max(0.0, self.period - (self._clock() - t0)))
        return f"done: {max_s:g} s"

    def _print_status(self, wanted, sent, measured, grip: float, step_s: float) -> None:
        cells = "  ".join(f"{n} {s:+6.1f}/{m:+6.1f}{'*' if abs(w - s) > 0.05 else ' '}" for n, w, s, m in
                          zip(self.state.names, wanted, sent, measured))
        late = "  LATE: inference slower than the policy's rate" if step_s > self.period else ""
        print(f"[{'DRY' if self._publish is None else 'LIVE'}] sent/measured deg (* = cut by the box, limits or speed)  {cells}  grip {grip:.2f}"
              f"  step {step_s * 1e3:.0f} ms{late}", flush=True)

    # ---- stopping -----------------------------------------------------------------------------------------

    def hold_pose(self) -> np.ndarray:
        """Where joint_command's rate limiter is now, so holding adds no motion; measured where it isn't driving.
        (Holding the measured pose on a driven joint would let it sag further: it already hangs below its setpoint.)"""
        setpoint = self.state.setpoints()
        return np.where(np.isfinite(setpoint), setpoint, self._last_measured)

    def hold(self, reason: str) -> None:
        print(f"\n[STOP] {reason}", flush=True)
        if self._publish is None:
            return
        pose = self.hold_pose()
        print("[HOLD] holding the arm where it is. Support it, then Ctrl-C: joint_command keeps holding for 10 s "
              "(command_timeout_sec), then lets the arm sink.", flush=True)
        try:
            while True:
                self._publish(pose, None)
                self._sleep(self.period)
        except KeyboardInterrupt:
            pass


class RosIO:
    """The runner's topics. The publisher exists only in a live run."""

    def __init__(self, node: Any, state: ArmState, cameras: dict[str, tuple[str, int, int]], motor_cmd_topic: str, live: bool) -> None:
        from common_msgs.msg import ArmPose, MotorCmd, MotorFeedback
        from sensor_msgs.msg import CameraInfo, Image

        self.node, self.state, self.cameras, self._ArmPose = node, state, cameras, ArmPose
        self.topic = arm_pose_topic(state.side)
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[np.ndarray, float]] = {}
        self._focal: dict[str, float] = {}  # camera -> fx of the real image at the policy's width
        node.create_subscription(MotorFeedback, FEEDBACK_TOPIC, state.on_feedback, 100)
        node.create_subscription(MotorCmd, motor_cmd_topic, state.on_motor_cmd, 100)
        for name, (topic, _, _) in cameras.items():
            node.create_subscription(Image, topic, lambda msg, k=name: self._on_image(k, msg), 2)
            node.create_subscription(CameraInfo, topic.rsplit("/", 1)[0] + "/camera_info", lambda msg, k=name: self._on_info(k, msg), 2)
        self._pub = node.create_publisher(ArmPose, self.topic, 10) if live else None
        self.publish = self._publish if live else None

    def _publish(self, q_deg: np.ndarray, gripper: float | None) -> None:
        msg = vector_to_arm_pose(self._ArmPose, q_deg, is_left=self.state.side == "left", gripper=gripper, name=NODE_NAME)
        msg.header.stamp = self.node.get_clock().now().to_msg()
        self._pub.publish(msg)

    def _on_image(self, name: str, msg: Any) -> None:
        _, height, width = self.cameras[name]
        image = fit_image(image_msg_to_hwc(msg), height, width)
        with self._lock:
            self._frames[name] = (image, time.monotonic())

    def _on_info(self, name: str, msg: Any) -> None:
        _, height, width = self.cameras[name]
        self._focal[name] = msg.k[0] * max(width / msg.width, height / msg.height)  # fit_image's scale

    def images(self) -> dict[str, np.ndarray] | None:
        """Every camera's latest image, or None if one is stale."""
        now = time.monotonic()
        with self._lock:
            fresh = {k: image for k, (image, t) in self._frames.items() if now - t < IMAGE_STALE_S}
        return fresh if len(fresh) == len(self.cameras) else None

    def topic_failures(self, live: bool) -> list[str]:
        others = [i.node_name for i in self.node.get_publishers_info_by_topic(self.topic) if i.node_name != NODE_NAME]
        out = [f"{self.topic} already has a publisher ({', '.join(others)}): stop it"] if others else []
        if live and not self.node.get_subscriptions_info_by_topic(self.topic):
            out.append(f"nobody listens on {self.topic}: start joint_command with this arm active")
        return out

    def camera_failures(self) -> list[str]:
        images = self.images()
        stale = [f"camera {k}: no image on {topic}" for k, (topic, _, _) in self.cameras.items() if images is None and k not in self._frames]
        return stale or ([] if images is not None else ["a camera stopped publishing"])

    def lens_failures(self) -> list[str]:
        return [f for name, (topic, _, width) in self.cameras.items() for f in lens_failures(name, self._focal.get(name), width, topic)]


def sim_focal_px(camera: str, width: int) -> float:
    from pioneer_humanoid.arm_8dof_params import CAMERAS

    return CAMERAS[camera].focal * width / CAMERAS[camera].h_aperture


def lens_failures(camera: str, focal_px: float | None, width: int, topic: str = "") -> list[str]:
    """Why the real image doesn't show what the sim camera shows: a policy trained in sim would misjudge every distance."""
    if focal_px is None:
        return [f"camera {camera}: no camera_info next to {topic}, so its lens can't be compared with the sim's"]
    want = sim_focal_px(camera, width)
    if abs(focal_px - want) <= LENS_TOL * want:
        return []

    def fov(f: float) -> float:
        return 2 * math.degrees(math.atan(width / (2 * f)))
    return [f"camera {camera}: the real image is {fov(focal_px):.0f} deg wide (f = {focal_px:.0f} px), the sim's {fov(want):.0f} deg "
            f"(f = {want:.0f} px): recalibrate the real camera"]


class WavePolicy:
    """A stand-in for a checkpoint: every joint swings +-amplitude deg around the pose it started from, each at its own pace."""

    def __init__(self, fps: float, amplitude_deg: float = 4.0) -> None:
        self.fps, self.amplitude = fps, math.radians(amplitude_deg)
        self.reset()

    def reset(self) -> None:
        self.start, self.step = None, 0

    def __call__(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self.start is None:
            self.start = np.array(obs["observation.state"], dtype=np.float64)
        t, self.step = self.step / self.fps, self.step + 1
        action = self.start.copy()
        action[:N_ARM] += self.amplitude * np.sin(2 * math.pi * t / np.linspace(4.0, 7.0, N_ARM))
        return action


class ReplayPolicy:
    """Recorded actions played back in order, whatever the arm does (the last one is kept). An .npz with `actions` (T, 8) and
    optionally `cameras` (names) and `sizes` (height, width): images it requires but doesn't look at, to rehearse the cameras."""

    def __init__(self, path: str | Path) -> None:
        with np.load(path) as f:
            self.actions = f["actions"]
            self.cameras = {str(n): (int(h), int(w)) for n, (h, w) in zip(f["cameras"], f["sizes"])} if "cameras" in f else {}
        self.reset()

    def reset(self) -> None:
        self.step = 0

    def __call__(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        for name, size in self.cameras.items():
            if obs[f"observation.images.{name}"].shape != (*size, 3):
                raise ValueError(f"camera {name}: got {obs[f'observation.images.{name}'].shape}, expected {size}")
        action, self.step = self.actions[min(self.step, len(self.actions) - 1)], self.step + 1
        return action


def load_checkpoint(path: str, device: str, task: str | None) -> tuple[PolicyFn, dict[str, tuple[int, int]], Callable[[], None]]:
    """-> (policy_fn, {camera: (height, width)} it reads, reset) for a LeRobot checkpoint, run as sim/evaluate.py runs it."""
    import torch
    try:
        from lerobot.common.control_utils import predict_action   # lerobot >= 0.6
    except ImportError:
        from lerobot.utils.control_utils import predict_action

    from humanoid_robot_learning.sim.evaluate import load_policy, training_task

    policy, pre, post = load_policy(path, device)
    n = int(policy.config.output_features["action"].shape[0])
    if n != ACTION_DIM:
        raise SystemExit(f"the policy outputs {n} actions; one 8dof arm takes {ACTION_DIM} (7 joints + gripper)")
    task = task or training_task(path)
    if task is None:
        raise SystemExit("pass --task: the training dataset's task was not found")
    cameras = {k.removeprefix("observation.images."): tuple(ft.shape[1:]) for k, ft in policy.config.image_features.items()}

    def policy_fn(obs: dict[str, np.ndarray]) -> np.ndarray:
        return predict_action(obs, policy, torch.device(device), pre, post, use_amp=False, task=task).reshape(-1).cpu().numpy()

    return policy_fn, cameras, policy.reset


def camera_topics(schema: dict[str, Any], sizes: dict[str, tuple[int, int]]) -> dict[str, tuple[str, int, int]]:
    images = schema.get("images") or {}
    missing = [k for k in sizes if not (images.get(k) or {}).get("topic")]
    if missing:
        raise SystemExit(f"the policy reads cameras {missing}, which have no `topic` in the dataset schema (no real camera yet)")
    return {k: (images[k]["topic"], h, w) for k, (h, w) in sizes.items()}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run a policy on one real 8dof arm through joint_command: a dry run unless --live.")
    p.add_argument("--policy", required=True,
                   help="pretrained_model directory of a LeRobot checkpoint, `wave` (a small test motion) or `replay:<file.npz>`")
    p.add_argument("--live", action="store_true", help="publish to joint_command, after the preflight passes and you type `live`")
    p.add_argument("--side", choices=["left", "right"], default="left")
    p.add_argument("--home", action="store_true", help="first ramp the active joints to the home pose (where the demos start)")
    p.add_argument("--home-rate", type=float, default=5.0, help="deg/s for --home")
    p.add_argument("--box", type=float, default=5.0, help="keep targets within this many deg of where the policy starts (0 = no box)")
    p.add_argument("--max-speed", type=float, default=MAX_SPEED_DPS, help="deg/s any joint's target may move during the policy")
    p.add_argument("--max-s", type=float, default=30.0, help="policy run time, s")
    p.add_argument("--no-gripper", action="store_true", help="leave the gripper alone; the policy sees it open")
    p.add_argument("--ignore-lens", action="store_true", help="go live although a camera's lens differs from the sim's")
    p.add_argument("--task", default=None, help="task text (default: the training dataset's only task)")
    p.add_argument("--device", default="cpu", help="torch device")
    p.add_argument("--fps", type=float, default=None, help="policy rate (default: the schema's, which training used)")
    p.add_argument("--schema", default=str(REPO / "src/robot_learning/config/pioneer_8dof_dataset_schema.yaml"))
    p.add_argument("--calibration", default=None, help="arm_calibration.yaml (default: joint_command's)")
    p.add_argument("--actuators", default=None, help="arm_actuators.yaml (default: joint_command's)")
    p.add_argument("--motor-cmd-topic", default="/interfacing/motorCMD", help="where joint_command publishes MotorCmd")
    p.add_argument("--log-dir", default=str(REPO / "outputs/policy_runs"))
    args = p.parse_args(argv)
    if args.box < 0 or min(args.max_s, args.max_speed) <= 0 or not 0 < args.home_rate <= 8 or (args.fps is not None and args.fps <= 0):
        p.error("need --box >= 0, --max-s, --max-speed and --fps > 0, and 0 < --home-rate <= 8")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    from humanoid_robot_learning.recording.schema import load_yaml
    from pioneer_humanoid.arm_8dof_params import ARM_JOINT_SUFFIXES, DEFAULT_JOINT_POS

    schema = load_yaml(Path(args.schema))
    fps = args.fps or float(schema["fps"])
    if args.policy == "wave":
        policy_fn = WavePolicy(fps)
        sizes, reset = {}, policy_fn.reset
    elif args.policy.startswith("replay:"):
        policy_fn = ReplayPolicy(args.policy.removeprefix("replay:"))
        sizes, reset = policy_fn.cameras, policy_fn.reset
    else:
        policy_fn, sizes, reset = load_checkpoint(args.policy, args.device, args.task)
    cameras = camera_topics(schema, sizes)
    calibration, actuators = find_calibration(args.calibration), find_actuators(args.actuators)
    if actuators is None:
        raise SystemExit("could not find arm_actuators.yaml: pass --actuators")
    state = ArmState(calibration, actuators, args.side, use_gripper=not args.no_gripper)
    home = np.degrees([DEFAULT_JOINT_POS[f"{args.side}_{j}"] for j in ARM_JOINT_SUFFIXES])
    print(f"{args.side} arm, {'LIVE once you confirm' if args.live else 'DRY RUN (publishes nothing)'}; policy {args.policy} at {fps:g} Hz, "
          f"cameras {list(cameras) or 'none'}\ncalibration {calibration}\nactive joints: "
          f"{', '.join(n for n, a in zip(state.names, state.active) if a) or 'none'}", flush=True)
    failures = state.config_failures(args.live)
    if failures:
        raise SystemExit("[PREFLIGHT] not starting:\n  " + "\n  ".join(failures))

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.node import Node
    from rclpy.signals import SignalHandlerOptions

    # rclpy's own SIGINT handler shuts the context down, and then hold() could not publish.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node(NODE_NAME)
    io = RosIO(node, state, cameras, args.motor_cmd_topic, args.live)

    def spin() -> None:
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass
    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        deadline = time.monotonic() + PREFLIGHT_WAIT_S
        while time.monotonic() < deadline and (state.snapshot() is None or io.camera_failures() or io.topic_failures(args.live)
                                               or any("no camera_info" in f for f in io.lens_failures())):
            time.sleep(0.1)
        snapshot, images = state.snapshot(), io.images()
        failures = [f"no feedback from {m}" for m in state.missing()] + io.topic_failures(args.live) + io.camera_failures()
        if snapshot is not None:
            failures += state.limit_failures(snapshot[1])
        lens = io.lens_failures() if images is not None else []
        for f in lens:
            print(f"[WARNING] {f}", flush=True)
        if args.live and not args.ignore_lens:
            failures += lens
        if failures or snapshot is None or images is None:
            raise SystemExit("[PREFLIGHT] not starting:\n  " + "\n  ".join(failures or ["feedback or a camera dropped out"]))

        # The first inference loads and compiles things: have it over with before the arm depends on it.
        obs = {"observation.state": snapshot[0], **{f"observation.images.{k}": v for k, v in images.items()}}
        policy_fn(obs)
        reset()

        print("measured deg: " + "  ".join(f"{n} {q:+.1f}" for n, q in zip(state.names, snapshot[1])), flush=True)
        if args.live and input("\nPreflight passed. Arm supported, nothing in its reach, hand on the 48 V E-STOP.\n"
                               "Type `live` to start (anything else quits): ").strip() != "live":
            return
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        folder = Path(args.log_dir) / time.strftime(f"%Y%m%d-%H%M%S_{args.side}_{'live' if args.live else 'dry'}")
        log = RunLog(folder, state.names, dict(vars(args), fps=fps, commit=commit, calibration=calibration, actuators=actuators,
                                               active=[n for n, a in zip(state.names, state.active) if a], home_deg=home.tolist(),
                                               calibration_yaml=calibration.read_text(), actuators_yaml=actuators.read_text()))
        runner = RealArmRunner(state, policy_fn, fps=fps, publish=io.publish, images=io.images, box_deg=args.box or None,
                               max_speed_dps=args.max_speed, log=log)
        runner.run(home if args.home else None, args.home_rate, args.max_s)
        print(f"log: {folder}  ({runner.late_steps} late steps)", flush=True)
    finally:
        rclpy.try_shutdown()
        spinner.join(timeout=2.0)


if __name__ == "__main__":
    main()
