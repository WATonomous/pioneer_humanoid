"""Success rate of a Pioneer LeRobot policy checkpoint on a MuJoCo scene.

    python -m humanoid_robot_learning.sim.evaluate --scene peg_insert --policy <run>/checkpoints/last/pretrained_model

Works for any scene that registers ``success`` or a multi-step ``progress``. Episode ``i`` lays the scene out with
``reset`` seeded by ``--seed + i``, as the synthetic demos are, so pick seeds the training data did not use. The arm is
driven like the recorded teleop: state is the arm joints plus gripper closure, the action the joint targets plus the
gripper command, held for one frame (1 / ``--fps``); cameras are rendered at the size the policy was trained on.
The policy's sampling noise is seeded from the same seed (``SeededNoise``): rerunning an episode draws the same noise,
so two runs of the same layouts (another checkpoint, inference setting or runtime) can be compared episode by episode.

Each selected arm uses seven joints plus gripper, in pioneer_8dof_dataset_schema.yaml order.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from humanoid_robot_learning.recording.schema import ARM_SETS

# leader_mapping.py: the teleop's control period (scene step hooks run at this rate).
CONTROL_DT = 0.01
HOLD_S = 0.4    # success must last this long (a peg that drops in and bounces out is not inserted)
ACTION_DIM = 8  # per arm: seven joint targets and one gripper command


class SceneEnv:
    def __init__(self, scene: str, cameras: dict[str, tuple[int, int]], *, arms: str = "left"):
        from humanoid_mujoco_scenes import make_model, scene_progress, scene_reset, scene_step, scene_success
        from pioneer_humanoid import arm_8dof_params as arm
        from pioneer_humanoid.mujoco_bimanual_arm_8dof import set_home

        self.set_home = set_home
        self.sides = ARM_SETS[arms]
        arm_joints = [joint for side in self.sides for joint in getattr(arm, f"{side.upper()}_ARM_JOINTS")]
        grippers = [joint for side in self.sides for joint in getattr(arm, f"{side.upper()}_GRIPPER_JOINTS")]
        self.n_arm = len(arm_joints)
        self.action_dim = len(self.sides) * ACTION_DIM

        self.success = scene_success(scene)
        if self.success is None:
            raise SystemExit(f"scene {scene!r} registers neither success nor progress: nothing to evaluate")
        self.randomise, self.hook, self.progress = scene_reset(scene), scene_step(scene), scene_progress(scene)
        self.model = model = make_model(scene, cameras=cameras)
        self.data = mujoco.MjData(model)
        self.arm_acts = [model.actuator(j).id for j in arm_joints]
        self.arm_qpos = [model.joint(j).qposadr[0] for j in arm_joints]
        self.arm_lo, self.arm_hi = model.jnt_range[[model.joint(j).id for j in arm_joints]].T
        self.grip_acts = [model.actuator(j).id for j in grippers]
        self.grip_qpos = [model.joint(j).qposadr[0] for j in grippers]
        self.grip_open = np.array([getattr(arm, f"{side.upper()}_GRIPPER_OPEN")[j] for side, j in zip(self.sides, grippers)])
        self.grip_closed = np.array([getattr(arm, f"{side.upper()}_GRIPPER_CLOSED")[j] for side, j in zip(self.sides, grippers)])
        self.substeps = max(1, round(CONTROL_DT / model.opt.timestep))
        self.cameras = cameras
        self.renderers = {size: mujoco.Renderer(model, *size) for size in set(cameras.values())}

    def reset(self, seed: int) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.set_home(self.model, self.data)
        if self.randomise is not None:
            self.randomise(self.model, self.data, np.random.default_rng([seed, 0]))
        mujoco.mj_forward(self.model, self.data)

    def state(self) -> np.ndarray:
        closure = (self.data.qpos[self.grip_qpos] - self.grip_open) / (self.grip_closed - self.grip_open)
        positions = self.data.qpos[self.arm_qpos].reshape(-1, ACTION_DIM - 1)
        return np.column_stack((positions, np.clip(closure, 0.0, 1.0))).ravel().astype(np.float32)

    def observe(self) -> dict[str, np.ndarray]:
        obs = {"observation.state": self.state()}
        for name, size in self.cameras.items():
            self.renderers[size].update_scene(self.data, name)
            obs[f"observation.images.{name}"] = self.renderers[size].render()
        return obs

    def step(self, action: np.ndarray, control_steps: int) -> None:
        if np.shape(action) != (self.action_dim,):
            raise ValueError(f"expected {self.action_dim} action values ({ACTION_DIM} per arm), got shape {np.shape(action)}")
        per_arm = np.asarray(action).reshape(-1, ACTION_DIM)
        self.data.ctrl[self.arm_acts] = np.clip(per_arm[:, :-1].ravel(), self.arm_lo, self.arm_hi)
        self.data.ctrl[self.grip_acts] = self.grip_open + np.clip(per_arm[:, -1], 0.0, 1.0) * (self.grip_closed - self.grip_open)
        for _ in range(control_steps):
            if self.hook is not None:
                self.hook(self.model, self.data)
            mujoco.mj_step(self.model, self.data, nstep=self.substeps)

    def instruction(self) -> str | None:
        return self.progress(self.model, self.data)[2] if self.progress is not None else None

    def close(self) -> None:
        for renderer in self.renderers.values():
            renderer.close()


def load_policy(path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    from humanoid_robot_learning.policies import register

    register()
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}})
    return policy, anchored(policy, pre), post


def anchored(policy, pre):
    """Keep a relative-action policy's actions relative to the state its chunk was predicted from.

    The preprocessor stores the current state as the anchor that the postprocessor adds back to
    relative actions. Run every step, it would re-anchor actions still queued from an older chunk.
    LeRobot >= 0.7 holds the anchor itself once bound to the policy's action queue. LeRobot 0.5.1-0.6.1
    (pi0 / pi0.5) has no binding: preprocess only when the queue is empty and the policy reads the
    observation, and reuse that batch while queued actions are popped. Other policies are unchanged.
    """
    try:   # lerobot >= 0.7
        from lerobot.processor.relative_action_processor import bind_relative_anchor
    except ImportError:
        pass
    else:
        bind_relative_anchor(policy, pre)
        return pre
    if not getattr(policy.config, "use_relative_actions", False) or not hasattr(policy, "_action_queue"):
        return pre   # lerobot < 0.5.1 has no relative actions
    batch = None

    def hold(observation):
        nonlocal batch
        if batch is None or len(policy._action_queue) == 0:
            batch = pre(observation)
        return batch
    return hold


class SeededNoise:
    """The policy, with its sampling noise drawn from the episode's seed: a rerun of an episode draws the same noise.

    Every policy: torch's generators are reseeded at each episode (Pioneer-1 and others draw their own noise).
    pi0 / pi0.5 / SmolVLA-style policies (``select_action`` takes ``noise``, a ``chunk_size`` x ``max_action_dim``
    sample) are also handed each chunk's starting noise, drawn on the CPU in float32, so runs that compute the network
    differently (another dtype, kernel or runtime) still start every chunk from the same draw.

    Reruns come out close, not bit-identical: the EGL renderer flips a few pixels by one level between renders of the
    same scene, and GPU kernels can round differently between processes. A closed-loop episode amplifies both, so
    success times can differ by a second or two while outcomes mostly agree.
    """

    def __init__(self, policy):
        import inspect

        self.policy, self.rng = policy, None
        cfg = policy.config
        takes_noise = "noise" in inspect.signature(policy.select_action).parameters
        self.shape = ((1, cfg.chunk_size, cfg.max_action_dim)
                      if takes_noise and hasattr(cfg, "chunk_size") and hasattr(cfg, "max_action_dim") else None)

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def reset(self, seed: int) -> None:
        import torch

        self.policy.reset()
        self.rng = np.random.default_rng([seed, 2])   # [seed, 0]: the layout; [seed, 1]: the synthetic operator
        torch.manual_seed(int(self.rng.integers(2**63)))

    def select_action(self, batch: dict):
        import torch

        if self.shape is None or _queued_actions(self.policy) > 0:
            return self.policy.select_action(batch)
        noise = torch.from_numpy(self.rng.standard_normal(self.shape, dtype=np.float32))
        return self.policy.select_action(batch, noise=noise.to(batch["observation.state"].device))


def _queued_actions(policy) -> int:
    count = getattr(policy, "count_queued_actions", None)   # lerobot >= 0.7; earlier pi0 / pi0.5 keep _action_queue
    return count() if count is not None else len(policy._action_queue)


def predict_scene_action(scene, policy, device, pre, post, *, task=None, observation=None):
    """Run inference while rendering π0.5's cameras only when they will be read."""
    import torch

    cfg = policy.config
    queued_without_images = (
        observation is None
        and cfg.type == "pi05"
        and not getattr(cfg, "use_visual_memory", False)
        and not getattr(getattr(cfg, "rtc_config", None), "enabled", False)
        and _queued_actions(policy) > 0
    )
    if queued_without_images:
        if not getattr(cfg, "use_proprioceptive_memory", False):
            with torch.inference_mode():
                return post(policy.select_action({}))
        # State memory still needs to see every control frame, including those inside a chunk.
        observation = {"observation.state": scene.state()}

    try:
        from lerobot.common.control_utils import predict_action
    except ImportError:
        from lerobot.utils.control_utils import predict_action

    obs = scene.observe() if observation is None else observation
    return predict_action(obs, policy, device, pre, post, use_amp=False, task=task)


def training_task(path: str) -> str | None:
    """The task text of the policy's training dataset, if it has exactly one."""
    import pandas as pd

    config = Path(path) / "train_config.json"
    root = json.loads(config.read_text())["dataset"].get("root") if config.exists() else None
    tasks = Path(root or "") / "meta" / "tasks.parquet"
    if not root or not tasks.exists():
        return None
    names = list(pd.read_parquet(tasks).index)
    return names[0] if len(names) == 1 else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a success rate k / n."""
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def main() -> None:
    import torch

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scene", required=True)
    p.add_argument("--arms", choices=ARM_SETS, default="left")
    p.add_argument("--policy", required=True, help="pretrained_model directory of a LeRobot checkpoint")
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--seed", type=int, default=1000, help="layout seed of the first episode")
    p.add_argument("--max_s", type=float, default=40.0, help="time limit per episode (sim seconds)")
    p.add_argument("--fps", type=int, default=25, help="the training dataset's frame rate")
    p.add_argument("--task", default=None, help="task text (default: the scene's step instruction, else the training dataset's task)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--video_dir", default=None, help="write an mp4 per episode (cameras side by side)")
    p.add_argument("--render_every_step", action="store_true", help="Render and preprocess all camera frames at every step")
    args = p.parse_args()

    if args.fps <= 0:
        p.error("--fps must be positive")
    control_steps = round(1 / (args.fps * CONTROL_DT))
    if abs(control_steps * args.fps * CONTROL_DT - 1) > 1e-9:
        p.error(f"--fps {args.fps} must divide {1 / CONTROL_DT:g} Hz")
    hold_steps = math.ceil(HOLD_S * args.fps)
    device = torch.device(args.device)
    policy, pre, post = load_policy(args.policy, args.device)
    cameras = {key.removeprefix("observation.images."): tuple(ft.shape[1:]) for key, ft in policy.config.image_features.items()}
    action_dim = int(policy.config.output_features["action"].shape[0])
    expected_dim = len(ARM_SETS[args.arms]) * ACTION_DIM
    if action_dim != expected_dim:
        p.error(f"the policy outputs {action_dim} actions, but --arms {args.arms} takes {expected_dim}")
    env = SceneEnv(args.scene, cameras, arms=args.arms)
    task = args.task or training_task(args.policy)
    if task is None and env.progress is None:
        p.error("pass --task: the scene has no step instructions and the training dataset's task was not found")
    policy = SeededNoise(policy)
    print(f"[EVAL] policy noise seeded per episode ({'each chunk starts from given noise' if policy.shape else 'torch generators reseeded'})",
          flush=True)

    successes = 0
    for i in range(args.episodes):
        seed = args.seed + i
        env.reset(seed)
        policy.reset(seed)
        frames, held_steps, ok = [], 0, False
        for _ in range(int(args.max_s * args.fps)):
            obs = env.observe() if args.video_dir or args.render_every_step else None
            if args.video_dir:
                frames.append(np.concatenate([obs[f"observation.images.{c}"] for c in cameras], axis=1))
            action = predict_scene_action(env, policy, device, pre, post, task=env.instruction() or task,
                                          observation=obs)
            env.step(action.reshape(-1).cpu().numpy(), control_steps)
            held_steps = held_steps + 1 if env.success(env.model, env.data) else 0
            if held_steps >= hold_steps:
                ok = True
                break
        successes += ok
        print(f"[EVAL] seed {seed}: {'success' if ok else 'fail'} at {env.data.time:.1f} s ({successes}/{i + 1})", flush=True)
        if args.video_dir:
            import imageio

            Path(args.video_dir).mkdir(parents=True, exist_ok=True)
            imageio.mimwrite(Path(args.video_dir) / f"{args.scene}_seed{seed}_{'success' if ok else 'fail'}.mp4", frames, fps=args.fps)
    env.close()
    lo, hi = wilson(successes, args.episodes)
    print(f"[EVAL] {args.scene}: success {successes}/{args.episodes} = {successes / args.episodes:.0%} (95% CI {lo:.0%}-{hi:.0%})")


if __name__ == "__main__":
    main()
