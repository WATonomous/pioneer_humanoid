"""Train or evaluate a camera-conditioned TD3 residual for frozen π₀.₅ in MuJoCo."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import mujoco
import numpy as np
import torch
from eval_rubiks_pi05 import (
    CONTROL_STEPS,
    FPS,
    LIFT_MIN,
    SCENE,
    SUITES,
    CubeMetrics,
    SceneEnv,
    load_policy_config,
    predict_targets,
    reset_scene,
    rollout,
    summarize,
)
from eval_rubiks_retarget import RetargetedTrajectory, load_policy, predict_action_chunk
from humanoid_mujoco_scenes.rubiks_cube.scene import REST_Z, cube_height
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from torch import nn
from torch.nn import functional as F
from train_rubiks_camera_pose import (
    EGO_SIZE,
    REFERENCE_STEPS,
    design_matrix,
    ego_frame,
    image_features,
)

# Use the archive's placement duration: its floating-point hold counter required 11 frames.
HOLD_FRAMES = 11
DEFAULT_POSE_MODEL = Path(__file__).resolve().parents[2] / "models/rubiks_camera_pose/ego-pose.npz"


@dataclass
class Transition:
    observation: np.ndarray
    action: np.ndarray
    reward: float
    next_observation: np.ndarray
    terminal: bool


def residual_observation(state, pose, targets, step, steps):
    # Centre the start position on the workcell and scale a 5 cm offset to one.
    return np.concatenate((state, (pose[:2] - [0.45, 0.29]) * 20, [pose[2], step / steps],
                           targets.ravel())).astype(np.float32)


def actor_network(action_size):
    actor = nn.Sequential(nn.Linear(11 + action_size, 256), nn.LayerNorm(256), nn.SiLU(),
                          nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, action_size), nn.Tanh())
    nn.init.zeros_(actor[-2].weight)
    nn.init.zeros_(actor[-2].bias)
    return actor


def critic_network(action_size):
    return nn.Sequential(nn.Linear(11 + 2 * action_size, 256), nn.LayerNorm(256), nn.SiLU(),
                         nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1))


class TD3:
    def __init__(self, action_size, device):
        self.device = device
        self.actor = actor_network(action_size).to(device)
        self.critics = nn.ModuleList([critic_network(action_size) for _ in range(2)]).to(device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.AdamW(self.critics.parameters(), lr=3e-4)
        self.updates = 0

    def sample(self, replay, count, rng):
        return [replay[index] for index in rng.integers(len(replay), size=count)]

    def pretrain(self, demos, updates, rng):
        for _ in range(updates):
            rows = self.sample(demos, 128, rng)
            obs = self.tensor([row.observation for row in rows])
            actions = self.tensor([row.action for row in rows])
            self.actor_optimizer.zero_grad(set_to_none=True)
            F.mse_loss(self.actor(obs), actions).backward()
            self.actor_optimizer.step()
        self.target_actor.load_state_dict(self.actor.state_dict())

    def tensor(self, values):
        return torch.as_tensor(np.asarray(values, dtype=np.float32), device=self.device)

    def update(self, replay, demos, rng):
        demo_count = 64 if demos else 0
        rows = self.sample(replay, 128 - demo_count, rng)
        if demos:
            rows += self.sample(demos, demo_count, rng)
        obs = self.tensor([row.observation for row in rows])
        actions = self.tensor([row.action for row in rows])
        rewards = self.tensor([row.reward for row in rows]).unsqueeze(1)
        next_obs = self.tensor([row.next_observation for row in rows])
        terminals = self.tensor([row.terminal for row in rows]).unsqueeze(1)
        with torch.no_grad():
            noise = (torch.randn_like(actions) * 0.15).clamp(-0.3, 0.3)
            next_action = (self.target_actor(next_obs) + noise).clamp(-1, 1)
            next_input = torch.cat((next_obs, next_action), dim=1)
            target = rewards + 0.98 * (1 - terminals) * torch.minimum(
                self.target_critics[0](next_input), self.target_critics[1](next_input))
        data = torch.cat((obs, actions), dim=1)
        loss = sum(F.mse_loss(critic(data), target) for critic in self.critics)
        self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.critic_optimizer.step()
        self.updates += 1
        if self.updates % 2 == 0:
            self.critics.requires_grad_(False)
            proposed = self.actor(obs)
            value = self.critics[0](torch.cat((obs, proposed), dim=1))
            actor_loss = -0.2 * value.mean() / value.detach().abs().mean().clamp_min(1.0)
            actor_loss = actor_loss + 0.02 * proposed.square().mean()
            if demo_count:
                actor_loss = actor_loss + F.mse_loss(proposed[-demo_count:], actions[-demo_count:])
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            self.actor_optimizer.step()
            self.critics.requires_grad_(True)
            with torch.no_grad():
                for target_net, online in ((self.target_actor, self.actor), (self.target_critics, self.critics)):
                    for target_parameter, parameter in zip(target_net.parameters(), online.parameters()):
                        target_parameter.lerp_(parameter, 0.005)
        return float(loss.detach())


def camera_estimator(path):
    with np.load(path) as model:
        center, scale, weights = model["center"], model["scale"], model["weights"]
        quadratic = bool(model["quadratic"].item())

    def estimate(env):
        features = (image_features(ego_frame(env)) - center) / scale
        return (design_matrix(features[None, :], quadratic) @ weights)[0]

    return estimate


@torch.inference_mode()
def teacher_reference(env, checkpoint, device):
    policy, pre, post = load_policy(str(checkpoint), str(device))
    config = policy.config
    if config.type != "act" or config.temporal_ensemble_coeff is not None or config.n_action_steps != REFERENCE_STEPS:
        raise ValueError("The teacher must use the benchmark's 100-action ACT configuration")
    cameras = {name.removeprefix("observation.images."): tuple(feature.shape[1:])
               for name, feature in config.image_features.items()}
    reference_env = SceneEnv(SCENE, cameras)
    try:
        reference_env.reset(0)
        policy.reset()
        targets = predict_action_chunk(reference_env, policy, pre, post, device)
    finally:
        reference_env.close()
    env.reset(0)
    return RetargetedTrajectory(env, targets)


class Experiment:
    def __init__(self, args, config, env, estimate):
        self.args, self.env, self.estimate = args, env, estimate
        self.device = torch.device(args.device)
        config.device = args.device
        self.policy = PI05Policy.from_pretrained(args.policy, config=config).eval().requires_grad_(False)
        self.pre, self.post = make_pre_post_processors(
            config, pretrained_path=args.policy, preprocessor_overrides={"device_processor": {"device": args.device}})
        self.metrics = CubeMetrics(env)
        self.steps = FPS * args.max_seconds
        self.action_size = 7 * args.action_steps
        self.limits = np.array([args.joint_limit] * 6 + [args.gripper_limit], dtype=np.float32)
        self.lower = np.r_[env.arm_lo, 0.]
        self.upper = np.r_[env.arm_hi, 1.]

    def residual(self, actor, obs):
        device = next(actor.parameters()).device
        return actor(torch.from_numpy(obs).to(device)).cpu().numpy()

    @torch.inference_mode()
    def collect(self, actor, seed, scale, policy_seed, rng, teacher=None):
        """Collect replay at the same chunk boundaries used during evaluation."""
        reset_scene(self.env, seed, scale)
        pose = self.estimate(self.env)
        self.policy.reset()
        generator = torch.Generator(device=self.device).manual_seed(policy_seed)
        best_distance, contact_seen = self.metrics.measure()
        best_lift, stable = 0., 0
        running_reward, saturated, commands = 0., 0, 0
        if teacher is not None:
            camera_pose = np.r_[pose[:2], REST_Z]
            teacher_commands = teacher.actions_for_pose(camera_pose, pose[2], self.env.data.qpos[self.env.arm_qpos])
        history = []
        for start in range(0, self.steps, self.args.action_steps):
            observation = self.env.observe()
            targets = predict_targets(self.policy, self.pre, self.post, observation, self.device,
                                      generator, self.args.action_steps)
            state = residual_observation(observation["observation.state"], pose, targets, start, self.steps)
            if teacher is not None:
                expert = np.asarray(list(islice(teacher_commands, self.args.action_steps)))
                delta = (expert - targets) / self.limits
                saturated += int(np.count_nonzero(np.abs(delta) > 1))
                commands += delta.size
            else:
                prediction = self.residual(actor, state).reshape(targets.shape)
                # Correlated noise across frames lets exploration move the gripper coherently.
                noise = rng.normal(0, self.args.exploration, size=(1, 7))
                delta = prediction + noise
            action = np.clip(delta, -1, 1).astype(np.float32)
            reward = 0.
            prefix = np.clip(targets + action * self.limits, self.lower, self.upper)
            for target in prefix[:self.steps - start]:
                self.env.step(target, CONTROL_STEPS)
                distance, contact = self.metrics.measure()
                approach = min(best_distance, distance)
                reward += 0.4 * (min(best_distance, 0.20) - min(approach, 0.20)) / 0.20
                best_distance = approach
                reward += 0.45 * (contact and not contact_seen)
                contact_seen |= contact
                if contact_seen and best_lift < 1:
                    lift = min(max(float(cube_height(self.env.model, self.env.data)) / LIFT_MIN, best_lift), 1.)
                    reward += lift - best_lift
                    best_lift = lift
                stable = stable + 1 if self.env.success(self.env.model, self.env.data) else 0
                if stable >= HOLD_FRAMES:
                    reward += 5. * (best_lift >= 1)
                    break
            running_reward += reward
            history.append((state, action.ravel(), reward))
            if stable >= HOLD_FRAMES:
                break
        transitions = []
        for index, (state, action, reward) in enumerate(history):
            terminal = index + 1 == len(history)
            next_state = np.zeros_like(state) if terminal else history[index + 1][0]
            transitions.append(Transition(state, action, reward, next_state, terminal))
        return transitions, {
            "success": stable >= HOLD_FRAMES, "return": round(running_reward, 4), "contact": bool(contact_seen),
            "lift": bool(self.env.data.userdata[0] >= LIFT_MIN), "grasp_lift": best_lift >= 1,
            "teacher_saturation": saturated / commands if commands else None,
        }

    def evaluate(self, actor, suite, label, trial_log):
        reports = {}
        for name, (scale, seeds) in SUITES[suite].items():
            rows = []
            for layout in seeds:
                offsets = reset_scene(self.env, layout, scale)
                pose = self.estimate(self.env) if actor is not None else None

                def correct(targets, obs, step, pose=pose):
                    state = residual_observation(obs["observation.state"], pose, targets, step, self.steps)
                    return targets + self.residual(actor, state).reshape(targets.shape) * self.limits

                row = rollout(self.env, self.policy, self.pre, self.post, self.metrics, device=self.device, seed=0,
                              action_steps=self.args.action_steps, steps=self.steps, hold_steps=HOLD_FRAMES,
                              correct_targets=correct if actor is not None else None)
                row.update(checkpoint=label, range=name, layout_seed=layout, policy_seed=0,
                           action_steps=self.args.action_steps, **offsets)
                print(json.dumps(row), file=trial_log, flush=True)
                rows.append(row)
            reports[name] = summarize(rows, len(seeds))
        print(json.dumps({"checkpoint": label, "suite": suite, "evaluation": reports}), flush=True)
        return reports


def score(report):
    successes = sum(item["successes"] for item in report.values())
    return report.get("wide_range", {}).get("successes", 0), successes


def write_report(output, report):
    destination = output / "summary.json"
    pending = destination.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n")
    pending.replace(destination)


def train(experiment, args, report, trial_log):
    rng = np.random.default_rng(args.seed)
    trainer = TD3(experiment.action_size, experiment.device)
    demos, replay = [], []
    best = (-1, -1)

    def evaluate(name, actor):
        nonlocal best
        result = experiment.evaluate(actor, args.suite, name, trial_log)
        report["evaluation"][name] = result
        if actor is not None:
            if name == "teacher_bc":
                save_actor(args.output / "teacher_bc.pt", actor, args)
            elif score(result) > best:
                best = score(result)
                report["selected"] = name
                save_actor(args.output / "best.pt", actor, args)
        write_report(args.output, report)

    evaluate("frozen", None)
    with (args.output / "training.jsonl").open("w") as training_log:
        if args.teacher:
            teacher = teacher_reference(experiment.env, args.teacher, experiment.device)
            for index in range(args.teacher_episodes):
                seed = 61000 + index
                transitions, metrics = experiment.collect(trainer.actor, seed, 1 if index % 4 == 0 else 3,
                                                          int(rng.integers(2**31)), rng, teacher=teacher)
                print(json.dumps({"phase": "teacher", "seed": seed, **metrics}), file=training_log, flush=True)
                if metrics["success"] and metrics["grasp_lift"]:
                    demos.extend(transitions)
                else:
                    replay.extend(transitions)
            report["teacher_transitions"] = len(demos)
            if demos:
                trainer.pretrain(demos, args.bc_updates, rng)
                evaluate("teacher_bc", trainer.actor)
        for episode in range(1, args.episodes + 1):
            # Keep collection disjoint from the camera fit, development and test layouts.
            seed = int(rng.integers(100_000, 2**31))
            scale = 1 if episode % 4 == 0 else 3
            transitions, metrics = experiment.collect(trainer.actor, seed, scale, int(rng.integers(2**31)), rng)
            replay.extend(transitions)
            losses = [trainer.update(replay, demos, rng) for _ in range(len(transitions) * args.updates_per_step)]
            row = {"phase": "td3", "episode": episode, "seed": seed, "scale": scale,
                   "critic_loss": round(float(np.mean(losses)), 4), **metrics}
            print(json.dumps(row), file=training_log, flush=True)
            if episode % args.eval_every == 0 or episode == args.episodes:
                evaluate(f"td3-{episode}", trainer.actor)


def save_actor(path, actor, args):
    pending = path.with_suffix(".tmp")
    torch.save({"actor": actor.state_dict(), "action_steps": args.action_steps, "max_seconds": args.max_seconds,
                "joint_limit": args.joint_limit, "gripper_limit": args.gripper_limit}, pending)
    pending.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose-model", type=Path, default=DEFAULT_POSE_MODEL)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=8)
    parser.add_argument("--suite", choices=SUITES, default="development")
    parser.add_argument("--joint-limit", type=float, default=0.55)
    parser.add_argument("--gripper-limit", type=float, default=1.)
    parser.add_argument("--teacher", type=Path, help="Optional camera-guided ACT checkpoint for offline replay")
    parser.add_argument("--teacher-episodes", type=int, default=48)
    parser.add_argument("--bc-updates", type=int, default=900)
    parser.add_argument("--episodes", type=int, default=96, help="Number of online training episodes")
    parser.add_argument("--updates-per-step", type=int, default=4, help="TD3 updates per collected action chunk")
    parser.add_argument("--eval-every", type=int, default=48)
    parser.add_argument("--exploration", type=float, default=0.16)
    parser.add_argument("--seed", type=int, default=90210)
    parser.add_argument("--adapted", type=Path, help="Evaluate a saved residual without further training")
    args = parser.parse_args()
    if args.adapted:
        checkpoint = torch.load(args.adapted, map_location="cpu", weights_only=True)
        for name in ("action_steps", "max_seconds", "joint_limit", "gripper_limit"):
            setattr(args, name, checkpoint[name])
    elif args.suite == "test":
        parser.error("Select the residual on development before using --adapted with --suite test.")
    positive = (args.joint_limit, args.gripper_limit, args.exploration, args.max_seconds, args.episodes,
                args.updates_per_step, args.eval_every, args.bc_updates)
    if any(not np.isfinite(value) or value <= 0 for value in positive) or not 1 <= args.teacher_episodes <= 39000:
        parser.error("Training sizes, limits and exploration must be positive. Use 1–39000 teacher episodes.")
    config, cameras = load_policy_config(args.policy)
    if not 1 <= args.action_steps <= config.chunk_size:
        parser.error("--action-steps must fit within the base checkpoint chunk.")
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"policy": str(args.policy.resolve()), "pose_model": str(args.pose_model.resolve()),
              "teacher": str(args.teacher.resolve()) if args.teacher else None, "suite": args.suite,
              "hold_frames": HOLD_FRAMES, "fps": FPS, "action_steps": args.action_steps,
              "max_seconds": args.max_seconds, "joint_limit": args.joint_limit, "gripper_limit": args.gripper_limit,
              "seed": args.seed, "evaluation": {}}
    env = SceneEnv(SCENE, cameras)
    try:
        if EGO_SIZE not in env.renderers:
            # A checkpoint may consume lower resolution frames than the pose estimator.
            env.renderers[EGO_SIZE] = mujoco.Renderer(env.model, *EGO_SIZE)
        experiment = Experiment(args, config, env, camera_estimator(args.pose_model))
        with (args.output / "trials.jsonl").open("w") as trial_log:
            if args.adapted:
                actor = actor_network(experiment.action_size).to(experiment.device).eval()
                actor.load_state_dict(checkpoint["actor"])
                report["adapted"] = str(args.adapted.resolve())
                report["evaluation"]["adapted"] = experiment.evaluate(actor, args.suite, "adapted", trial_log)
                write_report(args.output, report)
            else:
                train(experiment, args, report, trial_log)
    finally:
        env.close()


if __name__ == "__main__":
    main()
