"""Fine-tune a LeRobot π₀.₅ action expert with hybrid Flow-SDE and PPO in MuJoCo."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil

import numpy as np
import torch
from humanoid_mujoco_scenes.rubiks_cube.scene import cube_height
from torch import nn
from torch.nn import functional as F

from eval_rubiks_pi05 import (
    CONTROL_STEPS,
    FPS,
    HOLD_S,
    LIFT_MIN,
    SCENE,
    TASK,
    CubeMetrics,
    SceneEnv,
    load_policy_config,
    reset_scene,
)
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, make_att_2d_masks
from lerobot.policies.utils import prepare_observation_for_inference
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


@dataclass
class Transition:
    observation: dict[str, torch.Tensor]
    denoise_index: int
    before: torch.Tensor
    after: torch.Tensor
    remaining: float
    old_log_prob: float
    value: float
    reward: float = 0.0
    terminal: bool = False


def flow_sde_parameters(x, velocity, index, steps, noise_level):
    """Euler-Maruyama step of πRL Eq. 9 in LeRobot's decreasing-time convention."""
    dt = 1.0 / steps
    time = 1.0 - index * dt
    # Evaluate the singular diffusion schedule one step inward at the initial endpoint.
    schedule_time = 1.0 - dt if index == 0 else time
    sigma_squared = noise_level**2 * schedule_time / (1.0 - schedule_time)
    # πRL integrates from noise to data. LeRobot predicts the opposite velocity.
    mean = x - dt * velocity + dt * sigma_squared / (2.0 * time) * (x - (1.0 - time) * velocity)
    return mean, math.sqrt(dt * sigma_squared)


def log_probability(sample, mean, std):
    # The selected transition samples the full latent that later ODE steps condition on.
    return (-0.5 * ((sample - mean) / std).square() - math.log(std * math.sqrt(2.0 * math.pi))).sum()


class FlowPPO(nn.Module):
    def __init__(self, policy, noise_level):
        super().__init__()
        self.policy = policy
        self.steps = policy.config.num_inference_steps
        self.noise_level = noise_level
        vlm = self.model.paligemma_with_expert.paligemma
        width = vlm.config.text_config.hidden_size
        self.critic = nn.Sequential(nn.Linear(width + 1, 256), nn.Tanh(), nn.Linear(256, 1))
        self.critic.to(next(policy.parameters()).device)

    @property
    def model(self):
        return self.policy.model

    @torch.no_grad()
    def prefix(self, batch):
        images, image_masks = self.policy._preprocess_images(batch)
        embeds, valid, attention = self.model.embed_prefix(
            images, image_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
        )
        backbone = self.model.paligemma_with_expert
        backbone.paligemma.model.language_model.config._attn_implementation = "eager"
        mask_dtype = embeds.dtype if self.model.use_typed_attention_masks else None
        mask = self.model._prepare_attention_masks_4d(make_att_2d_masks(valid, attention), dtype=mask_dtype)
        (hidden, _), cache = backbone(
            attention_mask=mask, position_ids=valid.cumsum(dim=1) - 1,
            inputs_embeds=[embeds, None], use_cache=True,
        )
        pooled = (hidden.float() * valid[..., None]).sum(dim=1) / valid.sum(dim=1, keepdim=True)
        return valid, cache, pooled

    def value(self, pooled, remaining):
        return self.critic(torch.cat((pooled, pooled.new_full((1, 1), remaining)), dim=1)).squeeze()

    def velocity(self, valid, cache, latent, index):
        time = latent.new_full((1,), 1.0 - index / self.steps)
        return self.model.denoise_step(valid, cache, latent, time)

    @torch.no_grad()
    def sample(self, batch, remaining, generator, rng):
        valid, cache, pooled = self.prefix(batch)
        config = self.policy.config
        shape = (1, config.chunk_size, config.max_action_dim)
        latent = torch.randn(shape, device=valid.device, generator=generator)
        selected = int(rng.integers(self.steps))
        for index in range(self.steps):
            velocity = self.velocity(valid, cache, latent, index)
            if index == selected:
                before = latent
                mean, std = flow_sde_parameters(before, velocity, index, self.steps, self.noise_level)
                latent = mean + std * torch.randn(shape, device=valid.device, generator=generator)
                after = latent
                old_log_prob = float(log_probability(after, mean, std))
            else:
                latent = latent - velocity / self.steps
        # The processor already encoded proprioception into the language tokens.
        keys = (*config.image_features, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK)
        observation = {key: batch[key].cpu() for key in keys if key in batch}
        transition = Transition(
            observation, selected, before.cpu(), after.cpu(), remaining,
            old_log_prob, float(self.value(pooled, remaining)),
        )
        return latent[:, :, :7], transition

    def score(self, transition, device):
        batch = {key: tensor.to(device) for key, tensor in transition.observation.items()}
        valid, cache, pooled = self.prefix(batch)
        before = transition.before.to(device)
        index = transition.denoise_index
        velocity = self.velocity(valid, cache, before, index)
        mean, std = flow_sde_parameters(before, velocity, index, self.steps, self.noise_level)
        return log_probability(transition.after.to(device), mean, std), self.value(pooled, transition.remaining)


@torch.no_grad()
def collect_episode(env, metrics, actor, pre, post, args, layout_seed, scale, generator, rng):
    reset_scene(env, layout_seed, scale)
    low = np.r_[env.arm_lo, 0.0]
    high = np.r_[env.arm_hi, 1.0]
    max_steps = FPS * args.max_seconds
    hold_steps = round(HOLD_S * FPS)
    best_distance, contact_reached = metrics.measure()
    grasp_lift_rewarded = False
    stable = 0
    episode = []
    for start in range(0, max_steps, args.action_steps):
        observation = prepare_observation_for_inference(env.observe(), torch.device(args.device), TASK)
        chunk, transition = actor.sample(pre(observation), (max_steps - start) / max_steps, generator, rng)
        targets = post(chunk[:, :args.action_steps]).float().cpu().numpy()[0]
        if targets.shape != (args.action_steps, 7) or not np.isfinite(targets).all():
            raise ValueError("The action expert produced an invalid cube action chunk")
        for target in targets[:max_steps - start]:
            env.step(np.clip(target, low, high), CONTROL_STEPS)
            distance, contact = metrics.measure()
            # Reward first-time progress so staying close or repeatedly touching cannot earn more.
            transition.reward += 0.25 * (min(best_distance, 0.15) - min(distance, best_distance, 0.15)) / 0.15
            best_distance = min(best_distance, distance)
            if contact and not contact_reached:
                contact_reached = True
                transition.reward += 0.5
            if contact_reached and not grasp_lift_rewarded and cube_height(env.model, env.data) >= LIFT_MIN:
                grasp_lift_rewarded = True
                transition.reward += 1.0
            stable = stable + 1 if env.success(env.model, env.data) else 0
            if stable >= hold_steps:
                transition.reward += 3.0
                break
        transition.terminal = stable >= hold_steps or start + args.action_steps >= max_steps
        episode.append(transition)
        if transition.terminal:
            break
    return episode, (int(contact_reached), int(env.data.userdata[0] >= LIFT_MIN), int(stable >= hold_steps))


def advantage_targets(transitions, gamma=0.99, trace_decay=0.95):
    advantages = np.zeros(len(transitions), dtype=np.float32)
    next_value, advantage = 0.0, 0.0
    for index in range(len(transitions) - 1, -1, -1):
        step = transitions[index]
        continued = not step.terminal
        delta = step.reward + gamma * next_value * continued - step.value
        advantage = delta + gamma * trace_decay * advantage * continued
        advantages[index] = advantage
        next_value = step.value
    returns = advantages + np.asarray([step.value for step in transitions], dtype=np.float32)
    advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-8)
    return advantages, returns


def update(actor, optimizer, parameters, masters, transitions, args, rng):
    advantages, returns = advantage_targets(transitions)
    losses, divergences = [], []
    early_stop = False
    for _ in range(args.epochs):
        order = rng.permutation(len(transitions))
        for start in range(0, len(order), args.minibatch):
            indices = order[start:start + args.minibatch]
            actor.zero_grad(set_to_none=True)
            optimizer.zero_grad(set_to_none=True)
            batch_kl, batch_loss = 0.0, 0.0
            for index in indices:
                step = transitions[index]
                log_prob, value = actor.score(step, args.device)
                log_ratio = log_prob - step.old_log_prob
                if not bool(torch.isfinite(log_ratio)):
                    raise FloatingPointError("Nonfinite Flow-SDE log-probability ratio")
                # Work in log space until the final exponentiation to bound overflow on a bad update.
                ratio = log_ratio.clamp(-20, 20).exp()
                kl = float(ratio.detach() - 1.0 - log_ratio.detach())
                batch_kl += kl / len(indices)
                if batch_kl > args.target_kl:
                    early_stop = True
                    break
                adv = float(advantages[index])
                surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
                loss = -surrogate + 0.5 * F.mse_loss(value, value.new_tensor(returns[index]))
                (loss / len(indices)).backward()
                batch_loss += float(loss.detach()) / len(indices)
            divergences.append(batch_kl)
            if early_stop:
                break
            for param, master in masters:
                master.grad = None if param.grad is None else param.grad.float()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for param, master in masters:
                    param.copy_(master)
            losses.append(batch_loss)
        if early_stop:
            break
    if not losses:
        raise RuntimeError("PPO took no optimizer steps. Verify rollout log-probability replay.")
    return {"updates": len(losses), "loss": float(np.mean(losses)),
            "max_approx_kl": max(divergences), "kl_early_stop": early_stop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--episodes", type=int, default=8, help="Fresh episodes per PPO iteration")
    parser.add_argument("--epochs", type=int, default=2, help="PPO passes over each rollout batch")
    parser.add_argument("--minibatch", type=int, default=8)
    parser.add_argument("--action-steps", type=int, default=10)
    parser.add_argument("--max-seconds", type=int, default=8)
    parser.add_argument("--noise-level", type=float, default=0.5)
    parser.add_argument("--actor-lr", type=float, default=5e-7)
    parser.add_argument("--critic-lr", type=float, default=1e-4)
    parser.add_argument("--target-kl", type=float, default=0.02)
    args = parser.parse_args()
    positive = (
        args.iterations, args.episodes, args.epochs, args.minibatch, args.action_steps, args.max_seconds,
        args.noise_level, args.actor_lr, args.critic_lr, args.target_kl,
    )
    if any(not math.isfinite(value) or value <= 0 for value in positive) or not 0 <= args.seed < 2**63:
        parser.error("Training sizes, learning rates, noise and target KL must be positive, with a valid seed")
    source = args.policy.resolve()
    try:
        config, cameras = load_policy_config(source)
    except ValueError as error:
        parser.error(str(error))
    if config.num_inference_steps < 2 or args.action_steps > config.chunk_size:
        parser.error("Flow-SDE needs at least two denoising steps and an action prefix within the chunk")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "parameters.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")
    torch.manual_seed(args.seed)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    layouts, exploration, shuffle = (np.random.default_rng(seq) for seq in np.random.SeedSequence(args.seed).spawn(3))
    config.device = args.device
    config.train_expert_only = True
    config.compile_model = False
    policy = PI05Policy.from_pretrained(source, config=config).eval()
    pre, post = make_pre_post_processors(config, pretrained_path=source,
                                         preprocessor_overrides={"device_processor": {"device": args.device}})
    actor = FlowPPO(policy, args.noise_level)
    # Low learning rates need FP32 master weights for the BF16 action expert.
    actor_params, masters = [], []
    for param in policy.parameters():
        if not param.requires_grad:
            continue
        if param.dtype != torch.float32:
            master = nn.Parameter(param.detach().float())
            masters.append((param, master))
            actor_params.append(master)
        else:
            actor_params.append(param)
    critic_params = list(actor.critic.parameters())
    optimizer = torch.optim.AdamW([
        {"params": actor_params, "lr": args.actor_lr},
        {"params": critic_params, "lr": args.critic_lr},
    ], weight_decay=0.0)
    env = SceneEnv(SCENE, cameras)
    try:
        metrics = CubeMetrics(env)
        with (args.output / "training.jsonl").open("w") as report:
            for iteration in range(args.iterations):
                transitions = []
                outcomes = np.zeros(3, dtype=int)
                episode_return = []
                # Training layouts use disjoint seeds. Repeat the nominal layout with fresh flow noise.
                for episode in range(args.episodes):
                    scale = (0, 1, 1, 3)[(iteration * args.episodes + episode) % 4]
                    layout_seed = int(layouts.integers(57000, 2**31))
                    trajectory, outcome = collect_episode(
                        env, metrics, actor, pre, post, args, layout_seed, scale, generator, exploration,
                    )
                    transitions.extend(trajectory)
                    outcomes += outcome
                    episode_return.append(sum(step.reward for step in trajectory))
                stats = update(actor, optimizer, actor_params + critic_params, masters, transitions, args, shuffle)
                row = dict(iteration=iteration + 1, episodes=args.episodes, chunks=len(transitions),
                           contacts=int(outcomes[0]), lifts=int(outcomes[1]), successes=int(outcomes[2]),
                           mean_return=float(np.mean(episode_return)), **stats)
                print(json.dumps(row), file=report, flush=True)
                print(json.dumps(row), flush=True)
    finally:
        env.close()

    temporary = args.output / "pretrained_model.tmp"
    policy.save_pretrained(temporary)
    # Restore the inference config and exact processors from the starting checkpoint.
    for file in source.iterdir():
        if file.name == "config.json" or file.name.startswith(("policy_preprocessor", "policy_postprocessor")):
            shutil.copy2(file, temporary / file.name)
    if (source / "tokenizer").is_dir():
        shutil.copytree(source / "tokenizer", temporary / "tokenizer")
    temporary.rename(args.output / "pretrained_model")


if __name__ == "__main__":
    main()
