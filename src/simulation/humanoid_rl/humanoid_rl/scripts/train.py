# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False,
                    help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200,
                    help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000,
                    help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None,
                    help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None,
                    help="RL Policy training iterations.")
parser.add_argument("--critic_warmup", type=int, default=0,
                    help="first N PPO iterations: the actor (mean and noise) is frozen, only the critic learns (the paper's "
                         "stage-3 goal-reaching critic warmup: a new reward scale needs a value function before the policy moves)")
parser.add_argument("--critic_warmup_lr", type=float, default=1.0e-3, help="critic learning rate during --critic_warmup")
parser.add_argument("--max_noise_std", type=float, default=0.0, help="clamp the policy's action noise std to at most this (0: off)")
parser.add_argument("--warm_start_checkpoint", type=str, default=None,
                    help="Policy checkpoint to warm-start from. Loads policy weights only; optimizer "
                         "and iteration counter start fresh (unlike --resume).")
parser.add_argument(
    "--fail_on_nonfinite_grad", action="store_true", default=False,
    help="Abort before an optimizer step if gradient clipping detects a non-finite norm.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import math
import os
import pickle
import torch
from datetime import datetime

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

from humanoid_rl.numerics import strict_gradient_clipping

import humanoid_rl_tasks  # noqa: F401  (registers every RL task)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False



def dump_pickle(filename: str, data: object):
    """Save data into a pickle file.

    Isaac Lab 5.1 no longer exposes dump_pickle from isaaclab.utils.io, but the
    training script still logs pickled configs for compatibility with older runs.
    """
    if not os.path.exists(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as f:
        pickle.dump(data, f)


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    _out_root = os.environ.get("HUMANOID_ROOT") or os.getcwd()
    log_root_path = os.path.abspath(os.path.join(_out_root, "outputs", "rl", agent_cfg.experiment_name))
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.video:
        # the RTX renderer returns black frames while it warms up; spend them before the recorder exists
        # (`unwrapped` skips the gym OrderEnforcer, which refuses render() before the first reset)
        for _ in range(30):
            frame = env.unwrapped.render()
            simulation_app.update()
            if frame is not None and frame.max() > 0:
                break
        else:
            print("[TRAIN] renderer still black after 30 warm-up frames", flush=True)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # save resume path before creating a new log_dir
    if agent_cfg.resume:
        resume_path = get_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner_class = DistillationRunner if agent_cfg.class_name == "DistillationRunner" else OnPolicyRunner
    runner = runner_class(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if agent_cfg.resume:
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)
        # the adaptive schedule keeps its own copy of the step size, which the checkpoint does not restore
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        print(f"[TRAIN] resumed at lr {runner.alg.learning_rate:g}, iteration {runner.current_learning_iteration}", flush=True)
    # warm-start: weights and normalizers only; fresh optimizer and iteration counter
    if args_cli.warm_start_checkpoint:
        if not os.path.isfile(args_cli.warm_start_checkpoint):
            raise FileNotFoundError(
                f"--warm_start_checkpoint not found: {args_cli.warm_start_checkpoint}")
        print(f"[INFO]: Warm-starting policy from: {args_cli.warm_start_checkpoint}")
        runner.load(args_cli.warm_start_checkpoint, load_optimizer=False)
        runner.current_learning_iteration = 0

    # critic warmup / noise cap: wrap the PPO update
    if args_cli.critic_warmup > 0 or args_cli.max_noise_std > 0:
        alg = runner.alg
        policy = alg.policy
        state = {"it": 0}
        base_lr = alg.learning_rate
        actor_params = list(policy.actor.parameters()) + [p for n, p in policy.named_parameters()
                                                          if n in ("std", "log_std")]
        orig_update = alg.update

        def update():
            it = state["it"]
            state["it"] += 1
            if args_cli.critic_warmup > 0 and it == 0:
                for p in actor_params:
                    p.requires_grad_(False)
                for g in alg.optimizer.param_groups:
                    g["lr"] = args_cli.critic_warmup_lr
                print(f"[TRAIN] critic warmup: actor frozen for {args_cli.critic_warmup} iterations, critic lr "
                      f"{args_cli.critic_warmup_lr:g}", flush=True)
            if args_cli.critic_warmup > 0 and it == args_cli.critic_warmup:
                for p in actor_params:
                    p.requires_grad_(True)
                alg.learning_rate = base_lr
                for g in alg.optimizer.param_groups:
                    g["lr"] = base_lr
                print(f"[TRAIN] critic warmup done: actor unfrozen, lr {base_lr:g}", flush=True)
            out = orig_update()
            if args_cli.max_noise_std > 0:
                with torch.no_grad():
                    if hasattr(policy, "log_std"):
                        policy.log_std.clamp_(max=math.log(args_cli.max_noise_std))
                    elif hasattr(policy, "std"):
                        policy.std.clamp_(max=args_cli.max_noise_std)
            return out

        alg.update = update

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    dump_pickle(os.path.join(log_dir, "params", "env.pkl"), env_cfg)
    dump_pickle(os.path.join(log_dir, "params", "agent.pkl"), agent_cfg)

    # run training
    try:
        with strict_gradient_clipping(enabled=args_cli.fail_on_nonfinite_grad):
            runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=True)
    finally:
        env.close()


if __name__ == "__main__":
    # run the main function
    try:
        main()
    finally:
        simulation_app.close()

# From Isaac Lab scripts/reinforcement_learning/rsl_rl/train.py
