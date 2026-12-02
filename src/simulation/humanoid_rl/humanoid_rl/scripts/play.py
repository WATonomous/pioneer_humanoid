# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RSL-RL checkpoint.")
parser.add_argument("--video", action="store_true", default=False,
                    help="Record a video during playback.")
parser.add_argument("--video_length", type=int, default=200,
                    help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None,
                    help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False,
                    help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import importlib.metadata as metadata
import os
import time
import torch

from packaging import version
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

import humanoid_rl_tasks  # noqa: F401  (registers every RL task)
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

installed_rsl_rl_version = metadata.version("rsl-rl-lib")


def export_policy_meta(env, agent_cfg, task: str, checkpoint: str, path: str) -> None:
    """policy_meta.yaml beside policy.onnx: what the real-robot deploy needs and the .onnx lacks
    (src/interfacing/can/scripts/policy_deploy.py, issue #626). Read from the live env, not the cfg."""
    import yaml

    base = env.unwrapped
    obs_mgr = base.observation_manager
    term = base.action_manager.get_term("joint_pos")
    robot = base.scene["robot"]
    joints = list(term._joint_names)
    if joints != list(robot.joint_names):
        raise RuntimeError(f"action joints {joints} != articulation joints {robot.joint_names}: "
                           "joint_pos / joint_vel observations would be in another order")

    def per_joint(x):
        if isinstance(x, (int, float)):
            return {j: float(x) for j in joints}
        return {j: float(v) for j, v in zip(joints, x[0].tolist())}

    clip = getattr(term, "_clip", None)
    action_clip = None
    if clip is not None:
        action_clip = {j: [float(lo), float(hi)] for j, (lo, hi) in zip(joints, clip[0].tolist())
                       if lo > -float("inf") or hi < float("inf")} or None
    ids = [robot.joint_names.index(j) for j in joints]
    meta = {
        "task": task,
        "checkpoint": os.path.abspath(checkpoint),
        "step_dt": float(base.step_dt),
        "observation": [
            {"name": n, "dim": int(d[-1]),
             "scale": None if c.scale is None else (float(c.scale) if isinstance(c.scale, (int, float)) else "non-scalar"),
             "clip": [float(v) for v in c.clip] if c.clip else None}
            for n, d, c in zip(obs_mgr.active_terms["policy"], obs_mgr.group_obs_term_dim["policy"],
                               obs_mgr._group_obs_term_cfgs["policy"])
        ],
        "joint_names": joints,
        # target = default_joint_pos + action_scale * action, then action_clip (rad)
        "action_scale": per_joint(term._scale),
        "default_joint_pos": per_joint(term._offset),
        "action_clip": action_clip,
        "raw_action_clip": agent_cfg.clip_actions,  # rsl_rl clamps the raw action to +- this first
        # nominal gains: joint_stiffness / joint_damping carry the per-reset randomisation
        "stiffness": {j: float(robot.data.default_joint_stiffness[0, i]) for j, i in zip(joints, ids)},
        "damping": {j: float(robot.data.default_joint_damping[0, i]) for j, i in zip(joints, ids)},
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(meta, f, sort_keys=False)
    print(f"[INFO] policy meta -> {path}")


def main():
    """Play with RSL-RL agent."""
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    # specify directory for logging experiments
    _out_root = os.environ.get("HUMANOID_ROOT") or os.getcwd()
    log_root_path = os.path.abspath(os.path.join(_out_root, "outputs", "rl", agent_cfg.experiment_name))
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(
            log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)
    # foothold tasks load their foot predictor from env_cfg.log_dir; only use the checkpoint's run
    # directory if a predictor is there, else the supervisor silently falls back to fixed footholds
    run_has_predictor = os.path.isdir(log_dir) and any(
        n.startswith("foot_model_") and n.endswith(".pt") for n in os.listdir(log_dir)
    )
    if run_has_predictor or not hasattr(env_cfg, "log_dir"):
        env_cfg.log_dir = log_dir

    # PLAY_VIDEO_DIR / PLAY_VIDEO_PREFIX record a second clip without overwriting the first
    video_dir = os.environ.get("PLAY_VIDEO_DIR") or os.path.join(log_dir, "videos", "play")
    video_prefix = os.environ.get("PLAY_VIDEO_PREFIX", "rl-video")
    if args_cli.video:
        print(f"[PLAY] video -> {video_dir} (prefix {video_prefix})", flush=True)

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
            print("[PLAY] renderer still black after 30 warm-up frames", flush=True)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": video_dir,
            "name_prefix": video_prefix,
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording a video during playback.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    if version.parse(installed_rsl_rl_version) >= version.parse("4.0.0"):
        runner.export_policy_to_jit(path=export_model_dir, filename="policy.pt")
        runner.export_policy_to_onnx(path=export_model_dir, filename="policy.onnx")
        policy_nn = None
    else:
        policy_nn = runner.alg.policy if version.parse(installed_rsl_rl_version) >= version.parse("2.3.0") else runner.alg.actor_critic
        if hasattr(policy_nn, "actor_obs_normalizer"):
            normalizer = policy_nn.actor_obs_normalizer
        elif hasattr(policy_nn, "student_obs_normalizer"):
            normalizer = policy_nn.student_obs_normalizer
        else:
            normalizer = None
        export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
        export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")
    meta_path = os.path.join(export_model_dir, "policy_meta.yaml")
    if os.path.exists(meta_path):
        os.remove(meta_path)  # never leave an old one beside the new policy.onnx
    try:
        export_policy_meta(env, agent_cfg, train_task_name, resume_path, meta_path)
    except Exception as e:  # not every task has a "joint_pos" action on a "robot"; play on regardless
        print(f"[WARN] no policy_meta.yaml: {e}")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    step_index = 0
    # PLAY_MAX_STEPS=N: step cap for headless runs (otherwise only --video bounds the loop)
    max_steps = int(os.environ.get("PLAY_MAX_STEPS", "0") or 0)
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            step_index += 1
            if version.parse(installed_rsl_rl_version) >= version.parse("4.0.0"):
                policy.reset(dones)
            elif policy_nn is not None:
                policy_nn.reset(dones)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break
        if max_steps and step_index >= max_steps:
            print(f"[PLAY] step cap reached ({max_steps}) -- exiting", flush=True)
            break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()

# From Isaac Lab scripts/reinforcement_learning/rsl_rl/play.py
