"""What the scripts that run a trained get-up policy share (knockdown.py, eval_recover.py, tools/demo): the one-robot env
config, loading a checkpoint, the thrown balls. Import after Isaac Sim's AppLauncher has started.
"""
import math

import torch
from rsl_rl.runners import OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import parse_env_cfg

import humanoid_rl_tasks  # noqa: F401
from humanoid_rl_tasks.getup.agents.rsl_rl_ppo_cfg import GetupRecoverPPORunnerCfg
from pioneer_humanoid.getup import getup_cfg
from pioneer_humanoid.getup_urdf import BUS_VOLTAGE

TASK = "Isaac-Getup-Recover-PioneerHumanoid-v0"


def one_robot_cfg(device: str, task: str = TASK):
    """one robot that never resets: no observation noise, actuation delay or pushes; nominal motor strength and battery
    voltage, within the training's safety margin"""
    cfg = parse_env_cfg(task, device=device, num_envs=1, use_fabric=True)
    cfg.observations.policy.enable_corruption = False
    cfg.commands.motion.track_prob = 0.0
    cfg.episode_length_s = 1.0e9
    cfg.scene.robot = getup_cfg(delay_steps=(0, 0)).replace(prim_path="{ENV_REGEX_NS}/Robot")
    cfg.events.push = None
    cfg.events.motors.params.update(strength_range=(1.0, 1.0), bus_voltage_range=(BUS_VOLTAGE, BUS_VOLTAGE), friction=None)
    return cfg


def load_policy(env, checkpoint: str):
    """(the env wrapped for rsl_rl, the checkpoint's deterministic policy)"""
    env = RslRlVecEnvWrapper(env, clip_actions=None)
    agent = GetupRecoverPPORunnerCfg()
    agent.device = env.unwrapped.device
    runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
    runner.load(checkpoint)
    return env, runner.get_inference_policy(device=agent.device)


def restart_retrieval(cmd):
    """a robot that has just fallen: the goal becomes where it is, the contact retrieval starts afresh"""
    r = cmd.robot.data
    cmd.origin_xy[0] = r.root_pos_w[0, :2]
    features = cmd._features(r.joint_pos[:1], r.root_quat_w[:1], r.root_pos_w[:1, 2])
    cmd._retrieve(torch.tensor([0], device=cmd.device), features, fresh=True)


def ball_cfg(index: int, radius: float, mass: float, parked_at: tuple) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Ball_{index}",
        spawn=sim_utils.SphereCfg(
            radius=radius,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            # "max" wins over the ground's "multiply", so it bounces off the floor too
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5, restitution=0.9,
                                                            restitution_combine_mode="max"),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.15, 0.55))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=parked_at))


def throw(robot, balls: list, speed: float, spread_deg: float = 40.0, distance: float = 4.0):
    """the balls onto the robot's chest, on arcs, from one random direction (each within +-spread_deg / 2)"""
    dev = robot.device
    rp = robot.data.root_pos_w[:1]
    heading = torch.rand(1, device=dev) * 2 * math.pi
    for i, ball in enumerate(balls):
        ang = heading + math.radians(spread_deg) * (torch.rand(1, device=dev) - 0.5)
        start = rp + distance * torch.stack([torch.cos(ang), torch.sin(ang), torch.zeros_like(ang)], -1)
        start[:, 2] = rp[:, 2] + 0.55 + (0.15 * i) % 0.9           # spread the launch heights
        target = rp + torch.tensor([0.0, 0.0, 0.25], device=dev)    # above the centre of mass, so it tips over
        flight = (target - start)[:, :2].norm(dim=-1) / speed
        v = (target - start) / flight[:, None]
        v[:, 2] += 0.5 * 9.81 * flight
        spin = torch.cross(v, torch.tensor([[0.0, 0.0, 1.0]], device=dev), dim=-1) * 0.5
        ball.write_root_pose_to_sim(torch.cat([start, torch.tensor([[1.0, 0, 0, 0]], device=dev)], -1))
        ball.write_root_velocity_to_sim(torch.cat([v, spin], -1))
