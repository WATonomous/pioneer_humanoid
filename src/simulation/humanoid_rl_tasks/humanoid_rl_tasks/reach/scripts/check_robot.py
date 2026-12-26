"""Can the 25-joint gripper humanoid stand on its PD gains alone? Four robots hold different arm poses for 4 s.

    isaaclab.sh -p check_robot.py [out.npz]     # the npz is drawn by render_rollout.py
"""
import sys

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True).app

import isaaclab.sim as sim_utils
import numpy as np
import torch
from isaaclab.assets import Articulation

from pioneer_humanoid.whole_body import LEFT_ARM_JOINTS, LEFT_RIGHT_HAND_BODIES, RIGHT_ARM_JOINTS, WHOLE_BODY_GRIPPER_CFG

DT, STEPS = 0.005, 800
CASES = ["ready", "arms_forward", "arms_side", "waist_turn"]

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=DT, device="cuda:0"))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
for i in range(len(CASES)):
    sim_utils.create_prim(f"/World/env_{i}", "Xform", translation=(0.0, 2.5 * i, 0.0))
robot = Articulation(WHOLE_BODY_GRIPPER_CFG.replace(prim_path="/World/env_.*/Robot"))
sim.reset()

names = robot.joint_names
print(f"joints {len(names)}: {names}\nbodies {len(robot.body_names)}: {robot.body_names}")
print(f"mass {robot.data.default_mass[0].sum():.2f} kg")
assert len(names) == 25

root = robot.data.default_root_state.clone()
root[:, 1] += 2.5 * torch.arange(len(CASES), device=root.device)
target = robot.data.default_joint_pos.clone()


def arms(case, values):  # right-arm angles; the left arm takes the opposite signs
    for j, v in values.items():
        target[case, names.index(RIGHT_ARM_JOINTS[j - 1])] = v
        target[case, names.index(LEFT_ARM_JOINTS[j - 1])] = -v


arms(1, {1: -1.4, 4: 0.0})
arms(2, {1: 0.0, 2: -1.4, 4: 0.0})
target[3, names.index("waist_yaw")] = 0.6
robot.write_root_state_to_sim(root)
robot.write_joint_state_to_sim(robot.data.default_joint_pos, robot.data.default_joint_vel)
robot.reset()

hands, _ = robot.find_bodies(LEFT_RIGHT_HAND_BODIES, preserve_order=True)
log = {"root": [], "q": []}
fell = torch.full((len(CASES),), float("nan"))
for k in range(STEPS):
    robot.set_joint_position_target(robot.data.default_joint_pos + min(1.0, k * DT) * (target - robot.data.default_joint_pos))
    robot.write_data_to_sim()
    sim.step(render=False)
    robot.update(DT)
    assert torch.isfinite(robot.data.joint_pos).all(), f"non-finite at step {k}"
    down = (robot.data.root_pos_w[:, 2] < 0.6).cpu()
    fell = torch.where(down & fell.isnan(), torch.tensor(k * DT), fell)
    if k % 4 == 0:
        log["root"].append(robot.data.root_state_w[:, :7].cpu().numpy())
        log["q"].append(robot.data.joint_pos.cpu().numpy())
    if k == 299:
        err = (robot.data.joint_pos - target).abs()
        rel = robot.data.body_pos_w[:, hands] - robot.data.root_pos_w[:, None]
        print("after 1.5 s:")
        for i, c in enumerate(CASES):
            w = err[i].argmax().item()
            torque = robot.data.applied_torque[i].abs() / robot.data.joint_effort_limits[i]
            t = torque.argmax().item()
            print(f"  {c:13s} base z {robot.data.root_pos_w[i, 2]:.3f} gravity xy {robot.data.projected_gravity_b[i, :2].norm():.3f}"
                  f" worst sag {names[w]} {np.degrees(err[i, w].item()):.1f} deg, hardest motor {names[t]} {100 * torque[t]:.0f}%"
                  f"\n{'':16s}hands from base (x fwd, y left, z up): L {rel[i, 0].cpu().numpy().round(3)} R {rel[i, 1].cpu().numpy().round(3)}")
print("fell at (s, nan = still up after 4 s):", dict(zip(CASES, fell.tolist())))
if len(sys.argv) > 1:
    np.savez(sys.argv[1], root=np.stack(log["root"]), q=np.stack(log["q"]), joint_names=names, dt=4 * DT, labels=CASES)
print("DONE", flush=True)
sim.clear_all_callbacks()  # else Isaac Lab waits for a stopped sim to play again and close() hangs
sim.clear_instance()
app.close()
