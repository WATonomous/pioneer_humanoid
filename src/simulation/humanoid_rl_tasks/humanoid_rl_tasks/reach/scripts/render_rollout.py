"""Draw motion recorded in Isaac Lab with MuJoCo's renderer. Nothing is simulated here: each frame just poses the model.
For machines where Isaac Sim's own renderer does not start (5.1 crashes on NVIDIA driver 595).

    python render_rollout.py rollout.npz out.mp4 [--envs 0 1 2 3]

The npz: root (T, N, 7: xyz + wxyz of the Isaac root), q (T, N, J), joint_names (J), dt, optional targets (T, N, 2, 3; left
then right, world) and labels (N).
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio
import mujoco
import numpy as np

HIP_HEIGHT = 0.847917  # pioneer_humanoid/urdf_utils.py: the Isaac root is at hip height, turned 90 degrees from base_link
XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 6,
                   "assets/pioneer_whole_body_humanoid/pioneer_whole_body_humanoid_gripper.xml")
COLOURS = ([0.1, 0.45, 1.0, 0.8], [1.0, 0.4, 0.05, 0.8])  # left target blue, right orange

p = argparse.ArgumentParser()
p.add_argument("npz"), p.add_argument("out")
p.add_argument("--envs", type=int, nargs="+", default=[0])
p.add_argument("--size", type=int, nargs=2, default=(640, 720))
a = p.parse_args()
d_in = np.load(a.npz)
root, q, dt = d_in["root"], d_in["q"], float(d_in["dt"])
targets = d_in["targets"] if "targets" in d_in else None

# the file's pelvis is fixed to the world: hang the whole robot on a body that can be posed
robot = mujoco.MjSpec.from_file(XML)
robot.delete(robot.geom("floor"))
for light in list(robot.lights):
    robot.delete(light)
scene = mujoco.MjSpec()
scene.compiler.degree = False
scene.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                  rgb1=[0.62, 0.65, 0.7], rgb2=[0.52, 0.55, 0.6], width=256, height=256)
scene.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                  rgb1=[0.85, 0.88, 0.92], rgb2=[0.6, 0.66, 0.74], width=256, height=256)
scene.add_material(name="floor", textures=["", "grid"], texrepeat=[2, 2], texuniform=True)
scene.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.05], material="floor")
scene.worldbody.add_light(pos=[1.5, -2, 4], dir=[-0.35, 0.45, -0.85], diffuse=[0.6] * 3, castshadow=True)
scene.worldbody.add_light(pos=[2, 2, 3], dir=[-0.5, -0.4, -0.8], diffuse=[0.35] * 3, castshadow=False)
scene.option.integrator = robot.option.integrator  # as the attached model, else MuJoCo warns
scene.attach(robot, prefix="/", frame=scene.worldbody.add_body(name="base_link").add_frame())
m = scene.compile()
d = mujoco.MjData(m)
m.vis.global_.offwidth, m.vis.global_.offheight = a.size
base = m.body("base_link").id
adr = [m.joint(f"/{n}").qposadr[0] for n in d_in["joint_names"]]
renderer = mujoco.Renderer(m, a.size[1], a.size[0])
turn = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
cam = mujoco.MjvCamera()
cam.distance, cam.elevation = 2.7, -12
heading = np.degrees(2 * np.arctan2(root[0, :, 6], root[0, :, 3]))  # robots start upright, so this is the yaw


def frame(t, e):
    pos, quat = root[t, e, :3], root[t, e, 3:].astype(float)
    origin = np.array([*root[0, e, :2], 0.0])
    down = np.zeros(3)
    mujoco.mju_rotVecQuat(down, np.array([0.0, 0.0, -HIP_HEIGHT]), quat)
    m.body_pos[base] = pos - origin + down
    mujoco.mju_mulQuat(m.body_quat[base], quat, turn)
    d.qpos[:] = 0
    d.qpos[adr] = q[t, e]
    mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d), mujoco.mj_camlight(m, d)
    cam.lookat[:], cam.azimuth = [0, 0, 0.8], heading[e] + 215  # from the front, a little to one side
    renderer.update_scene(d, cam)
    if targets is not None:
        for i, rgba in enumerate(COLOURS):
            g = renderer.scene.geoms[renderer.scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, [0.035] * 3, targets[t, e, i] - origin, np.eye(3).ravel(), rgba)
            renderer.scene.ngeom += 1
    return renderer.render()


with imageio.get_writer(a.out, fps=round(1 / dt), macro_block_size=8) as w:
    for t in range(len(root)):
        w.append_data(np.concatenate([frame(t, e) for e in a.envs], axis=1))
print(f"wrote {a.out}: {len(root)} frames, {len(root) * dt:.1f} s")
