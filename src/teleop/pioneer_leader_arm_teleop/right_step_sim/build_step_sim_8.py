from pathlib import Path
import math
from xml.etree.ElementTree import Element, SubElement, indent, ElementTree

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_TO_WORLD = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
SOURCE_ORIGIN = np.array([0, 575.003, -120])
ARM_NAMES = (
    "shoulder_flexion", "shoulder_abduction", "shoulder_rotation",
    "elbow_flexion", "forearm_rotation", "wrist_deviation", "wrist_flexion",
)
PIVOTS = np.array([
    [163.325, 575.003, 679.163],
    [279.325, 575.003, 679.163],
    [279.325, 567.982, 562.856],
    [279.325, 567.982, 378.257],
    [281.575, 567.982, 270.757],
    [281.575, 567.908, 216.787],
    [281.575, 567.908, 156.787],
])
AXES = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1], [1, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]])
LIMITS = [(-132, 102), (-90, 20), (-80, 213.5), (-100, 132.5), (-248, 75.4), (-75, 75), (-130, 130)]
FINGER_NAMES = ("finger_inboard", "finger_outboard")
FINGER_TRAVEL = 0.030
MESH_DTYPE = np.dtype([("normal","<f4",(3,)), ("points","<f4",(3,3)), ("attribute","<u2")])


def world(point):
    return (point - SOURCE_ORIGIN) @ SOURCE_TO_WORLD.T / 1000


def vec(values):
    return " ".join(f"{x:.9g}" for x in values)


def write_stl(source, destination, reference):
    data = np.load(source)
    vertices = world(data["vertices"]) - reference
    triangles = vertices[data["faces"]]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    areas = np.linalg.norm(normals, axis=1)
    keep = areas > 1e-12
    mesh = np.zeros(sum(keep), dtype=MESH_DTYPE)
    mesh["points"] = triangles[keep]
    mesh["normal"] = normals[keep] / areas[keep, None]
    with destination.open("wb") as stream:
        stream.write(b"Pioneer STEP tessellation".ljust(80, b" "))
        stream.write(len(mesh).to_bytes(4, "little"))
        mesh.tofile(stream)


def build():
    mesh_dir = ROOT / "stl_8"
    mesh_dir.mkdir(exist_ok=True)
    root = Element("mujoco", model="1108 Arm Iso - 8-DOF right arm")
    SubElement(root, "compiler", angle="degree", meshdir="stl_8", inertiafromgeom="false", discardvisual="false")
    SubElement(root, "option", gravity="0 0 0", timestep="0.01")
    visual = SubElement(root, "visual")
    SubElement(visual, "headlight", ambient=".35 .35 .38", diffuse=".65 .65 .65", specular=".3 .3 .3")
    asset = SubElement(root, "asset")
    SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="256", height="256",
               rgb1=".16 .18 .21", rgb2=".20 .22 .25")
    SubElement(asset, "material", name="floor", texture="grid", texrepeat="8 8", reflectance=".06")
    worldbody = SubElement(root, "worldbody")
    SubElement(worldbody, "light", pos="1 -.4 1.8", dir="-.4 .2 -.8", directional="true", diffuse=".75 .75 .75")
    SubElement(worldbody, "geom", name="floor", type="plane", size="2 2 .01", material="floor")
    parked, moving, metal, motor = ".47 .49 .52 1", ".52 .65 .8 1", ".70 .74 .77 1", ".26 .30 .35 1"

    def mesh(body, key, point, color):
        write_stl(ROOT / f"{key}.npz", mesh_dir / f"{key}.stl", point)
        SubElement(asset, "mesh", name=key, file=f"{key}.stl", inertia="shell")
        SubElement(body, "geom", name=key, type="mesh", mesh=key, rgba=color,
                   contype="0", conaffinity="0", mass="0")

    def joint(parent, body_name, joint_name, kind, position, axis, limits):
        body = SubElement(parent, "body", name=body_name, pos=vec(position))
        SubElement(body, "inertial", pos="0 0 0", mass=".1", diaginertia=".001 .001 .001")
        SubElement(body, "joint", name=joint_name, type=kind, axis=vec(axis), range=vec(limits))
        return body

    for key in ("arm_4", "arm_6", "arm_7", "arm_8", "arm_9",
                *(f"wrist_mirror_{k}" for k in (1, 2, 3, 4, 6)),
                *(f"grip_mirror_{k}" for k in (1, 2, 3, 4))):
        mesh(worldbody, key, np.zeros(3), parked)

    arms = (
        (("arm_1", moving),),
        (("arm_3", moving),),
        (("arm_5", moving),),
        (("arm_2", moving),),
        (("wrist_original_1", motor), ("wrist_original_3", metal),
         *((f"right_wrist_solid_{k}", moving) for k in (5, 6, 7)), ("right_wrist_solid_8", metal)),
        (("wrist_original_4", motor),
         *((f"right_wrist_solid_{k}", moving) for k in (1, 2, 3, 4)), ("right_wrist_solid_9", metal)),
        (("wrist_original_2", moving), ("grip_original_1", metal), ("grip_original_2", moving)),
    )
    parent = worldbody
    previous = np.zeros(3)
    for step, (name, pivot, axis, limits, groups) in enumerate(zip(ARM_NAMES, world(PIVOTS), AXES @ SOURCE_TO_WORLD.T, LIMITS, arms), 1):
        parent = joint(parent, f"right_link_{step}", name, "hinge", pivot - previous, axis, limits)
        for key, color in groups:
            mesh(parent, key, pivot, color)
        previous = pivot

    for i, (name, direction) in enumerate(zip(FINGER_NAMES, (1, -1)), 3):
        body = joint(parent, name + "_body", name, "slide", np.zeros(3), [direction, 0, 0], [0, FINGER_TRAVEL])
        mesh(body, f"grip_original_{i}", previous, metal)

    equality = SubElement(root, "equality")
    SubElement(equality, "joint", joint1=FINGER_NAMES[1], joint2=FINGER_NAMES[0], polycoef="0 1 0 0 0")
    indent(root)
    xml = ROOT / "1108_arm_iso_right_8.xml"
    ElementTree(root).write(xml, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    baseline = data.xpos.copy()
    assert model.nv == 9 and model.neq == 1 and len(ARM_NAMES) == 7
    for index, name in enumerate(ARM_NAMES, 1):
        j = model.joint(name)
        address = j.qposadr[0]
        assert np.allclose(data.xanchor[j.id], world(PIVOTS[index - 1]), atol=1e-7), name
        data.qpos[address] = math.radians(12)
        mujoco.mj_forward(model, data)
        for upstream in range(1, index):
            body_id = model.body(f"right_link_{upstream}").id
            assert np.allclose(data.xpos[body_id], baseline[body_id]), (name, upstream)
            assert np.allclose(data.xmat[body_id].reshape(3, 3), np.eye(3)), (name, upstream)
        assert not np.allclose(data.xmat[model.body("finger_inboard_body").id].reshape(3, 3), np.eye(3)), name
        data.qpos[address] = 0
        mujoco.mj_forward(model, data)
    for name in FINGER_NAMES:
        data.qpos[model.joint(name).qposadr[0]] = FINGER_TRAVEL
    mujoco.mj_forward(model, data)
    assert data.xpos[model.body("finger_inboard_body").id, 0] > baseline[model.body("finger_inboard_body").id, 0]
    assert data.xpos[model.body("finger_outboard_body").id, 0] < baseline[model.body("finger_outboard_body").id, 0]
    print(f"Verified {model.nmesh} CAD meshes, seven independent hinges and one coupled gripper DOF.", flush=True)


if __name__ == "__main__":
    build()


