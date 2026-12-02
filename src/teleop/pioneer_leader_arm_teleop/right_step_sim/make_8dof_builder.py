from pathlib import Path

root = Path(__file__).resolve().parent
source = (root / "build_step_sim.py").read_text(encoding="utf-8-sig")


def replace(old, new):
    global source
    if source.count(old) != 1:
        raise RuntimeError(f"Builder pattern missing or repeated: {old!r}")
    source = source.replace(old, new)


replace('import json\n', '')
replace('"elbow_flexion", "forearm_rotation", "wrist_flexion",',
        '"elbow_flexion", "forearm_rotation", "wrist_deviation", "wrist_flexion",')
replace('    [281.575, 567.908, 156.787],',
        '    [281.575, 567.908, 216.787],\n    [281.575, 567.908, 156.787],')
replace('[0, 0, 1], [1, 0, 0]])', '[0, 0, 1], [0, 1, 0], [1, 0, 0]])')
replace('(-248, 75.4), (-130, 130)', '(-248, 75.4), (-75, 75), (-130, 130)')
replace('ROOT / "stl"', 'ROOT / "stl_8"')
replace('meshdir="stl"', 'meshdir="stl_8"')
replace('model="1108 Arm Iso - right LeaderArm"', 'model="1108 Arm Iso - 8-DOF right arm"')
replace('''        (("wrist_original_1", motor), ("wrist_original_3", metal),
         ("wrist_original_4", motor), ("wrist_original_6", moving)),''',
        '''        (("wrist_original_1", motor), ("wrist_original_3", metal),
         *((f"right_wrist_solid_{k}", moving) for k in (5, 6, 7)), ("right_wrist_solid_8", metal)),
        (("wrist_original_4", motor),
         *((f"right_wrist_solid_{k}", moving) for k in (1, 2, 3, 4)), ("right_wrist_solid_9", metal)),''')
replace('    indent(root)\n    xml = ROOT / "1108_arm_iso_right.xml"',
        '''    equality = SubElement(root, "equality")
    SubElement(equality, "joint", joint1=FINGER_NAMES[1], joint2=FINGER_NAMES[0], polycoef="0 1 0 0 0")
    indent(root)
    xml = ROOT / "1108_arm_iso_right_8.xml"''')
replace('    baseline = data.xpos.copy()',
        '''    baseline = data.xpos.copy()
    assert model.nv == 9 and model.neq == 1 and len(ARM_NAMES) == 7''')
replace('''            assert np.allclose(data.xpos[body_id], baseline[body_id]), (name, upstream)''',
        '''            assert np.allclose(data.xpos[body_id], baseline[body_id]), (name, upstream)
            assert np.allclose(data.xmat[body_id].reshape(3, 3), np.eye(3)), (name, upstream)''')
replace('print(f"Verified CAD model: {model.nmesh} meshes, {model.njnt} joints and two opposing gripper slides.", flush=True)',
        'print(f"Verified {model.nmesh} CAD meshes, seven independent hinges and one coupled gripper DOF.", flush=True)')
(root / "build_step_sim_8.py").write_text(source, encoding="utf-8")

