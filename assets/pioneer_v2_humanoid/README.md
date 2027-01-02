# pioneer_v2_humanoid

The redesigned Pioneer as URDF and MuJoCo models (1 Jan 2027). It sits beside `assets/pioneer_whole_body_humanoid` ("the old model" below) and replaces nothing: scenes and trained policies keep using that one until someone moves them over.

- **Hands version:** the same 69 joint names as the old model. Zero poses, limits and masses differ, so policies need re-testing.
- **Grippers version:** the legs, waist and neck keep their names. The arms use the hands version's names (`l_shoulder_pitch`, ...) in place of `joint1`..`joint8l`, and the jaws turn instead of sliding.

![Hands](pictures/pioneer_hands-posed.jpg)
![Grippers](pictures/pioneer_grippers-posed.jpg)

From the CAD as repaired on 31 Dec 2026. Two versions, one body: **pioneer_hands** (69 joints, 46.80 kg) and **pioneer_grippers** (33 joints, 45.86 kg).

**Open:** drag `pioneer_hands.xml` or `pioneer_grippers.xml` into MuJoCo's viewer (`python -m mujoco.viewer --mjcf pioneer_grippers.xml`); every joint has a slider; key `stand` is the natural pose. The `.urdf` files are for everything else (Isaac, ROS, Pinocchio). Keep `meshes/` beside them.

World: x to the robot's left, y back (it faces -y), z up, metres. At zero all link frames are parallel, forearms and legs straight down, upper arms 7.8 degrees forward as in the CAD. **Arms straight down at zero rest in the hips:** start from `stand` (shoulder_roll 16, elbow -25).

## Checked in MuJoCo (all pass)
Loads; every link within .001 mm of the CAD in the CAD's own pose; masses and inertias physical; left = right; nothing touches in `stand`; holds itself up in a crouch with the arms out on its own motors (ankle roll works hardest, 30 %); every joint follows its motor through nine tenths of its range. Joint axes pass through their motors' centres within .6 mm.

## Not certain
- **Masses are estimates**, nothing was weighed: motors at datasheet weight, leg and chest metal solid aluminium, prints .65 g/cm3. Battery, computer and wiring are NOT in it. Old model: 44.7 and 42.5 kg. Heavier now: the real chest frame and waist brackets.
- Hip yaw motor: the CAD says AKH70-48 (1396 g, 222 Nm), the team's list AK80-64 (850 g, 120 Nm). The list is used.
- Gripper motor not identified: 4.1 Nm and 190 g are guesses. Waist, neck and hand motors: the old model's guesses. Damping .1 and armature .01 on every joint, as in the old model; friction 0.
- **Knee: 100, not the old 140.** At 110 the team's thigh and shin metal meet on both legs.
- Shoulder inwards: 20 only with the arm 90 forward, 10 when it hangs. Ankle roll: 15 only from 30 up to 5 down, 3 at full toes down. A URDF limit cannot say this.
- The hand's wrist range is the old model's; no range is specified yet. Elbow and forearm roll of the gripper version were not measured with the gripper on.
- The ankle's two push rods stay with the shin in the picture: a URDF cannot close that loop. The ankle motors' numbers are at the joint.
- **Visible meshes:** thinned from the CAD (covers within .4 mm, motor insides coarser). Covers are `.obj` and carry the shading directions of the full surface, so they look smooth; metal parts and the hands are `.stl`.
- **Collision shapes (redone 2 Jan 2027):** up to 14 convex pieces a link (torso 20), one exact convex hull a jaw. No part sticks out of them by more than .8 mm (jaws .3 mm); they can stand off a few cm in hollows. The first version was simplified too far and cut up to 64 mm into the links. The finger shapes are the old model's, unchanged. The `.xml` leaves out neighbours up to two joints apart; do the same when using the `.urdf`.
- Meshes not closed in the CAD export (motor housings, torso shell halves): motors use datasheet weight spread over the surface, the torso the exact solid's volume.

## Joints (left and middle; the right side mirrors them, same angle = mirrored pose)
Both versions share everything down to the elbow, and the legs. Names are the old model's; `wrist_pitch`, `wrist_yaw`, `jaw_a`, `jaw_b` are new.
The gripper's wrist is two hinges 60 mm apart. **Its jaws turn** (geared together, one motor), 0 as drawn, closed at 22.5; the old model had them sliding.

| Joint | Axis | Range, deg | Nm | rad/s | Range from | Motor numbers from |
|---|---|---|---|---|---|---|
| waist_yaw | 0 0 1 | -90 to 90 | 60 | 6 | measured on the CAD | old model, estimated |
| neck_yaw | 0 0 1 | -70 to 70 | 5 | 6 | measured on the CAD | old model, estimated |
| neck_pitch | 1 0 0 | -20 to 30 | 5 | 6 | measured on the CAD | old model, estimated |
| l_shoulder_pitch | 1 0 0 | -180 to 90 | 53 | 6 | measured on the CAD; + is arm back | motor (AK10-9) |
| l_shoulder_roll | 0 -0.99 0.141 | -20 to 160 | 53 | 6 | measured on the CAD; inwards 20 only with the arm 90 forward, 10 hanging | motor (AK10-9) |
| l_upper_arm_yaw | 0 -0.136 -0.991 | -120 to 120 | 22 | 6 | measured on the CAD | motor (AK80-9) |
| l_elbow | 1 0 0 | -130 to 0 | 22 | 6 | measured on the CAD with the hand version's fork; 0 = forearm straight down, - bends | motor (AK80-9) |
| l_forearm_roll | 0 0 -1 | -110 to 110 | 22 | 6 | 8-DoF arm chart, not measured on this gripper | motor (AK80-9) |
| l_wrist_pitch | 1 0 0 | -60 to 60 | 7 | 6 | measured on the CAD (clear to 85) | motor (AK45-10, 8-DoF arm) |
| l_wrist_yaw | 0 -1 0 | -90 to 90 | 7 | 6 | measured on the CAD | motor (AK45-10, 8-DoF arm) |
| l_jaw_a | 0 -1 0 | 0 to 22 | 4.1 | 6 | measured on the CAD: + closes, 0 as drawn | estimated (gripper motor not identified; AK40-10 peak) |
| l_jaw_b | 0 1 0 | 0 to 22 | 4.1 | 6 | as jaw_a | geared to jaw_a |
| Hip_F_L | -1 0 0 | -20 to 90 | 222 | 3.6652 | measured on the CAD | motor, old model |
| Hip_A_L | 0 -1 0 | -10 to 60 | 120 | 7.854 | measured on the CAD | motor, old model |
| Hip_R_L | 0 0 1 | -30 to 90 | 120 | 7.854 | measured on the CAD | motor, old model |
| Knee_L | -1 0 0 | -100 to 0 | 222 | 3.6652 | measured on the CAD 1 Jan 2027: clear at 100, thigh and shin metal meet by 110 (old model said 140) | motor, old model |
| Ankle_P_L | 1 0 0 | -30 to 50 | 72 | 10.262 | measured on the CAD; + is toes down | motor, old model |
| Ankle_R_L | 0 1 0 | -15 to 15 | 72 | 10.262 | measured on the CAD; the full 15 only from 30 up to 5 down | motor, old model |

Hands version, from the wrist on:

| Joint | Axis | Range, deg | Nm | rad/s | Range from | Motor numbers from |
|---|---|---|---|---|---|---|
| l_wrist_dev | -1 -0 -0 | -20 to 30 | 2 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_wrist_flex | -0 1 -0 | -60 to 60 | 2 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_abd | 1 0 0.02 | -15 to 15 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_mcp | -0 0.999 0.04 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_pip | -0 0.999 0.04 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_dip | -0 0.999 0.04 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_i_abd | 1 0 0.02 | -15 to 15 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_i_mcp | 0.001 1 -0 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_i_pip | 0.001 1 -0 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_i_dip | 0.001 1 -0 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_r_abd | 1 0 0.02 | -15 to 15 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_r_mcp | -0.001 0.994 0.105 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_r_pip | -0.001 0.994 0.105 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_r_dip | -0.001 0.994 0.105 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_l_abd | 1 0 0.02 | -15 to 15 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_l_mcp | -0.004 0.968 0.251 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_l_pip | -0.004 0.968 0.251 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_l_dip | -0.004 0.968 0.251 | 0 to 90 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_th_c | 0.021 0.229 -0.973 | 0 to 50 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_th_f | -0.71 0.688 0.147 | 0 to 60 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_th_mcp | 0.436 0.594 -0.676 | 0 to 80 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |
| l_th_ip | 0.436 0.594 -0.676 | 0 to 80 | 0.5 | 6 | old model (the hand has no range specified yet) | old model, estimated |

## Mass
| Link | kg |
|---|---|
| base_link | 5.78 |
| torso | 7.60 |
| neck_link | 0.39 |
| head | 0.82 |
| l_arm_link1 | 1.09 |
| l_arm_link2 | 0.80 |
| l_arm_link3 | 0.85 |
| l_arm_link4 | 0.59 |
| l_forearm | 1.46 |
| l_hip_pitch_link | 0.98 |
| l_hip_roll_link | 1.79 |
| l_thigh | 3.17 |
| l_shank_foot | 4.08 |
| l_ankle_cross | 0.28 |
| l_foot | 0.75 |
| one hand, all its links | 0.24 |
| l_arm_link4 (gripper version) | 0.61 |
| l_forearm (gripper version) | 0.10 |
| l_wrist (gripper version) | 0.62 |
| l_gripper (gripper version) | 0.38 |
| l_jaw_a (gripper version) | 0.06 |
| l_jaw_b (gripper version) | 0.06 |

## Against the old hands model (left side)
| Joint | Origin, mm: old | new | Axis turned, deg | Range, deg: old | new |
|---|---|---|---|---|---|
| waist_yaw | 0.0 0.0 916.9 | 0.0 0.6 936.0 | 0.0 | -90 90 | -90 90 |
| neck_yaw | 0.0 0.0 364.0 | -0.0 -0.6 554.0 | 0.0 | -70 70 | -70 70 |
| neck_pitch | 0.0 0.0 196.9 | 0.0 0.0 109.0 | 0.0 | -20 30 | -20 30 |
| l_shoulder_pitch | 162.0 0.0 378.0 | 163.3 -0.6 447.4 | 0.0 | -180 180 | -180 90 |
| l_shoulder_roll | 117.0 7.0 0.0 | 66.0 0.0 0.0 | 8.1 | -90 90 | -20 160 |
| l_upper_arm_yaw | 0.0 0.0 -97.0 | -0.0 -16.2 -110.8 | 7.8 | -90 90 | -120 120 |
| l_elbow | 4.5 0.0 -204.0 | -0.0 -27.9 -202.5 | 0.0 | -125 90 | -130 0 |
| l_forearm_roll | -1.5 0.0 -107.0 | -1.5 0.0 -107.0 | 0.0 | -90 90 | -110 110 |
| Hip_F_L | 84.0 0.0 847.9 | 92.0 0.6 848.0 | 0.0 | -20 90 | -20 90 |
| Hip_A_L | 69.0 0.0 0.0 | 60.5 0.0 0.0 | 0.0 | -10 60 | -10 60 |
| Hip_R_L | -1.0 0.0 -130.5 | 0.0 0.0 -105.8 | 0.0 | -30 90 | -30 90 |
| Knee_L | 0.0 0.0 -261.5 | 0.0 0.0 -286.2 | 0.0 | -140 0 | -100 0 |
| Ankle_P_L | 1.0 -7.0 -393.6 | -8.3 0.0 -393.6 | 0.0 | -30 50 | -30 50 |

Upper arm pivot to elbow is 316 long now, 301 before: the redesign's own proportions.

## Files
| file | what it is |
|---|---|
| `pioneer_hands.xml` / `.urdf` | the robot with five-finger hands |
| `pioneer_grippers.xml` / `.urdf` | the same robot with two-jaw grippers |
| `meshes/` | one mesh a link and colour, plus the convex pieces used for collisions (`*_hull_*`). `g_` = grippers version only |
| `pictures/` | both versions, posed and from all sides |

All generated from the CAD by a script kept with the CAD project; ask Wilson for a rebuild when the CAD changes.
