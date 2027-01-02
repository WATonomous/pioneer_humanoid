# Pioneer v2 with Wuji Hand 2 (simulation trial)
`pioneer_v2_humanoid`, gripper version, with a Wuji Hand 2.3 on each wrist in place of the gripper. 69 joints: 29 of Pioneer, 20 a hand. A trial for simulation: nobody has built this, and the team's own hand is not replaced.

![Pioneer with the gloved hands](pioneer.jpg)

![The hand and its mount](hand.jpg)

Both pictures are Blender renders of a simulated pose.

**Open:** `python -m mujoco.viewer --mjcf pioneer_v2_wuji_hands.xml`. Use the `.urdf` elsewhere (not tried in Isaac Sim). Keep `../pioneer_v2_humanoid` beside this folder: the body's meshes come from there.

- **Names:** Pioneer's joints as in `pioneer_v2_humanoid`; hand joints `wl_*` and `wr_*` (thumb, index, middle, ring, pinky).
- **Mount:** both wrist motors and the last bracket stay. An 8 mm round plate (a concept: how it bolts to the bracket is not designed) carries Wuji's flange, four M6 on a 50 mm circle.
- **Glove:** in the `.xml`, a skin that bends with the finger joints. Looks only: contacts use the hard hand underneath, 1 to 3 mm inside it. To see the hard hand, turn on geom group 4 in the viewer. The `.urdf` cannot bend a skin, so it has the hard hand painted black.
- **Left hand:** Wuji's right hand mirrored, not their left-hand files.
- **Contacts:** parts of the hands do not collide with each other or with the other hand, only with the robot and the world (their convex shapes overlap at rest). Fingers can therefore pass through each other.

**Checked in MuJoCo:** the hand clears the arm over the whole wrist range (676 poses, fingers open and closed). Empty hand, worst pose: 2.0 Nm on the wrist motor, rated 2.5. Holds a 66 mm can up to .75 kg while the arm lifts and the wrist bends, at a guessed friction of 1.0.

**Not certain:** hand mass .855 kg from Wuji's docs; finger gains and damping are ours, not Wuji's; strength of plate and bracket, cables and supply voltage not checked.

Hand meshes and joint data: [wuji-description](https://github.com/wuji-technology/wuji-description) commit `21af8a0`, MIT, see `LICENSE-WUJI`.

Glove: made by Meta from scans of the Wuji Hand 2.2, from [Project SuperDex](https://github.com/facebookresearch/project_superdex/tree/main/assets/bots/hands/wuji_hand2_2), commit `497f18f`, MIT, see `LICENSE-GLOVE` and `NOTICE-GLOVE`. Converted to MuJoCo's skin format; the left one is mirrored.
