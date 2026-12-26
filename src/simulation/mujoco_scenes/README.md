# humanoid_mujoco_scenes

Plain-MuJoCo scenes for the Pioneer arm — CPU only, no Isaac. One folder per scene, auto-discovered.
The arm comes from `pioneer_humanoid.mujoco_bimanual_arm_8dof` (the URDF plus the same joint limits and gains as
the Isaac config).

```bash
pip install mujoco pillow
pip install -e src/pioneer_humanoid -e src/simulation/mujoco_scenes
```

## Scene Viewer

```bash
# Linux / Windows
python -m humanoid_mujoco_scenes.preview --interactive --scene matcha

# macOS (passive viewer requires mjpython)
mjpython -m humanoid_mujoco_scenes.preview --interactive --scene matcha
```

Use `--scene` to select a scene. No teleop hardware is required.
Press **Space** to pause/resume and **R** to reset the arm and scene.
Select `ego`, `wrist_left` or `wrist_right` under **Rendering → Camera**, or cycle with `[` / `]`.
Tab and Shift+Tab toggle camera and joint/actuator controls. Keep the camera viewport at 4:3 to match recorded frames.
An explicit loop runs Python scene mechanics, advances physics at the teleop control cadence, and synchronizes the passive viewer.

## Use a scene

```bash
# leader-arm teleop (needs a display; on macOS use mjpython)
python src/teleop/pioneer_leader_arm_teleop/pioneer_leader_arm_teleop.py --target mujoco --scene peg_insert

# headless check: render the scene with the arm at home
MUJOCO_GL=egl python -m humanoid_mujoco_scenes.preview --scene peg_insert --png peg.png
```

## Add a scene

```
humanoid_mujoco_scenes/my_scene/
├── __init__.py          # empty
└── scene.py
```

Every scene builds on the **lightbox workcell** (`workcell.py`), the same rig as Isaac's
`humanoid_rl_tasks.workcell.LightboxWorkcellCfg`: floor, the CAD lightbox (visual only, lit like the real one by a
single light tube under its top front rail, two glossy white floor boards, the room around it dim) and the 30.5-inch table, whose top collides as a box. `add_workcell(spec)` adds it; put your objects on
`TABLE_TOP_Z` (0.780 m: the lightbox's bottom panel on the 30.5-inch table), inside `TABLE_X` (0.235–0.845 m in front of the arm base) and `TABLE_HALF_Y`.

```python
# humanoid_mujoco_scenes/my_scene/scene.py
import mujoco
from humanoid_mujoco_scenes import TABLE_TOP_Z, add_workcell, scene


@scene("my_scene", camera=dict(lookat=[0.4, 0.3, TABLE_TOP_Z], distance=0.5, azimuth=200, elevation=-35))
def build(spec: mujoco.MjSpec) -> None:
    add_workcell(spec)
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, pos=[0.4, 0.3, TABLE_TOP_Z + 0.02])
```

- **`robot_pos`** — arm base placement; default `(0, 0, 1.1997)` puts the stand's feet on the floor (z=0).
- **`camera`** — optional MuJoCo free-camera fields for the initial view. From behind the table, keep the camera
  inside the lightbox (x < 0.8 m, z < 1.4 m) or its back panel hides the scene; from the front, the arm is in the way.
- **`step`** — optional `step(model, data)`, called by the teleop each control step before the physics, for
  mechanics a static model can't express (`zip_tie`'s one-way ratchet). Keep its state in `data` so a reset clears it.
- **`reset`** — optional `reset(model, data, rng)`, called at startup and after every reset to randomise
  the new episode (object placement, task order).
- **`progress`** — optional `progress(model, data) -> (index, total, instruction)` for multi-step tasks.
  The teleop prints each new step, and `--record` stores the instruction as each frame's `task` (LeRobot's
  per-frame task) plus a `subtask_index` feature; `index == total` once everything is done.
- **`success`** — optional `success(model, data) -> bool`: the task is done. Defaults to all `progress` steps done.
  The synthetic demos keep only successful takes, and `humanoid_robot_learning.sim.evaluate` scores a policy with it.

## Scenes

| name | notes |
|------|-------|
| `bare` | Empty lightbox workcell + arm. |
| `color_sorting` | Put two 2 × 2 × 4 cm, 50 g blocks into matching coloured bins, in any order, on the shared lightbox workcell. The layout is mirrored to the robot’s right (negative Y). Block and bin centres are 12 cm apart laterally, both on the right at Y = −0.24/−0.12 m; bin exteriors have a 2.4 cm gap. Bins form a horizontal row behind the cubes in the ego view, with 9 × 9 cm interiors, 3 mm floors/walls and 1 cm rims above the floor (9.6 × 9.6 × 1.3 cm outside). Each reset samples two distinct colours from red, green, blue, yellow, cyan and magenta, independently permutes the cube slots, and randomises cube yaw and ±4 mm XY jitter. Each `cube_i` matches `bin_i` regardless of sampled colour. `progress` counts cubes with their entire footprint inside the matching bin, nearly still and supported by its inner floor; removing a cube reduces progress. Prop dimensions are simulation values, not calibrated physical props. |
| `rubiks_markers` | A Rubik's cube and two whiteboard markers (orange, red) on the floor boards, all free bodies. |
| `bimanual_sorting` | Sort four 4 cm blocks (two red, two blue) into matching trays on opposite sides of the table. Blocks start outside the trays, on the side opposite their destination. Every reset shifts and rotates the blocks. Success: all four blocks fully inside their matching trays, released from the robot and settled for 0.3 s. Blocks may rest on the tray floor or be stacked on another placed block of the same colour. |
| `color_sort` | Right arm. Long horizon, 3 steps in order: put the red, blue and yellow pins (5 x 5 x 13 cm, 150 g) on their matching flat 10 cm pads, which sit in a row at the back of the right arm's gripper-down reach (x 0.48). Every reset scatters the pins, lying on their sides, in a strip in front of the pads. A pin counts once its centre is over its pad, resting on the table (lying or standing), still and released; steps latch in order. Checks: `on_pad(model, data, color)`, `all_sorted(model, data)`. |
| `drawer_stow` | Long horizon, 5 steps: open the drawer (pinch the tab on its front, pull), put the red, green and blue 4 cm blocks in it in the order announced, close it. Every reset shuffles the blocks' places (a strip beside the cabinet) and the order. Each step is checked and latched in order; `progress` gives the current step and its instruction. Laid out for the gripper pointing down: the jaws are 61 mm long and ~16 cm across fully open, so half-close it before reaching for a block. |
| `matcha` | Long horizon, 4 steps: spoon the matcha into the cup, pour the water in, whisk it, serve the cup on the tray. Matcha and water are 5 mm balls (green in a pre-filled ladle, blue in a pitcher). Tools have chunky 25 mm square handles sticking up, for the gripper pointing down; the ladle and pitcher handles are posts on the side away from the cup, so held at the top and tipped toward the cup (wrist pitch) they empty over the far lip. Checks: ≥5/8 matcha and ≥12/24 water in the cup, whisk tines moved 20 cm inside the cup (circles or zig-zag), cup upright on the tray with most of the drink. Reset shifts the cup and pitcher. ~0.35 s physics per simulated second (32 balls; the slowest scene). |
| `duplo` | Long horizon, 3 steps: stack the red, blue and yellow Duplo 2x4 bricks (64 x 32 x 19 mm) on the green baseplate in the colour order announced (first on the plate, each next one on the previous). Studs, walls and tubes are real collision geometry; the studs taper, so a brick put down within ~4 mm of the grid slides onto it. A brick seated square on the grid, overlapping what it sits on by at least one stud, is welded there (MuJoCo can't do the press fit); pulling it off with more than 6 N, or twisting it, releases it. Bricks lie in a row beside the plate, long side along X, for the gripper pointing down pinching their 32 mm width. Reset shuffles the order and the bricks' places. |
| `zip_tie` | A pre-threaded 300 × 3.6 mm nylon zip tie around four loose rods (spring-mounted, a few mm apart). The strap is one continuous chain from the head's root, round the rods, back through the slot and out as the tail toward the robot. Grab the tail ≳60 mm from the head (the jaws are 89 mm long) and pull: strap feeds through a one-way, toothed ratchet and the loop gathers then squeezes the rods (about 1 N to cinch). Success: `zip_tie.scene.is_tight(model, data)` (loop ≤ 107 mm, all rods touching). |
| `peg_insert` | 4 cm square peg, block with a square hole `CLEARANCE` (4 mm, 2 mm a side) wider. Peg and block sit inside the left arm's gripper-down reach (x 0.30–0.45, y 0.22–0.38); each reset shifts the peg (±15 mm) and block (±10 mm). `is_inserted`: peg in the hole ≥ 2 cm deep. |

### Color-sorting workcell migration

The scene uses the shared 0.780 m work surface. The two-colour layout uses pickup slots at Y = −0.24/−0.12 m and samples two distinct colours per reset;
the horizontal bin row is at x = 0.455 m and the pickups at x = 0.330/0.325 m, after moving all props 5 cm farther back on the table.
The former 0.705 m table's reach rectangle and recordings do not directly apply to this geometry.
Robot camera mounts are unchanged; only the initial free-camera overview was moved inside the lightbox.

Earlier static reach checks used the three-block layout and older robot. The compact two-block
layout and current 8dof arm still need dynamic grasp/place and randomized-yaw validation in
an operator trial. The shared model disables arm self-collision
and lightbox-wall collision. Confirm dynamic teleoperation before collecting a full dataset.

## Differences from Isaac

- The lightbox meshes (`assets/props/lightbox_mujoco/*.stl`, one per CAD material, colours in `colors.json`) are
  converted from `assets/props/lightbox.usd`, in the USD's frame. If the USD changes, convert it again (usd-core:
  its meshes sit under instanced prims, so traverse instance proxies, and flip the faces of mirrored parts).
- The arm base is at the world origin, not Isaac's x = 0.15 m: the workcell is shifted to match, so positions are
  relative to the arm in both.

- Finger collisions are boxes fitted to each finger mesh (MuJoCo's convex hulls are rounded and let a held object slip).
- Contact settings for grasping (`_register.py`): 1 ms step, elliptic friction cones with `impratio` 10, and
  stiffer contacts (`solref` 0.004 s, `solimp` 0.95–0.99) on every geom a scene leaves at MuJoCo's defaults.
  Arm joints carry 0.01 kg m² armature (`arm_8dof_params.ARM_ARMATURE`). Without these a grasped object
  spins and slides out of the jaws and sinks millimetres into them.
- Arm self-collisions are off, as in Isaac.
- Robot cameras (`make_model(name, cameras={...})`) use the same mounts and lenses as Isaac (`pioneer_humanoid/arm_8dof_params.py`).
