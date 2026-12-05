# Pioneer in the browser (MuJoCo WebAssembly)

The whole-body Pioneer in a web page. MuJoCo, the policies and the drawing all run in the visitor's browser.

| key | |
|---|---|
| W, A / D, Q / E | walk, side step, turn |
| 1 - 5 | go to the start, the blocks, the steps, the stairs, the ice |
| B / R | volley of balls / reset |
| H | hide the controls |

Around the start, one patch per quadrant with flat lanes between: 1-5 cm blocks, three 6 cm steps, six 18 cm stairs and
an ice rink (friction 0.1). On automatic, the walker follows the ground: foothold-conditioned on the blocks and steps,
the stairs walker on the stairs, the flat one elsewhere and for turning in place (the foothold walker cannot). The get-up
policy takes over when the robot is down.

## What the overlays show

- **Height scan and footholds:** the foot predictor's two next footholds (orange) and the patch of scan points the walker
  reads around each (blue), inside its 1.6 x 1.0 m grid (grey). The heights come from the terrain's boxes: there is no
  lidar model (no occlusion or range limit).
- **Get-up contact targets:** per limb, where the retrieval planner wants it in contact now or within 1.5 s, with a line
  from the limb. They are looked up from the motion table, not optimised. They are relative to the base, so they can be
  out of reach when the clip runs ahead of the robot; one under the ground is drawn on it.
- **Get-up reference pose:** the retrieved clip frame, posed at the robot's position and heading (blue ghost).

The sliders change the simulation while it runs (friction leaves the rink alone); "Randomize" draws from narrower ranges.
Not every combination at the sliders' ends stays upright.

## Preview it

From the repo root (`localhost:8000`):

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.17.0 numpy trimesh fast-simplification
python tools/web_demo/export.py
python -m http.server -d outputs/web_demo/site
```

| file | |
|---|---|
| `export.py` | builds the site: the model (robot, terrain, balls), the policies, the table |
| `sim.js` | the simulation: policies, walker choice, get-up retrieval, motors (no page code) |
| `app.js`, `view.js`, `viz.js`, `index.html` | the page: controls, 3D scene, overlays |
| `test.mjs` | runs `sim.js` in Node: `node test.mjs <site dir>` where `@mujoco/mujoco` is installed |

The page loads MuJoCo, three.js and the Inter font from jsDelivr. The MuJoCo version in the pip line, `index.html` and
the workflow must match.

## The get-up table

`getup_table.bin` is committed and served with the site. It is the retrieval table the get-up policy conditions on, built
from the retargeted LAFAN1 clips (see `getup/TRAINING_NOTES.md`); `export.py --table` rebuilds it from
`outputs/fall_recovery/motions/lafan1_getups`.

## Publishing

`.github/workflows/web_demo.yml` builds and tests the site on pull requests, and publishes it to GitHub Pages from `main`.
A repo admin enables it once: Settings -> Pages -> Source: GitHub Actions. The page is open to anyone.
