# Pioneer in the browser (MuJoCo WebAssembly)

A web page with the whole-body Pioneer: walking (W, A/D, Q/E), a volley of balls (B), reset (R), and the get-up policy,
which takes over when it is down. Keys 1-4 put it at the start, the blocks (and low steps), the stairs (six of 18 cm, up
and down) or the ice rink (friction 0.1). The walker follows the ground: foothold-conditioned on the blocks, the stairs
walker on the stairs, the flat one elsewhere and for turning in place (the foothold walker cannot). Everything runs in the
browser. Simulation only.

## What the overlays show

- **Height scan and footholds:** the foot predictor's two next footholds (orange) and the 7 x 7 patch of scan points the
  walker reads around each (blue), inside its 1.6 x 1.0 m grid (grey). The heights come from the terrain's boxes: there
  is no lidar model (no occlusion or range limit).
- **Get-up contact targets:** per limb, where the retrieval planner wants it in contact now or within 1.5 s, with a line
  from the limb. They are looked up from the motion table, not optimised. They are relative to the base, so they can be
  out of reach when the clip runs ahead of the robot; one under the ground is drawn on it.
- **Get-up reference pose:** the retrieved clip frame, posed at the robot's position and heading (blue ghost).

The sliders change the simulation while it runs (friction leaves the rink alone); "randomize" draws from narrower ranges. Not every combination at the
sliders' ends stays upright.

## Preview it

From the repo root (`localhost:8000`):

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.17.0 numpy trimesh fast-simplification
python tools/web_demo/export.py
python -m http.server -d outputs/web_demo/site
```

The MuJoCo version here, in `index.html` and in the workflow must match. `test.mjs` runs the page's simulation in Node.

## The get-up table

`tools/web_demo/getup_table.bin` is committed and served with the site, so get-up works from the link alone. It is the
retrieval table the get-up policy conditions on, built from the retargeted LAFAN1 clips (see
`getup/TRAINING_NOTES.md`). `export.py --table` rebuilds it from `outputs/fall_recovery/motions/lafan1_getups`, which
needs those clips.

## Publishing

`.github/workflows/web_demo.yml` builds and tests the site, and publishes it to GitHub Pages from `main`. A repo admin
enables it once: Settings -> Pages -> Source: GitHub Actions. The page is open to anyone.
