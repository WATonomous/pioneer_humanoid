# Pioneer in the browser (MuJoCo WebAssembly)

A web page with the whole-body Pioneer: flat walking (W, A/D, Q/E), a volley of balls (B), reset (R), and the get-up
policy, which takes over when it is down. Everything runs in the browser. Simulation only; the rough and stairs walkers
of `tools/demo` are not ported.

## Preview it

From the repo root (`localhost:8000`):

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.17.0 numpy trimesh fast-simplification
python tools/web_demo/export.py --table
python -m http.server -d outputs/web_demo/site
```

The MuJoCo version here, in `index.html` and in the workflow must match. `test.mjs` runs the page's simulation in Node.

## The get-up table is private

The get-up policy looks up contact targets in a table built from the retargeted LAFAN1 clips (see
`getup/TRAINING_NOTES.md`). LAFAN1 is CC BY-NC-ND and this repo and site are public: **never commit or publish the
table**. `export.py --table` writes `outputs/web_demo/getup_table.bin`; share it with the team privately and choose it on
the page once. Without it the robot walks, and stays down when it falls.

## Publishing

`.github/workflows/web_demo.yml` builds and tests the site, and publishes it to GitHub Pages from `main`. A repo admin
enables it once: Settings -> Pages -> Source: GitHub Actions. The page is open to anyone.
