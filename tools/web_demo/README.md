# Pioneer in the browser (MuJoCo WebAssembly)

A web page with the whole-body Pioneer: flat walking (W, A/D, Q/E), a volley of balls (B), reset (R), and the get-up
policy, which takes over when it is down. Everything runs in the browser. Simulation only; the rough and stairs walkers
of `tools/demo` are not ported.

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
