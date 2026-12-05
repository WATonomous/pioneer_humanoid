# Pioneer in the browser (MuJoCo WebAssembly)

Drive the whole-body Pioneer in a web page: flat walking (W, A/D, Q/E), a volley of balls (B), reset (R), and the get-up
policy, which takes over when it is down. Physics, policies and drawing all run in the browser. Simulation only.

## Run it

From the repo root, in a Python environment of your own:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install mujoco==3.17.0 numpy trimesh fast-simplification
python tools/web_demo/export.py --table          # the site, and your get-up table beside it
python -m http.server -d outputs/web_demo/site   # http://localhost:8000
```

The page loads MuJoCo and three.js from jsDelivr. The MuJoCo version in `index.html`, the workflow and the pip line must
match.

## The get-up table is private

The get-up policy looks up contact targets in a table built from the retargeted LAFAN1 clips
(`getup/TRAINING_NOTES.md` says how to make them). LAFAN1 is CC BY-NC-ND and this repo and its site are public, so
**the table is never committed or published**. `export.py --table` writes `outputs/web_demo/getup_table.bin` (9 MB);
share it with the team privately. On the page, choose or drop the file once: it stays in that browser. Without it the
robot walks, and stays down when it falls.

## Publishing

`.github/workflows/web_demo.yml` builds the site and runs `test.mjs` on pull requests, and publishes it from `main`.
A repo admin has to enable it once: Settings -> Pages -> Source: GitHub Actions. The page is open to anyone.

## Test

```
cd /tmp && npm install --no-save @mujoco/mujoco@3.17.0
node <repo>/tools/web_demo/test.mjs <repo>/outputs/web_demo/site [<repo>/outputs/web_demo/getup_table.bin]
```

## Differences from the Isaac demo (`tools/demo`)

Flat ground only: the rough and stairs walkers are not ported yet. MuJoCo's contacts differ from PhysX's, and the walker
gets no hard joint speed limit.
