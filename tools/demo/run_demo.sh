#!/usr/bin/env bash
# The multi-policy keyboard demo from this checkout inside the Isaac container (a window on the desktop; keys go to it).
#   tools/demo/run_demo.sh                       # drive it
#   tools/demo/run_demo.sh --headless --autotest # scripted check
set -euo pipefail
C="${ISAAC_CONTAINER:-watod_daniel-simulation_isaac-1}"
HOST_WT="$(cd "$(dirname "$0")/../.." && pwd)"
# the container mounts the main checkout (worktrees live inside it) at /workspace/humanoid
ROOT="$(dirname "$(git -C "$HOST_WT" rev-parse --path-format=absolute --git-common-dir)")"
WT="/workspace/humanoid${HOST_WT#"$ROOT"}"
PYP="$WT/src/pioneer_humanoid:$WT/src/simulation/humanoid_rl_tasks:$WT/src/simulation/humanoid_rl"
# one robot: physics on the CPU (faster than the GPU for this, and leaves the GPU to rendering); --device cuda:0 overrides
docker exec -e DISPLAY="${DISPLAY:-:0}" "$C" bash -c "cd $WT && PYTHONPATH=$PYP PYTHONUNBUFFERED=1 /workspace/isaaclab/isaaclab.sh -p tools/demo/multi_policy.py --device cpu $*"
