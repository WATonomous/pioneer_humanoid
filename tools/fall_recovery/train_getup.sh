#!/usr/bin/env bash
# Train / play the get-up tracker from this checkout (the fall-recovery worktree) inside the Isaac container: PYTHONPATH
# puts this checkout's packages ahead of the container's editable installs (which point at the main checkout).
#   tools/fall_recovery/train_getup.sh train --num_envs 2048 --max_iterations 1000 --run_name probe1     (background)
#   tools/fall_recovery/train_getup.sh play --load_run <dir> --num_envs 16
# Logs: outputs/rl/pioneer_getup_track/<time>_<run_name>/ in this checkout; console in outputs/fall_recovery/<mode>_<run>.log
set -euo pipefail
C="${ISAAC_CONTAINER:-watod_daniel-simulation_isaac-1}"
HOST_WT="$(cd "$(dirname "$0")/../.." && pwd)"
WT="/workspace/humanoid/${HOST_WT#/home/daniel/Projects/pioneer_humanoid/}"
mode="$1"; shift
task="${GETUP_TASK:-Isaac-Getup-Track-PioneerHumanoid-v0}"
[[ "$mode" == "play" ]] && task="Isaac-Getup-Track-PioneerHumanoid-Play-v0"
name="$(echo "$*" | grep -oP '(?<=--run_name )\S+' || echo run)"
log="outputs/fall_recovery/${mode}_${name}.log"
extra=""; [[ "$mode" == "train" ]] && extra="--headless"
PYP="$WT/src/pioneer_humanoid:$WT/src/simulation/humanoid_rl_tasks:$WT/src/simulation/humanoid_rl"
# HUMANOID_ROOT: where train.py / play.py put and look for outputs/rl/ (the container defaults it to the main checkout)
envs=(-e DISPLAY="${DISPLAY:-:0}"); for v in GETUP_FALL_POOL GETUP_MOTION_DIR; do [[ -n "${!v:-}" ]] && envs+=(-e "$v=${!v}"); done
docker exec -d "${envs[@]}" "$C" bash -c "cd $WT && HUMANOID_ROOT=$WT PYTHONPATH=$PYP PYTHONUNBUFFERED=1 /workspace/isaaclab/isaaclab.sh -p \
  src/simulation/humanoid_rl/humanoid_rl/scripts/$mode.py --task $task $extra $* > $log 2>&1"
echo "launched $mode ($task) -> $HOST_WT/$log"
