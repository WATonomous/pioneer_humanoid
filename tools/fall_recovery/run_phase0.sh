#!/usr/bin/env bash
# Run phase0_feasibility.py for each condition in the Isaac container, headless, CPU physics (stays off the shared GPU).
# Isaac's app.close() can hang for minutes after the results are written, so each run is stopped with SIGINT (never
# SIGKILL) once its "[phase0] wrote" line appears.
#   tools/fall_recovery/run_phase0.sh            # all four conditions
#   tools/fall_recovery/run_phase0.sh "10" "2 --urdf_hip"
set -uo pipefail
C="${ISAAC_CONTAINER:-watod_daniel-simulation_isaac-1}"
WT=/workspace/humanoid/outputs/worktrees/fall-recovery
HOST_WT="$(cd "$(dirname "$0")/../.." && pwd)"
CONDS=("$@")
[[ ${#CONDS[@]} -eq 0 ]] && CONDS=("10" "2" "2 --urdf_hip" "1 --urdf_hip")
mkdir -p "$HOST_WT/outputs/fall_recovery/phase0"
for c in "${CONDS[@]}"; do
  tag="e${c// /}"; tag="${tag//--/_}"
  log="outputs/fall_recovery/phase0/run_${tag}.log"
  echo "=== effort_scale $c -> $log"
  docker exec -d "$C" bash -c "cd $WT && PYTHONUNBUFFERED=1 /workspace/isaaclab/isaaclab.sh -p tools/fall_recovery/phase0_feasibility.py --headless --device cpu --effort_scale $c > $log 2>&1"
  sleep 5
  pid=""
  for _ in $(seq 1 720); do                       # up to 60 min
    pid="$(docker exec "$C" pgrep -f "kit/python/bin/python3.*phase0_feasibility.py.*--effort_scale $c\$" | tail -1)"
    if grep -q "\[phase0\] wrote\|Traceback" "$HOST_WT/$log" 2>/dev/null || [[ -z "$pid" ]]; then break; fi
    sleep 5
  done
  grep "^\[phase0\]" "$HOST_WT/$log" | grep -v "^\[phase0\] [a-z_0-9]* tests" || tail -20 "$HOST_WT/$log"
  if [[ -n "$pid" ]]; then
    docker exec "$C" kill -SIGINT "$pid" 2>/dev/null
    for _ in $(seq 1 30); do docker exec "$C" kill -0 "$pid" 2>/dev/null || break; sleep 2; done
    docker exec "$C" kill -0 "$pid" 2>/dev/null && echo "WARNING: pid $pid still closing (not force-killed)"
  fi
done
