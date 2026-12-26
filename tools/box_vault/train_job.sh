#!/bin/bash
# Smoke test for the box vault task: a few PPO iterations with a low box, to see that the env builds and steps.
#   sbatch ~/pioneer_humanoid/tools/box_vault/train_job.sh                    (5 iterations, 512 envs, box 0.1-0.3 m)
#   ITERS=2000 ENVS=4096 sbatch --time=08:00:00 ~/pioneer_humanoid/tools/box_vault/train_job.sh
#   WARM=1 ... starts from the walking policy (warm_start.py)
#   FROM=outputs/rl/pioneer_box_vault/<run>/model_5999.pt ... continues from a box vault policy
#   MAX_STD=1.0 caps the action noise (0: no cap)
#SBATCH --job-name=box-vault-test
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=shard:rtx_3090:12288,tmpdisk:102400
#SBATCH --time=00:30:00
#SBATCH --output=box-vault-test-%j.out
set -euo pipefail

export ITERS="${ITERS:-5}" ENVS="${ENVS:-512}" BOX="${BOX:-[0.1,0.3]}" WARM="${WARM:-}" FROM="${FROM:-}" MAX_STD="${MAX_STD:-1.0}"
REPO="$HOME/pioneer_humanoid"
[ -f "$REPO/src/simulation/humanoid_rl_tasks/humanoid_rl_tasks/box_vault/box_vault_env_cfg.py" ] \
  || { echo "box_vault code not found in $REPO: copy it over first"; exit 1; }
mkdir -p "$REPO/outputs/rl"
START="$REPO/outputs/rl/.box_vault_start_${SLURM_JOB_ID}"
touch "$START"

slurm-start-dockerd.sh
export DOCKER_HOST=unix:///tmp/run/docker.sock

docker run --rm --gpus all --network host --ipc host \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e HUMANOID_ROOT=/workspace/humanoid -e PYTHONUNBUFFERED=1 \
  -e ITERS -e ENVS -e BOX -e WARM -e FROM -e MAX_STD \
  -v "$REPO:/workspace/humanoid" \
  --entrypoint bash nvcr.io/nvidia/isaac-lab:2.3.2 \
  -c '
set -e
ISAACLAB=/workspace/isaaclab/isaaclab.sh
for p in pioneer_humanoid simulation/humanoid_rl simulation/humanoid_rl_tasks; do
  $ISAACLAB -p -m pip install --no-deps --no-build-isolation -q -e /workspace/humanoid/src/$p
done
cd /workspace/humanoid
WARM_ARGS=""
if [ -n "$WARM" ]; then
  $ISAACLAB -p tools/box_vault/warm_start.py
  # the critic is new: let it learn alone for 50 iterations before the walking actor moves
  WARM_ARGS="--warm_start_checkpoint outputs/rl/box_vault_warm_start.pt --critic_warmup 50"
elif [ -n "$FROM" ]; then
  WARM_ARGS="--warm_start_checkpoint $FROM --critic_warmup 50"    # the rewards may have changed since
fi
$ISAACLAB -p src/simulation/humanoid_rl/humanoid_rl/scripts/train.py \
  --task=Isaac-BoxVault-PioneerHumanoid-v0 --headless --num_envs "$ENVS" --max_iterations "$ITERS" $WARM_ARGS --max_noise_std "$MAX_STD" \
  "env.events.box_height.params.height_range=$BOX"
'

# Isaac can exit 0 after a Python error, so only a saved checkpoint counts as a pass
find "$REPO/outputs/rl/pioneer_box_vault" -name "model_*.pt" -newer "$START" | grep . \
  && echo "SMOKE TEST PASSED" || { echo "SMOKE TEST FAILED: no checkpoint; look for the Traceback above"; exit 1; }
