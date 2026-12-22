#!/bin/bash
# Record a video of a box vault policy.
#   sbatch ~/pioneer_humanoid/tools/box_vault/play_job.sh               (newest checkpoint, box 0.2 m, 8 s)
#   BOX=0.8 CKPT=outputs/rl/pioneer_box_vault/<run>/model_1999.pt sbatch ~/pioneer_humanoid/tools/box_vault/play_job.sh
#   WARM=1 sbatch ...   (the walking policy, converted, before any box training)
#SBATCH --job-name=box-vault-video
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gres=shard:rtx_3090:12288,tmpdisk:102400
#SBATCH --time=00:45:00
#SBATCH --output=box-vault-video-%j.out
set -euo pipefail

export BOX="${BOX:-0.2}"
REPO="$HOME/pioneer_humanoid"
cd "$REPO"
# CKPT is relative to the repo; default: the most recently saved one
export WARM="${WARM:-}"
if [ -n "$WARM" ]; then
  export CKPT=outputs/rl/box_vault_warm_start.pt      # written inside the container
else
  export CKPT="${CKPT:-$(ls -t outputs/rl/pioneer_box_vault/*/model_*.pt | head -1)}"
  [ -f "$CKPT" ] || { echo "no checkpoint at $REPO/$CKPT"; exit 1; }
fi
echo "checkpoint: $CKPT, box height: $BOX m"
VIDEO_DIR="outputs/rl/box_vault_videos/${SLURM_JOB_ID}"
export VIDEO_DIR

slurm-start-dockerd.sh
export DOCKER_HOST=unix:///tmp/run/docker.sock

docker run --rm --gpus all --network host --ipc host \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e HUMANOID_ROOT=/workspace/humanoid -e PYTHONUNBUFFERED=1 \
  -e CKPT -e WARM -e VIDEO_DIR -e BOX_HEIGHT="$BOX" \
  -v "$REPO:/workspace/humanoid" \
  --entrypoint bash nvcr.io/nvidia/isaac-lab:2.3.2 \
  -c '
set -e
ISAACLAB=/workspace/isaaclab/isaaclab.sh
for p in pioneer_humanoid simulation/humanoid_rl simulation/humanoid_rl_tasks; do
  $ISAACLAB -p -m pip install --no-deps --no-build-isolation -q -e /workspace/humanoid/src/$p
done
cd /workspace/humanoid
if [ -n "$WARM" ]; then $ISAACLAB -p tools/box_vault/warm_start.py; fi
PLAY_VIDEO_DIR="/workspace/humanoid/$VIDEO_DIR" $ISAACLAB -p src/simulation/humanoid_rl/humanoid_rl/scripts/play.py \
  --task=Isaac-BoxVault-PioneerHumanoid-Play-v0 --headless --video --video_length 400 \
  --checkpoint "/workspace/humanoid/$CKPT"
'

# Isaac can exit 0 after a Python error, so only a video counts as a pass
find "$REPO/$VIDEO_DIR" -name "*.mp4" | grep .
