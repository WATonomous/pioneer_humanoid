#!/usr/bin/env bash
# Submit from the repository root. Set SETUP_ENV=1 on the first run.
#SBATCH --job-name=pioneer-rubiks-pi05
#SBATCH --output=slurm-pi05-%j.out
#SBATCH --error=slurm-pi05-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --gres=gpu:rtx_3090:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

TRAIN_STORAGE="${TRAIN_STORAGE:-/mnt/wato-drive2/$USER/pioneer-training}"
VENV_DIR="${VENV_DIR:-$TRAIN_STORAGE/venv-lerobot070}"
OUTPUT_DIR="${OUTPUT_DIR:-$TRAIN_STORAGE/runs/pi05-$SLURM_JOB_ID}"
export HF_HOME="$TRAIN_STORAGE/huggingface"
export UV_CACHE_DIR="$TRAIN_STORAGE/uv-cache"
export UV_PYTHON_INSTALL_DIR="$TRAIN_STORAGE/uv-python"
export TMPDIR="$TRAIN_STORAGE/tmp-$SLURM_JOB_ID"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$TMPDIR" "$(dirname "$OUTPUT_DIR")"

if [[ "${SETUP_ENV:-0}" == 1 ]]; then
  if command -v uv >/dev/null; then
    uv_bin="$(command -v uv)"
  else
    bootstrap="$TRAIN_STORAGE/uv-bootstrap"
    python3 -m venv "$bootstrap"
    PIP_CACHE_DIR="$TRAIN_STORAGE/pip-cache" "$bootstrap/bin/python" -m pip install uv
    uv_bin="$bootstrap/bin/uv"
  fi
  "$uv_bin" venv --allow-existing --python 3.12 "$VENV_DIR"
  "$uv_bin" pip install --python "$VENV_DIR/bin/python" --index https://download.pytorch.org/whl/cu126 \
    'torch==2.10.0+cu126' 'torchvision==0.25.0+cu126'
  "$uv_bin" pip install --python "$VENV_DIR/bin/python" 'lerobot[pi,training]==0.7.0' 'mujoco==3.17.0'
  "$uv_bin" pip check --python "$VENV_DIR/bin/python"
  "$uv_bin" pip freeze --python "$VENV_DIR/bin/python" > "$TRAIN_STORAGE/requirements-pi05-resolved.txt"
fi

python="$VENV_DIR/bin/python"
if [[ ! -x "$python" ]]; then
  echo 'π₀.₅ environment missing. Submit once with SETUP_ENV=1.' >&2
  exit 1
fi
nvidia-smi

dataset_args=(--dataset.repo_id="${DATASET_REPO_ID:-learning-law/pioneer_v1_left_arm_rubiks_cube}")
if [[ -n "${DATASET_ROOT:-}" ]]; then
  dataset_args+=(--dataset.root="$DATASET_ROOT")
fi
"$python" - <<'CHECK'
from importlib.metadata import version

import torch

assert version("lerobot") == "0.7.0", "Use the π₀.₅ environment with LeRobot 0.7.0"
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "Training requires a CUDA GPU with BF16 support"
CHECK

tokenizer="$TRAIN_STORAGE/tokenizers/paligemma"
base="$TMPDIR/pi05_base"
"$python" scripts/training/prepare_rubiks_pi05.py --output "$base" --tokenizer "$tokenizer"

"$python" -m lerobot.scripts.lerobot_train \
  "${dataset_args[@]}" \
  --dataset.video_backend=pyav \
  --policy.type=pi05 \
  --policy.pretrained_path="$base" \
  --policy.text_tokenizer_name="$tokenizer" \
  --policy.dtype=bfloat16 \
  --policy.train_expert_only=true \
  --policy.gradient_checkpointing=true \
  --policy.use_relative_actions=false \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir="$OUTPUT_DIR" \
  --steps="${STEPS:-3000}" \
  --batch_size="${BATCH_SIZE:-2}" \
  --num_workers="${NUM_WORKERS:-4}" \
  --save_freq="${SAVE_FREQ:-1000}" \
  --log_freq="${LOG_FREQ:-50}" \
  --seed=1000 \
  --trackio.enable=false

checkpoint="$OUTPUT_DIR/checkpoints/last/pretrained_model"
test -s "$checkpoint/model.safetensors"
test -s "$checkpoint/policy_preprocessor.json"
test -s "$checkpoint/policy_postprocessor.json"
echo "Training completed; checkpoint: $checkpoint"
