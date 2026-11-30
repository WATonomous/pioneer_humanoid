#!/usr/bin/env bash
# From the repo root: sbatch scripts/training/eval_watcloud_rubiks_pi05.slurm <pretrained_model> [evaluator options]
#SBATCH --job-name=pioneer-rubiks-pi05-direct
#SBATCH --output=slurm-rubiks-pi05-direct-%j.out
#SBATCH --error=slurm-rubiks-pi05-direct-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:rtx_3090:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ $# == 0 || ! -s "$1/model.safetensors" ]]; then
  echo 'Pass the local π₀.₅ pretrained_model directory, followed by evaluator options.' >&2
  exit 1
fi
checkpoint="$(realpath "$1")"
shift

TRAIN_STORAGE="${TRAIN_STORAGE:-/mnt/wato-drive2/$USER/pioneer-training}"
VENV_DIR="${VENV_DIR:-$TRAIN_STORAGE/venv-lerobot070}"
RESULTS="$TRAIN_STORAGE/eval/pi05-direct-$SLURM_JOB_ID"
SOURCE="$RESULTS/sim-source"
SIM_REVISION=66b5961d07b0c0706441f3f6ce5952d3fc1862f5
SIM_REPO="${SIM_REPO:-$PWD}"
if ! git -C "$SIM_REPO" cat-file -e "$SIM_REVISION^{commit}" 2>/dev/null; then
  printf 'Fetch the recording-era simulator before submitting: git fetch --no-tags origin %s\n' "$SIM_REVISION" >&2
  exit 1
fi
mkdir -p "$SOURCE" "$RESULTS/tmp"
git -C "$SIM_REPO" archive "$SIM_REVISION" src/robot_learning src/pioneer_humanoid \
  src/simulation/mujoco_scenes assets/pioneer_bimanual_arm/meshes \
  assets/pioneer_bimanual_arm/urdf assets/props/lightbox_mujoco | tar -x -C "$SOURCE"
export PYTHONPATH="$SOURCE/src/robot_learning:$SOURCE/src/pioneer_humanoid:$SOURCE/src/simulation/mujoco_scenes"
export TMPDIR="$RESULTS/tmp"
export HF_HOME="$TRAIN_STORAGE/huggingface" MUJOCO_GL=egl OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
printf 'Simulator revision %s\nResults directory %s\n' "$SIM_REVISION" "$RESULTS/rollouts"
exec "$VENV_DIR/bin/python" scripts/training/eval_rubiks_pi05.py \
  --policy "$checkpoint" --output "$RESULTS/rollouts" "$@"
