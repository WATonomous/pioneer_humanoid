#!/usr/bin/env bash
# From the repository root: sbatch src/robot_learning/scripts/train_watcloud_residual_ppo.slurm <pretrained_model> [trainer options]
#SBATCH --job-name=residual-ppo
#SBATCH --output=slurm-residual-ppo-%j.out
#SBATCH --error=slurm-residual-ppo-%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --gres=gpu:rtx_3090:1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
if [[ $# == 0 || ! -s "$1/model.safetensors" ]]; then
  echo 'Pass a local LeRobot pretrained_model directory matching the selected scene and arms.' >&2
  exit 1
fi
POLICY="$(realpath "$1")"
shift
TRAIN_STORAGE="${TRAIN_STORAGE:-/mnt/wato-drive2/$USER/pioneer-training}"
VENV_DIR="${VENV_DIR:-$TRAIN_STORAGE/venv-lerobot070}"
PYTHON="$VENV_DIR/bin/python"
RESULTS="$TRAIN_STORAGE/runs/residual-ppo-$SLURM_JOB_ID"
RL_DEPS="$RESULTS/rl-deps"
SIM_REVISION="$(git rev-parse "${TRAIN_SIM_REVISION:-HEAD}^{commit}")"
SOURCE="$RESULTS/sim-source"
SIM_DEPS="$RESULTS/python-deps"
export TMPDIR="$RESULTS/tmp"
export PIP_CACHE_DIR="$TRAIN_STORAGE/pip-cache"
export HF_HOME="$TRAIN_STORAGE/huggingface"
export TORCH_HOME="$TRAIN_STORAGE/torch"
export MUJOCO_GL=egl
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$SOURCE"

git archive "$SIM_REVISION" src/robot_learning src/pioneer_humanoid \
  src/simulation/mujoco_scenes assets/pioneer_bimanual_arm/meshes \
  assets/pioneer_bimanual_arm_8dof/meshes assets/pioneer_bimanual_arm_8dof/urdf \
  assets/props/lightbox_mujoco | tar -x -C "$SOURCE"
"$PYTHON" -m pip install --no-compile --target "$SIM_DEPS" \
  --constraint "$TRAIN_STORAGE/requirements-resolved.txt" \
  mujoco==3.17.0

# Keep PPO's Gymnasium requirement local and reuse LeRobot's installed CUDA build.
"$PYTHON" -m pip install --no-compile --target "$RL_DEPS" \
  --constraint "$TRAIN_STORAGE/requirements-resolved.txt" matplotlib==3.10.8
"$PYTHON" -m pip install --no-compile --no-deps --target "$RL_DEPS" \
  stable-baselines3==2.7.0 gymnasium==1.2.3
export PYTHONPATH="$SOURCE/src/robot_learning:$SOURCE/src/pioneer_humanoid:$SOURCE/src/simulation/mujoco_scenes:$RL_DEPS:$SIM_DEPS"
echo "Frozen policy: $POLICY"
echo "Simulator revision: $SIM_REVISION"
trainer_args=(--policy "$POLICY")
if [[ -n "${RL_WRIST_COST_PER_CM:-}" ]]; then
  trainer_args+=(--wrist-cost-per-cm "$RL_WRIST_COST_PER_CM")
fi
if [[ -n "${RL_JOINT_COST_PER_RAD:-}" ]]; then
  trainer_args+=(--joint-cost-per-rad "$RL_JOINT_COST_PER_RAD")
fi
trainer="$SOURCE/src/robot_learning/scripts/train_residual_ppo.py"
"$PYTHON" -u "$trainer" "${trainer_args[@]}" "$@" --output "$RESULTS/smoke" --smoke
"$PYTHON" -u "$trainer" "${trainer_args[@]}" \
  --steps "${RL_STEPS:-24576}" --save-every "${RL_SAVE_EVERY:-8192}" "$@" --output "$RESULTS"
echo "Residual models and evaluation: $RESULTS"
