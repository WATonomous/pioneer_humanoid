#!/bin/bash
# Train or record the box climbing tracker (needs the clip from prep_clip.py in outputs/box_vault/motions/ref_D_heights).
#   ITERS=8000 sbatch --time=14:00:00 ~/pioneer_humanoid/tools/box_vault/track_job.sh
#   FROM=outputs/rl/pioneer_box_track/<run>/model_999.pt ... continues
#   TASK=BoxFree FROM=<tracking checkpoint> ... loosens the climb from the reference (free_env_cfg)
#   TASK=BoxRandom FROM=<loosened checkpoint> ... random start positions and box depths (random_env_cfg)
#   TASK=BoxStudent FROM=<BoxRandom checkpoint> ... distils it into a policy without the clip inputs (student_env_cfg)
#   TASK=BoxStudentRL FROM=<BoxStudent checkpoint> CRITIC=<BoxRandom checkpoint> ... PPO on the student
#     (student_rl_env_cfg); to continue such a run, give FROM alone
#     video: BOX_PLAY_DEPTH=0.9 BOX_PLAY_START="-0.4,0.3,0.3" pick the depth and the start offset
#   RESUME=<run folder under outputs/rl/<experiment>> CKPT=model_N.pt ... resumes it, optimizer and iteration count too
#   PLAY=1 [CKPT=...] [BOX_PLAY_CLIP="0 3 6"] sbatch --time=00:45:00 ...   (video, newest checkpoint; box: highest)
#SBATCH --job-name=box-track
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=shard:rtx_3090:12288,tmpdisk:102400
#SBATCH --time=00:30:00
#SBATCH --output=box-track-%j.out
set -euo pipefail

export ITERS="${ITERS:-5}" ENVS="${ENVS:-4096}" FROM="${FROM:-}" PLAY="${PLAY:-}" CKPT="${CKPT:-}" JOB="$SLURM_JOB_ID" BOX_PLAY_CLIP="${BOX_PLAY_CLIP:--1}"
export RESUME="${RESUME:-}"
export CRITIC="${CRITIC:-}" TASK="${TASK:-BoxTrack}" MAX_STD="${MAX_STD:-1.0}"   # MAX_STD: cap on the action noise
export BOX_PLAY_DEPTH="${BOX_PLAY_DEPTH:-}" BOX_PLAY_START="${BOX_PLAY_START:-}"
case "$TASK" in BoxTrack) EXP=pioneer_box_track ;; BoxFree) EXP=pioneer_box_free ;; BoxRandom) EXP=pioneer_box_random ;; BoxStudent) EXP=pioneer_box_student ;; BoxStudentRL) EXP=pioneer_box_student_rl ;; BoxStudentStand) EXP=pioneer_box_student_stand ;; BoxStudentRest|BoxStudentSafe) EXP=pioneer_box_student_rest ;; *) echo "unknown TASK $TASK"; exit 1 ;; esac
REPO="${REPO:-$HOME/pioneer_humanoid}"
cd "$REPO"
[ -f outputs/box_vault/motions/ref_D_heights/box.json ] || { echo "no clip in outputs/box_vault/motions/ref_D_heights"; exit 1; }
mkdir -p outputs/rl
START="outputs/rl/.box_track_start_${SLURM_JOB_ID}"
touch "$START"
if [ -n "$PLAY" ] && [ -z "$CKPT" ]; then export CKPT="$(ls -t outputs/rl/$EXP/*/model_*.pt | head -1)"; fi

slurm-start-dockerd.sh
export DOCKER_HOST=unix:///tmp/run/docker.sock

docker run --rm --gpus all --network host --ipc host \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=N -e NVIDIA_DRIVER_CAPABILITIES=all \
  -e HUMANOID_ROOT=/workspace/humanoid -e PYTHONUNBUFFERED=1 \
  -e MAX_STD -e BOX_PLAY_DEPTH -e BOX_PLAY_START \
  -e RESUME -e ITERS -e ENVS -e FROM -e PLAY -e CKPT -e JOB -e BOX_PLAY_CLIP -e TASK -e CRITIC \
  -v "$REPO:/workspace/humanoid" \
  --entrypoint bash nvcr.io/nvidia/isaac-lab:2.3.2 \
  -c '
set -e
ISAACLAB=/workspace/isaaclab/isaaclab.sh
for p in pioneer_humanoid simulation/humanoid_rl simulation/humanoid_rl_tasks; do
  $ISAACLAB -p -m pip install --no-deps --no-build-isolation -q -e /workspace/humanoid/src/$p
done
cd /workspace/humanoid
S=src/simulation/humanoid_rl/humanoid_rl/scripts
if [ -n "$PLAY" ]; then
  for c in $BOX_PLAY_CLIP; do
    BOX_PLAY_CLIP=$c PLAY_VIDEO_DIR="/workspace/humanoid/outputs/rl/box_vault_videos/$JOB/clip$c" $ISAACLAB -p $S/play.py \
      --task=Isaac-$TASK-PioneerHumanoid-Play-v0 --headless --video --video_length 560 --checkpoint "/workspace/humanoid/$CKPT"
  done
else
  WARM_ARGS=""
  if [ -n "$CRITIC" ]; then             # a distilled student has no critic: make a PPO checkpoint of the two
    $ISAACLAB -p tools/box_vault/student_to_ppo.py --student "$FROM" --teacher "$CRITIC" --out "outputs/rl/warm_$JOB.pt"
    FROM="outputs/rl/warm_$JOB.pt"
  fi
  if [ "$TASK" = BoxStudent ]; then      # distillation: FROM is the teacher; there is no critic or trained noise
    WARM_ARGS="--warm_start_checkpoint $FROM"
  else
    if [ -n "$FROM" ]; then WARM_ARGS="--warm_start_checkpoint $FROM --critic_warmup 50"; fi
    WARM_ARGS="$WARM_ARGS --max_noise_std $MAX_STD"
    if [ -n "$RESUME" ]; then WARM_ARGS="--resume True --load_run $RESUME --checkpoint $CKPT --max_noise_std $MAX_STD"; fi
  fi
  $ISAACLAB -p $S/train.py --task=Isaac-$TASK-PioneerHumanoid-v0 --headless --num_envs "$ENVS" \
    --max_iterations "$ITERS" $WARM_ARGS
fi
'

# Isaac can exit 0 after a Python error, so only a saved file counts as a pass
if [ -n "$PLAY" ]; then find "outputs/rl/box_vault_videos/$SLURM_JOB_ID" -name "*.mp4" | grep .
else find "outputs/rl/$EXP" -name "model_*.pt" -newer "$START" | grep . >/dev/null \
  && echo "TRAINING SAVED A CHECKPOINT" || { echo "FAILED: no checkpoint; look for the Traceback above"; exit 1; }
fi
