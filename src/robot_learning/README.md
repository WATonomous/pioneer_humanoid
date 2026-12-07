# Robot learning: record datasets, train policies

Teleoperate the Pioneer arms, record the demos as a **LeRobot** dataset, train a policy (ACT, SmolVLA, pi0.5, …) on it and run evals.

**The robot is `pioneer_bimanual_arm_8dof`** (7-DoF + gripper per arm), in MuJoCo, Isaac and on the real arm: one
schema for all three. Datasets of the old 6-DoF arms (`pioneer_v1_*`, 7 values per arm) do not fit it. The Quest VR teleop (`src/teleop/quest_controller_teleop`) records both 8dof arms with `--record`
(right B starts / saves a take): see its README.

## 1. Collect demos

Add `--record` to a teleop. The default (8dof arms, MuJoCo, runs on a laptop):

```bash
src/teleop/quest_controller_teleop/start_quest.sh --scene bowling --record --task_description "stand the bottles up"
python3 src/teleop/pioneer_leader_arm_teleop/pioneer_leader_arm_teleop.py --scene peg_insert --record   # leader arm; macOS: mjpython
```

| Teleop | Start a take | Save it (scene resets) | Discard |
|--------|--------------|------------------------|---------|
| Quest | right B (or 7) | right B (or 8) | left Y (or 9) |
| Leader, MuJoCo | 7 | 8 | 9 |
| Leader, Isaac | S | N | D (R resets) |

Isaac (simulation_isaac container):

```bash
/workspace/isaaclab/isaaclab.sh -p pioneer_leader_arm_teleop.py --target isaac --scene vial_rack --record \
  --task_description "put the vial in the rack" --num_episodes 20
```

More: the [Quest](../teleop/quest_controller_teleop/README.md) and
[leader](../teleop/pioneer_leader_arm_teleop/README.md) READMEs. Output: `<repo>/datasets/<dataset>/sim/` (later
sessions append).

## 2. Data contract

25 fps. Per frame:

| Field | Content |
|-------|---------|
| `observation.state` | measured joint positions + gripper closure (0 open … 1 closed) |
| `action` | commanded joint targets + gripper command |
| `observation.images.<name>` | 640×480 RGB: `ego` + the wrists of the arms recorded |
| `task` | `--task_description` |

**8dof arms (default)**, `config/pioneer_8dof_dataset_schema.yaml`: **8 values** per arm, left first:
`shoulder_pitch`, `shoulder_roll`, `shoulder_yaw`, `elbow`, `forearm_roll`, `wrist_pitch`, `wrist_yaw` (rad),
`gripper`. Datasets `pioneer_8dof_left_arm` / `_right_arm` / `_bimanual` (the Quest records `_bimanual`).

`evaluate.py` (MuJoCo) runs 8dof policies only (8 actions). Camera poses: `pioneer_humanoid/arm_8dof_params.py`.

## 3. Train

In the `simulation_isaac` container, you can train a end2end policy with methods like ACT like listed below or use any other method to push for a high eval success rate:

```bash
train-policy \
  --dataset.repo_id=humanoid/pioneer_8dof_left_arm \
  --dataset.root=/workspace/humanoid/datasets/pioneer_8dof_left_arm/sim \
  --policy.type=act \
  --policy.push_to_hub=false \
  --policy.device=cuda \
  --output_dir=/workspace/humanoid/outputs/train/pioneer_act
```

Flag pitfalls (`--steps`, not epochs; always `--policy.push_to_hub=false` for local runs) are listed in the [SO101 README](../simulation/so101_vial_task/README.md), which uses the same command.

**Pioneer-1** (`pioneer1`, [`humanoid_robot_learning/policies/pioneer1`](humanoid_robot_learning/policies/pioneer1)) is our policy model (the model, not the robot): language-conditioned, for picking the object an instruction names. A DINOv3 ViT-B/16 encodes every camera. The scene camera gives all of its patch tokens, the wrist cameras a 7x7 pooled grid. The instruction's frozen CLIP text features join them through FiLM and as word tokens, and two fusion layers let each patch attend to the words. The action head is a flow-matching transformer (adaLN-Zero) that cross-attends to this context, trained with real-time chunking. At run time it plans 32 actions, executes 16, and starts the next chunk from the 6 actions it had planned next (`n_action_steps`, `replan_prefix`). 256M parameters, 193M trained. DINOv3 is gated on Hugging Face: request access on [its page](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) first. Install with `pip install -e .[pioneer1]` and train with:

```bash
python -m humanoid_robot_learning.train --policy.type=pioneer1 --policy.device=cuda --policy.push_to_hub=false \
  --dataset.repo_id=<repo> --dataset.root=<dataset> --dataset.video_backend=pyav \
  --batch_size=32 --steps=60000 --save_freq=10000 --output_dir=<run>
```

On 600 synthetic tabletop-pick demos (two objects on the table, "put the <object> in the bowl"; the scene comes in a follow-up PR) it succeeds in **70% of sim episodes on unseen layouts** (140/200 at 40k steps with the defaults; 60k is no better; 0.37 s/step on an L40S, batch 32); checkpoint [`wilsonchenghy/pioneer1-tabletop-pick`](https://huggingface.co/wilsonchenghy/pioneer1-tabletop-pick), private for now). Two inference defaults get it there:

- **Replan every 16 actions, keeping the next 6 planned actions** (`n_action_steps=16`, `replan_prefix=6`): 165/300 vs 136/300 for whole 32-action chunks. It reacts to what it sees twice as often, and the kept actions make each new chunk continue the motion already under way (the model is trained for this with real-time chunking). Replanning without them breaks the motion: 12/100 every 8 actions.
- **Trained weights, no EMA** (`ema_decay=0`): 140/200 vs 111/200 (better on 34 layouts, worse on 5). Most likely the averaged weights blur the choice between options (which object, when to close), so the arm hesitates.

**vs π0.5:** a full π0.5 fine-tune (3.6B, pretrained; [`wilsonchenghy/pi05-full-finetune-tabletop-pick`](https://huggingface.co/wilsonchenghy/pi05-full-finetune-tabletop-pick), private) on the same demos scores 154/200 on the same layouts (better on 37, worse on 23, p≈0.09, so not clearly better). Pioneer-1 is 14× smaller: it trains on a 16 GB GPU and fits onboard (Jetson-class); π0.5 needs an 80 GB GPU to fine-tune.

Most failures never grasp (the arm stalls near its start) or take the other object; few drop it on the way. The CLIP-encoder version picks the named object in 99.6% of paired layouts. The likely limit is the data: the scripted-expert demos never retry or correct, and longer training doesn't help. If memory is short, `--policy.grad_checkpoint=true` recomputes the encoder and fusion layers in the backward pass (same result, about half the memory).

**pi0.5** trains through LeRobot's own pi0.5 (LeRobot 0.7, `pip install 'lerobot[pi,training]==0.7.0'`, Python ≥ 3.12)
with the same entry point. Fine-tune from `lerobot/pi05_base`, training only the action expert (the VLM stays frozen).
Works for any dataset in the schema's format (one arm or both).

Relative actions (optional, recommended; LeRobot's default is absolute) need relative action stats (first command); for absolute, skip it and drop `--policy.use_relative_actions=true`.
`--steps`, `--batch_size` and `--save_freq` below are examples: pick them for your GPU.

```bash
DATA=datasets/<dataset>/sim     # e.g. datasets/pioneer_8dof_left_arm/sim
lerobot-edit-dataset --repo_id humanoid/<dataset> --root $DATA --new_root ${DATA}_relstats \
  --operation.type recompute_stats --operation.relative_action true --operation.chunk_size 50
python -m humanoid_robot_learning.train --dataset.repo_id=humanoid/<dataset> --dataset.root=${DATA}_relstats \
  --policy.path=lerobot/pi05_base --policy.train_expert_only=true --policy.use_relative_actions=true \
  --policy.gradient_checkpointing=true --policy.push_to_hub=false --policy.device=cuda \
  --steps=6000 --batch_size=8 --save_freq=2000 --output_dir=outputs/train/pi05_<task>
```

Success rate of any checkpoint on a MuJoCo scene that defines `success` or multi-step `progress`. Select the checkpoint’s arm layout with `--arms left`, `right`, or `bimanual`. It prints a 95% interval: 40 episodes tell 35% from 65% (about ±15 points); comparing 60% with 70% needs about 400. Use layout seeds the training demos did not (`--seed`; the synthetic demos start at 0).

```bash
python -m humanoid_robot_learning.sim.evaluate --scene peg_insert --policy <run>/checkpoints/last/pretrained_model \
  --episodes 40 --seed 1000 --video_dir eval_videos
```

### Paired π0.5 motion benchmark

Use a task-trained π0.5 checkpoint with the scene's arm layout, camera names and control rate. The benchmark trains a success-only PPO residual on the frozen π0.5 policy, then fine-tunes a copy with a wrist and joint travel penalty. By default it scales the penalty using successful development rollouts in that scene. It selects the reduced residual and its blend with the normal residual on 24 development starts.

Use `--training-layout-count` to sample PPO episodes from a fixed pool of training layouts with seeds at or above 100000. This lets both training phases reuse the frozen π0.5 commands when one absolute-action chunk spans the episode. Development and held-out layouts use independent seed ranges below 100000.

Use `--motion-dense-fraction` to charge some of the travel penalty on the steps where the arm moves. Use `--motion-reversal-damping` to attenuate alternating arm commands in the reduced policy while preserving its gripper command.
To retune the reduced policy, use `--benchmark-normal-run <previous-output>` with the same frozen checkpoint and simulator settings. The trainer copies the trained normal checkpoint into the new output, scores it on development starts, and trains a new reduced checkpoint. Use `--motion-gains` to test smaller corrections and new held-out seeds when outcomes from earlier evaluations informed the retune.

To tune blend or reversal damping with both sets of weights already trained, use `--benchmark-rescore-run <previous-output>` with a complete benchmark report. The trainer reuses the normal and reduced checkpoints and their original reward settings. Set `--eval-seed` and `--fresh-seed` to ranges that have not appeared in the run's earlier evaluations.

```bash
sbatch --time=08:00:00 src/robot_learning/scripts/train_watcloud_residual_ppo.slurm "$checkpoint" \
  --scene peg_insert --arms left --benchmark-pair
```

For multiple scenes, make a JSON manifest keyed by scene with `checkpoint`, `arms`, `fps`, and `max_seconds` in each entry. The submit script checks the π0.5 checkpoint and arm layout, prints scenes missing from the manifest, and pins one simulator revision for the jobs. Omit `--submit` to review the commands first.

```bash
python src/robot_learning/scripts/submit_pi05_motion_benchmark.py pi05-scenes.json --submit
```

Both policies must reach at least 10% success on the 24 development starts and on each of the two held-out suites of 40 matched starts. That requires 3 development successes and 4 successes per held-out suite. Every normal-policy success must be preserved. On those successful starts, at least one mean travel metric must decrease and neither may increase. The result records both trained checkpoints, the blend, and the outcomes by seed, including when the trainer exits with a failed benchmark.

Run the job for every scored scene, then pass all nine `benchmark.json` files to the suite checker. It recomputes the comparisons and exits with status 1 if any scene is missing or fails.

```bash
python src/robot_learning/scripts/check_pi05_motion_benchmark.py <reports>/*/benchmark.json
```

### Residual PPO in MuJoCo

Run the trainer on any registered scene with a success or progress hook. Match the scene and arm layout to the frozen LeRobot checkpoint. The trainer learns a bounded correction to each command and uses scene progress when available. Use `--task` to override a language-conditioned checkpoint’s task instruction.

```bash
checkpoint=/path/to/pretrained_model
sbatch src/robot_learning/scripts/train_watcloud_residual_ppo.slurm "$checkpoint" \
  --scene peg_insert --arms left --optimize-motion=selection
```

Omit `--optimize-motion` to train and select by task success. Use the flag alone for travel-aware selection,
`--optimize-motion=reward` for a travel deduction on success that is linear through 0.20 and smoothly approaches 0.25, or
`--optimize-motion=both` for both. All motion modes keep every frozen-policy success on the development layouts.
Travel-aware selection also requires lower average wrist or joint travel and no increase in the other measure on
the layouts both policies solve. Success count ranks eligible checkpoints first.

`results.json` records the development choice as `selected_residual` and the outcome of the two paired held-out
checks as `recommended_residual`. In motion modes, both held-out suites must pass the success and travel checks
for a residual recommendation. If a suite has zero frozen-policy successes, it requires a new success and
reports travel as unavailable. A null residual means use the frozen policy. These checks apply to the tested
layouts. For staged training, use `--resume-from` with a residual from the same task and arm layout. For
bimanual policies, travel sums both wrists and all fourteen arm joints.

Choose layout seeds outside the demonstrations with `--development-seed`, `--eval-seed`, and `--fresh-seed`. Use `--max-seconds` for tasks that need a different episode budget.

Sim rollout for a flow-matching policy (pi0 / pi0.5 / SmolVLA) on the push-block scene, driven with Real-Time Chunking (`humanoid_robot_learning/deploy/rtc_driver.py`): [`scripts/pioneer_push_eval_rtc.py`](scripts/pioneer_push_eval_rtc.py). It drives the 8dof left arm and expects a checkpoint trained on `config/pioneer_8dof_dataset_schema.yaml` (8 values: 7 joints + gripper; an old 6-DoF arm checkpoint is refused); `--dry_run` runs it without one. **The VLA is not hooked up yet**: no real checkpoint has been run through it, and its schema, camera keys and action space (absolute vs delta) still need matching. See the `TODO(VLA)` block in the script.

```bash
/workspace/isaaclab/isaaclab.sh -p /workspace/humanoid/src/robot_learning/scripts/pioneer_push_eval_rtc.py \
  --policy_path <checkpoint> --num_episodes 10
```

## 4. Real arm (planned)

Not runnable yet. The plan is the same leader arm and the same schema, saved under `datasets/pioneer_8dof_left_arm/real/`:

- [#327](https://github.com/WATonomous/pioneer_humanoid/issues/327) — `pioneer_leader_arm_teleop.py --target real`: dry-run by default, `--live` to command the arm; adds the gripper command path.
- [#328](https://github.com/WATonomous/pioneer_humanoid/issues/328) — real demo recording (cameras, state from motor feedback). Still open there: a separate `humanoid-record` process, or `--target real --record`.

`humanoid-record` (ROS 2, `humanoid_robot_learning/recording/record.py`) records from `/arm/left/joint_targets`, the gripper motor feedback and the camera topics in the schema (`--cameras wrist_left` for now: `ego` has no real topic yet). Its write path can be tested with no robot:

```bash
pip install -e "src/robot_learning[record]"
humanoid-record --dry_run --sink lerobot,hdf5 --num_episodes 2 --episode_time_s 3
```

| Key | Effect |
|-----|--------|
| S | Start a take |
| N | Stop and save the take, then wait for S |
| D | Delete the last saved take (again to go further back; ignored while recording) |
| ESC | Quit (a take still recording is dropped) |

Each take is its own LeRobot dataset, `real/<session NNN>/take_NNN/`, so D deletes one folder. Combine takes (from one or more sessions) into one dataset before training; `--push_to_hub` also uploads it:

```bash
humanoid-merge-takes datasets/pioneer_8dof_left_arm/real/001 datasets/pioneer_8dof_left_arm/real/002 \
  --output datasets/pioneer_8dof_left_arm/real_merged [--push_to_hub <hf-user>/pioneer_8dof_left_arm]
```

`--sink` (`lerobot`, `hdf5`, or both) exists only on `humanoid-record`; the sim leader and keyboard teleop always write LeRobot.
