# `models/`

Frozen RL policy baselines worth keeping across the team — checked in so they
travel with the repo.

| dir | task / gym id | notes |
|-----|---------------|-------|
| `push/` | `Isaac-Bimanual-Push-Block-v0` | teacher policy (`model_1499.pt`) for the vision-distillation run |
| `push_distill/` | `Isaac-Bimanual-Push-Block-Distill-v0` | distilled vision student (`student_699.pt`) |
| `pioneer_hand_cube/` | `Isaac-Repose-Cube-PioneerHand-v0` | in-hand reorientation (`model_6600.pt`) |
| `pioneer_humanoid_flat/` | `Isaac-Locomotion-Flat-PioneerHumanoid-v0` | flat-ground walking (`model_3900.pt`) |
| `pioneer_humanoid_rough/` | `Isaac-Locomotion-Rough-PioneerHumanoid-v0` | rough-terrain walking (`model_2999.pt`) |
| `pioneer_humanoid_getup/` | `Isaac-Getup-Recover-PioneerHumanoid-v0` | whole-body get-up from falls on the real motor limits with safety margins (`model_8398.pt`); running it also needs the retargeted motion clips and fall pool, which are not in git (`getup/TRAINING_NOTES.md`) |
| `pioneer_leg_only_flat/` | `Isaac-Locomotion-Flat-PioneerLegOnly-v0` | Pioneer leg-only humanoid, flat-ground walking (`model_2999.pt`) |
| `pioneer_whole_body_flat/` | `Isaac-Locomotion-Flat-PioneerWholeBody-v0` | Pioneer whole-body humanoid, flat-ground walking with arm swing (`model_2299.pt`) |
| `pioneer_leg_only_rough_blind/` | `Isaac-Locomotion-RoughBlind-PioneerLegOnly-v0` | Pioneer leg-only humanoid, blind walking on mild uneven ground, steps up to ~7 cm (`model_3999.pt`) |
| `pioneer_leg_only_rough_perceptive/` | `Isaac-Locomotion-RoughPerceptive-PioneerLegOnly-v0` | Pioneer leg-only humanoid with a height scan, full rough course; walks down stairs, does not climb them (`model_3500.pt`) |
| `pioneer_leg_only_rough_foothold/` | `Isaac-Locomotion-RoughFoothold-PioneerLegOnly-v0` | the same with foothold-conditioned perception (`model_3999.pt` + its foot predictor `foot_model_3505.pt`) |
| `pioneer_humanoid_stairs_foothold/` | `Isaac-Locomotion-StairsStraightFoothold-PioneerHumanoid-v0` | Pioneer whole-body humanoid on the Onshape straight staircase, foothold-conditioned perception, scripted arms (`model_599.pt` + its foot predictor `foot_model_2505.pt`) |
| `pioneer_whole_body_rough_foothold/` | `Isaac-Locomotion-RoughFoothold-PioneerWholeBody-v0` | Pioneer whole-body humanoid with arm swing, the same foothold task (`model_4500.pt` + `foot_model_3505.pt`); walks down stairs, climbs ~16% at 8-10 cm |
| `pioneer_whole_body_reach/` | `Isaac-Reach-PioneerWholeBody-v0` | Pioneer whole-body humanoid with grippers standing and reaching both hands to two points, 25 joints (`model_2999.pt`); ~0.4 cm hand error, 93% stay up under 0.5 m/s shoves |
| `badminton_shared_student_ppo/` | `Mjlab-Badminton-Shared-Student-PPO-Priv` | bimanual badminton receive on EKF perception (`model_11996.pt`): one single-arm policy drives whichever arm `badminton_shared_chooser/` picks; arms start at rest, grippers closed on a centred racket. 98.4% bank hits (chooser margin 1.0), hits split 49/51 right/left, 89% net clearance; the deployable one |
| `badminton_shared_chooser/` | `Mjlab-Badminton-Shared-Student-PPO` | its critic picks the arm from the robot's own observations (`model_11997.pt`); pass it as `--critic-task`/`--critic-checkpoint` |

**Live training runs go to `outputs/rl/<experiment>/` (gitignored; the badminton
tasks log to `src/simulation/badminton/logs/rsl_rl/<experiment>/`)** — `play.py`
with no `--checkpoint` loads the latest from there. Only promote a checkpoint
here when it's a baseline the team should share; keep it to one `.pt` per task.
