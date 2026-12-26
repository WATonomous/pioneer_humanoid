# humanoid_rl_tasks

The Isaac Lab RL tasks: one folder per task under `humanoid_rl_tasks/` (`locomotion`, `inhand`, `push_block`, `pick_place`, `badminton`, `getup`, `reach`), each with its env config, rewards and gym registration. Importing the package registers every task. Train and play them with [`humanoid_rl`](../humanoid_rl).

Locomotion (`humanoid_rl_tasks/locomotion/`):
- [Pioneer walking](humanoid_rl_tasks/locomotion/config/pioneer/README.md): leg-only and whole-body Pioneer, flat and uneven ground, trained models, sim2sim in MuJoCo.
- [Old leg-only humanoid](humanoid_rl_tasks/locomotion/locomotion.md) (`config/pioneer_humanoid_v1`) and its [Onshape stair courses](humanoid_rl_tasks/locomotion/locomotion.md).

[Whole-body reaching](humanoid_rl_tasks/reach/README.md): the gripper humanoid stands and puts both hands on target points.

`scripts/` and `tests/`: checks for the old leg-only humanoid's locomotion tasks.
