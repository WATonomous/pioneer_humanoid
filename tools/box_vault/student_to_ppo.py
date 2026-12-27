"""Make the PPO checkpoint that fine-tuning starts from: the distilled student as the actor, the teacher's critic (it
sees the same observations) and the teacher's action noise. No Isaac Sim needed.

    $ISAACLAB -p tools/box_vault/student_to_ppo.py --student <distill model.pt> --teacher <PPO model.pt> --out <path>
"""
import argparse

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--student", required=True)
parser.add_argument("--teacher", required=True)
parser.add_argument("--out", required=True)
args = parser.parse_args()

student = torch.load(args.student, map_location="cpu", weights_only=False)["model_state_dict"]
teacher = torch.load(args.teacher, map_location="cpu", weights_only=False)["model_state_dict"]

state = {k: v for k, v in teacher.items() if not k.startswith(("actor.", "actor_obs_normalizer."))}
for old, new in (("student.", "actor."), ("student_obs_normalizer.", "actor_obs_normalizer.")):
    found = {new + k[len(old):]: v for k, v in student.items() if k.startswith(old)}
    if not found:
        raise KeyError(f"no '{old}' weights in {args.student}: {sorted(student)[:8]}")
    state.update(found)

torch.save({"model_state_dict": state, "iter": 0, "infos": None}, args.out)
noise = [k for k in ("log_std", "std") if k in state]
print(f"saved {args.out}: actor from the student, critic from the teacher, noise {noise}: "
      f"{[round(float(state[k].mean()), 3) for k in noise]}")
