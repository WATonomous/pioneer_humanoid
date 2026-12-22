"""Make a box vault checkpoint that starts out as the whole-body walking policy. Needs only torch.

    python tools/box_vault/warm_start.py            # writes outputs/rl/box_vault_warm_start.pt

The actor's first 50 inputs and 12 outputs are the walking policy's (box_vault_env_cfg.py keeps that order). The new
inputs get zero weights and the new outputs (waist, neck, arms) are zero, so the policy first behaves as the walker.
The critic is new: the rewards differ.
"""
import argparse
from pathlib import Path

import torch

WALK_IN, BOX_IN = 50, 105      # 105 = 50 + base height 1 + box 3 + 17 upper joints x (position, velocity, last action)
WALK_OUT, BOX_OUT = 12, 29
HIDDEN = [256, 128, 128]       # both tasks' actor_hidden_dims
REPO = Path(__file__).resolve().parents[2]


def mlp(sizes):
    layers = []
    for i, (n_in, n_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        layers.append(torch.nn.Linear(n_in, n_out))
        if i < len(sizes) - 2:
            layers.append(torch.nn.ELU())
    return torch.nn.Sequential(*layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walk", default=REPO / "models/pioneer_whole_body_flat/model_2299.pt", type=Path)
    parser.add_argument("--out", default=REPO / "outputs/rl/box_vault_warm_start.pt", type=Path)
    args = parser.parse_args()

    walk = torch.load(args.walk, map_location="cpu", weights_only=False)["model_state_dict"]
    assert walk["actor.0.weight"].shape == (HIDDEN[0], WALK_IN), walk["actor.0.weight"].shape
    assert walk["actor.6.weight"].shape == (WALK_OUT, HIDDEN[-1]), walk["actor.6.weight"].shape

    actor = mlp([BOX_IN, *HIDDEN, BOX_OUT])
    critic = mlp([BOX_IN, *HIDDEN, 1])
    state = {f"actor.{k}": v.clone() for k, v in actor.state_dict().items()}
    state.update({f"critic.{k}": v.clone() for k, v in critic.state_dict().items()})

    state["actor.0.weight"].zero_()
    state["actor.0.weight"][:, :WALK_IN] = walk["actor.0.weight"]
    state["actor.0.bias"] = walk["actor.0.bias"].clone()
    for key in ("actor.2.weight", "actor.2.bias", "actor.4.weight", "actor.4.bias"):
        state[key] = walk[key].clone()
    for key in ("actor.6.weight", "actor.6.bias"):
        state[key].zero_()
        state[key][:WALK_OUT] = walk[key]

    walk_log_std = walk["log_std"] if "log_std" in walk else walk["std"].log()
    state["log_std"] = torch.full((BOX_OUT,), walk_log_std.mean().item())
    state["log_std"][:WALK_OUT] = walk_log_std

    # play.py also loads the optimizer: give it an unused Adam state of the right size
    params = [torch.nn.Parameter(v.clone()) for v in state.values()]
    checkpoint = {"model_state_dict": state, "optimizer_state_dict": torch.optim.Adam(params, lr=1.0e-3).state_dict(),
                  "iter": 0, "infos": None}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.out)
    print(f"wrote {args.out} from {args.walk}")


if __name__ == "__main__":
    main()
