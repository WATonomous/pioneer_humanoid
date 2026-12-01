"""RECAP value function on camera images + arm joints + step instruction (recap/image_encoders.py), trained like recap/value.py.

    python -m humanoid_robot_learning.recap.value_image --encoder dinov3 --dataset datasets/recap/two_r4_all --max_s 90 \\
        --out outputs/recap/value_dinov3_r4 --compare outputs/recap/value_r4/value.pt --scene drawer_stow_two --values

--encoder dinov3 (frozen DINOv3 + small transformer reader) or gemma3 (frozen Gemma 3 SigLIP + Gemma 3 270M, after pi*0.6).
Frames are decoded from the dataset's videos every time (LeRobotDataset, pyav): nothing is cached, so a value is always
computed from the dataset as it is now. Returns, loss and the held-out episode split are recap/value.py's (same --seed:
same held-out episodes), so --compare scores the sim-state MLP value on the same held-out frames. Held-out metrics:
cross-entropy, MAE and bias on rollout successes / failures, success AUC from the value at 10 / 15 / 20 s.
--values also writes the value of every frame (dataset index order) to <out>/values.npy, for labelling.

Writes <out>/value_image.pt (trained weights + args), metrics.json and, with --values, values.npy.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from humanoid_robot_learning.recap import value as VF
from humanoid_robot_learning.recap.data import episode_table, mc_returns, read_dataset_frames, return_steps
from humanoid_robot_learning.recap.image_encoders import BACKBONE_PREFIX, ENCODERS

EVAL_FRAMES = 2048          # fixed held-out sample for picking the best step
SCORE_SAMPLE = 8192         # random held-out frames for MAE / bias (plus every rollout frame at 10 / 15 / 20 s)


def frame_table(root: Path, max_s: float, fail_s: float | None, fps: int):
    """Per dataset frame (index order): episode, frame, source, success, normalised MC return; and the joint states."""
    import pandas as pd

    data = read_dataset_frames(root)
    lengths = data.groupby("episode_index").size().to_dict()
    eps = episode_table(root, lengths)
    steps = return_steps(fps, max_s, fail_s)
    ret = np.concatenate([mc_returns(lengths[e], bool(eps.loc[e, "success"]), *steps) for e in sorted(lengths)])
    table = pd.DataFrame({"index": data["index"].to_numpy(), "episode": data["episode_index"].to_numpy(),
                          "frame": data["frame_index"].to_numpy(), "task": data["task_index"].to_numpy(), "returns": ret})
    table["source"] = table.episode.map(eps["source"]).to_numpy()
    table["success"] = table.episode.map(eps["success"]).astype(bool).to_numpy()
    table["truncated"] = table.episode.map(eps["truncated"]).astype(bool).to_numpy()   # no return: no value target
    order = np.argsort(table["index"].to_numpy())
    states = np.stack([np.asarray(v, np.float32) for v in data["observation.state"]])[order]
    return table.iloc[order].reset_index(drop=True), states


def loader(dataset, indices: np.ndarray, args, shuffle: bool, seed: int = 0):
    sampler = torch.utils.data.SubsetRandomSampler(indices, generator=torch.Generator().manual_seed(seed)) if shuffle else indices
    return torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=args.workers,
                                       drop_last=shuffle)


@torch.no_grad()
def predict(model, dataset, rows: np.ndarray, args) -> np.ndarray:
    model.eval()
    support, out = torch.linspace(-1.0, 0.0, VF.BINS, device="cuda"), []
    for k, b in enumerate(loader(dataset, rows, args, shuffle=False)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b)
        out.append((torch.softmax(logits.float(), -1) @ support).cpu())
        if k % 500 == 0 and len(rows) > 100_000:
            print(f"[VALUE_IMAGE] values: {k * args.batch_size} / {len(rows)} frames", flush=True)
    return torch.cat(out).numpy()


@torch.no_grad()
def held_out_ce(model, dataset, rows: np.ndarray, targets: torch.Tensor, args) -> float:
    model.eval()
    total = 0.0
    for b in loader(dataset, rows, args, shuffle=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(b).float()
        total += VF.cross_entropy(logits, targets[b["index"].long()].to(logits.device)).item() * len(logits)
    return total / len(rows)


def optimizer(model, args):
    prefix = BACKBONE_PREFIX[args.encoder]
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in trained if not (prefix and n.startswith(prefix))], "lr": args.lr}]
    if prefix:
        groups.append({"params": [p for n, p in trained if n.startswith(prefix)], "lr": args.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    # 5% warm-up, at least 2 steps (OneCycleLR divides by the warm-up length minus one)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in groups], total_steps=args.steps,
                                                pct_start=max(0.05, 2.5 / args.steps))
    return opt, sched


def train(model, dataset, train_idx, eval_idx, targets, args) -> None:
    """AdamW on the cross-entropy; keeps the weights with the best held-out CE (recap/value.py's rule)."""
    opt, sched = optimizer(model, args)
    best, step, t0 = (math.inf, None), 0, time.time()
    while step < args.steps:
        for b in loader(dataset, train_idx, args, shuffle=True, seed=args.seed + step):
            model.train()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(b).float()
            loss = VF.cross_entropy(logits, targets[b["index"].long()].to(logits.device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % args.eval_every == 0 or step == args.steps:
                ce = held_out_ce(model, dataset, eval_idx, targets, args)
                if ce < best[0]:
                    best = (ce, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                print(f"[VALUE_IMAGE] step {step}: train CE {loss.item():.4f}, held-out CE {ce:.4f} ({time.time() - t0:.0f} s)", flush=True)
            if step >= args.steps:
                break
    model.load_state_dict(best[1])


def auc(y: np.ndarray, v: np.ndarray) -> float:
    from scipy.stats import rankdata

    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    rk = rankdata(v)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def score(table, rows: np.ndarray, values: np.ndarray, fps: int) -> dict:
    """Held-out metrics of `values` (one per row of `rows`, indices into table)."""
    t = table.iloc[rows]
    roll, succ, err = (t.source == "rollout").to_numpy(), t.success.to_numpy(), values - t.returns.to_numpy()
    out = {"mae_rollout": float(np.abs(err[roll]).mean()), "bias_success": float(err[roll & succ].mean()),
           "bias_failure": float(err[roll & ~succ].mean())}
    secs = t.frame.to_numpy() / fps
    for s in (10, 15, 20):
        k = roll & (np.abs(secs - s) < 0.5 / fps)
        out[f"auc_{s}s"] = auc(succ[k], values[k])
    return out


def mlp_values(path: str, root: Path, scene: str, rows: np.ndarray, args) -> np.ndarray:
    """recap/value.py's sim-state value on the same frames (dataset indices `rows`), for --compare."""
    from humanoid_robot_learning.recap.data import load_frames

    vf = VF.ValueFunction.load(path)
    frames = load_frames(root, scene, vf.config.robot, args.fps, args.max_s, args.fail_s)
    pos = {int(i): k for k, i in enumerate(frames.index)}
    return vf.value(frames.inputs[[pos[int(i)] for i in rows]])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog=__doc__.split("\n\n", 2)[2],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--encoder", choices=sorted(ENCODERS), required=True)
    p.add_argument("--dataset", required=True, help="LeRobot dataset with its recap/ sidecar (all data so far, merged)")
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--fps", type=int, default=25)
    p.add_argument("--max_s", type=float, default=40.0, help="rollout time limit (s)")
    p.add_argument("--fail_s", type=VF.fail_seconds, default=None, help="failure penalty C_fail (s; default --max_s) or 'clip', as recap/value.py")
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4, help="new layers (reader / projector, joints, query, head)")
    p.add_argument("--lr_backbone", type=float, default=2e-5, help="gemma3: the pretrained Gemma 3 text model")
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--val_frac", type=float, default=0.1, help="fraction of episodes held out (recap/value.py's split)")
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--workers", type=int, default=8, help="video-decoding data loader workers")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--values", action="store_true", help="also write values.npy: every frame's value (a full pass)")
    p.add_argument("--compare", default=None, metavar="VALUE_PT", help="also score this recap/value.py value on the same frames")
    p.add_argument("--scene", default=None, help="scene of the snapshots (needed by --compare)")
    g = p.add_argument_group("dinov3")
    g.add_argument("--dinov3_model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    g.add_argument("--dinov3_height", type=int, default=448)
    g.add_argument("--dinov3_width", type=int, default=592, help="448 x 592 keeps the cameras' 3:4 aspect")
    g.add_argument("--grid", type=int, default=4, help="patch tokens average-pooled to grid x grid per camera")
    g.add_argument("--width", type=int, default=256, help="reader width")
    g.add_argument("--layers", type=int, default=2, help="reader layers")
    g.add_argument("--dropout", type=float, default=0.1)
    g = p.add_argument_group("gemma3")
    g.add_argument("--gemma_backbone", default="google/gemma-3-270m")
    g.add_argument("--gemma_vision_from", default="google/gemma-3-4b-it", help="multimodal Gemma 3 whose vision tower is used")
    g.add_argument("--gemma_image_size", type=int, default=448, help="multiple of 224 (native 896)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    args = parse_args(argv)
    args.fail_s = VF.resolve_fail_s(args)
    torch.manual_seed(args.seed)
    root = Path(args.dataset)
    table, states = frame_table(root, args.max_s, args.fail_s, args.fps)
    if not np.array_equal(table["index"].to_numpy(), np.arange(len(table))):
        raise SystemExit(f"{root}: dataset indices are not 0..N-1")
    held = VF.split_episodes(table.episode.to_numpy(), args.val_frac, args.seed)
    full = ~table.truncated.to_numpy()
    train_idx, val_idx = np.flatnonzero(~held & full), np.flatnonzero(held & full)
    eval_idx = np.sort(np.random.default_rng(args.seed).choice(val_idx, min(EVAL_FRAMES, len(val_idx)), replace=False))
    targets = VF.two_hot(torch.as_tensor(table.returns.to_numpy(), dtype=torch.float32), VF.BINS)
    joints = torch.as_tensor(states[train_idx])
    model = ENCODERS[args.encoder](args, joints.mean(0), joints.std(0).clamp_min(1e-6), int(table.task.max()) + 1, VF.BINS).cuda()
    print(f"[VALUE_IMAGE] {args.encoder}: {len(table)} frames, {len(train_idx)} train / {len(val_idx)} held out; "
          f"{sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.1f}M trained parameters", flush=True)
    dataset = LeRobotDataset(repo_id=f"local/{root.name}", root=root, video_backend="pyav")
    train(model, dataset, train_idx, eval_idx, targets, args)
    secs = table.frame.to_numpy() / args.fps
    at_t = val_idx[np.isin(np.round(secs[val_idx] * args.fps), [s * args.fps for s in (10, 15, 20)])]
    rows = np.unique(np.concatenate([at_t, np.random.default_rng(1).choice(val_idx, min(SCORE_SAMPLE, len(val_idx)), replace=False)]))
    metrics = {"held_out_ce_best": held_out_ce(model, dataset, eval_idx, targets, args), "held_out_frames_scored": int(len(rows)),
               args.encoder: score(table, rows, predict(model, dataset, rows, args), args.fps), "args": vars(args)}
    if args.compare:
        metrics["mlp"] = score(table, rows, mlp_values(args.compare, root, args.scene, rows, args), args.fps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    torch.save({"state": {k: v for k, v in model.state_dict().items() if k in trained or "joint_" in k}, "args": vars(args)},
               out / "value_image.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[VALUE_IMAGE] {json.dumps({k: metrics[k] for k in (args.encoder, 'mlp') if k in metrics})}", flush=True)
    if args.values:
        np.save(out / "values.npy", predict(model, dataset, np.arange(len(table)), args))
    print(f"[VALUE_IMAGE] saved {out}", flush=True)


if __name__ == "__main__":
    main()
