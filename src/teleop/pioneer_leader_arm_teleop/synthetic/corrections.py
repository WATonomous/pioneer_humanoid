"""Corrections for synthetic_teleop.py: scripted takes that resume where a policy rollout got stuck.

    python synthetic/synthetic_teleop.py --scene drawer_stow --record --resume_from datasets/recap/r1_rollouts/a

Starts are frames of the failed episodes in rollout datasets (sim/evaluate.py --record), from --resume_stall s
after an episode's last progress, every --resume_every s; take seed n starts from start n mod (number of starts). The
take restores that sim state, the leader starts where the follower is (already engaged, so the arm doesn't jump),
and the task plan runs from the stuck step and stops once it is done (HumanOperator.until_step). It is saved as a
`correction` episode whose task outcome is unknown.

Works for scenes whose reset changes only `data` (a saved state restores the layout) and plans that check
`until_step` (drawer_stow).
"""
from __future__ import annotations

from typing import NamedTuple

from humanoid_robot_learning.recap import features


class Start(NamedTuple):
    """Where a correction takes over: a recorded rollout frame of a failed episode."""
    root: str           # the rollouts dataset
    episode: int
    time: float         # s into the episode
    state: object       # its observation.sim_state


def add_args(parser) -> None:
    parser.add_argument("--resume_from", nargs="+", default=None, metavar="ROLLOUTS",
                        help="corrections: take over from where a policy got stuck in these rollout datasets "
                             "(sim/evaluate.py --record) and finish the step it was stuck on (see corrections.py)")
    parser.add_argument("--resume_stall", type=float, default=5.0, help="s after an episode's last progress before taking over")
    parser.add_argument("--resume_every", type=float, default=3.0, help="s between starts within one stall")


def load_starts(args) -> list[Start]:
    """Every stalled frame of the --resume_from rollouts' failed episodes, in order; [] without --resume_from."""
    if not args.resume_from:
        return []
    from humanoid_robot_learning.recap.data import stalled_frames

    starts = [Start(root, *f) for root in args.resume_from for f in stalled_frames(root, args.resume_stall, args.resume_every)]
    if not starts:
        raise SystemExit(f"no stalled frames in {args.resume_from} (failed episodes, --resume_stall {args.resume_stall})")
    return starts


def start_for(starts: list[Start], seed: int) -> Start | None:
    """`resume` of take `seed`: the start it takes over from (seeds cycle through `starts`), or None for a fresh take.
    The helpers below take that `resume` and do nothing for None, so callers need no branch."""
    return starts[seed % len(starts)] if starts else None


def restore(sim, resume: Start | None) -> None:
    """Put `sim` (a TeleopSim) at `resume`, with the leader already engaged at the follower's pose and grip."""
    if resume is None:
        return
    features.restore(sim.model, sim.data, resume.state)
    data = sim.data
    closure = sum((data.qpos[q] - o) / (c - o) for q, o, c in zip(sim.grip_qpos, sim.grip_open, sim.grip_closed)) / len(sim.grip_qpos)
    sim.mapping.target = [float(data.qpos[q]) for q in sim.arm_qpos]
    sim.mapping.grip = min(max(float(closure), 0.0), 1.0)
    sim.mapping.engaged = True


def operator_start(sim, resume: Start | None) -> dict:
    """HumanOperator keyword arguments: a resumed take's operator starts at the follower's pose and grip."""
    return {} if resume is None else dict(q_start=list(sim.mapping.target), grip_start=sim.mapping.grip)


def until_step(sim, resume: Start | None) -> int | None:
    """The progress step at which a resumed take's plan stops: the one after the step taken over."""
    return None if resume is None or sim.progress is None else sim.progress(sim.model, sim.data)[0] + 1


def take_outcome(resume: Start | None):
    """recap.episode of a saved take: a successful demo (only those are saved), or a correction, whose task outcome is
    unknown: it stops once the step it took over is done."""
    return features.episode_value(True, "demo") if resume is None else features.episode_value(None, "correction")


def take_log(resume: Start | None) -> dict:
    """Takes-log fields linking a correction to the rollout frame it came from."""
    return {} if resume is None else {"resume_from": resume.root, "parent_episode": resume.episode, "resume_s": round(resume.time, 2)}
