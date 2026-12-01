"""Synthetic leader-arm teleop demos in MuJoCo: a simulated person (human_operator.py) does the task.

    python synthetic/synthetic_teleop.py --scene drawer_stow --record --num_episodes 10
    python synthetic/synthetic_teleop.py --scene peg_insert --num_episodes 3 --preview peg.mp4   # look first, no dataset

The robot is always pioneer_bimanual_arm_8dof's left arm (7 joints + gripper, the 8-servo leader's mapping,
pioneer_8dof_dataset_schema.yaml). Its grasp pitch and IK null-space pull (the 7th joint kept off the limits) are per
task (synthetic_tasks.Task). SYNTH_GRASP_PITCH_DEG / SYNTH_LIMIT_AVOID_GAIN override them for tuning runs.

Same pipeline as ``pioneer_leader_arm_teleop.py --target mujoco --record``: the operator's leader angles
go through the same LeaderMapping (engage at home, low-pass filter, URDF clamp), and frames are recorded
with the same features (state, action, cameras, per-step task and subtask_index), so a synthetic
episode is indistinguishable in format from a real one. Headless; no leader hardware.

Each episode is seeded (``--seed`` + index): the scene layout and the operator (speed, aim, tremor, ...)
are drawn from it. Episodes are first run without cameras on ``--workers`` processes; only ones that
finish the task are re-run (deterministically) with cameras and saved, like a person discarding a
botched take. Task plans: synthetic_tasks.py. Rendering is headless: MUJOCO_GL=egl (default; GPU) or
MUJOCO_GL=osmesa (CPU only, slower).
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

_SRC = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_SRC / "pioneer_humanoid"))
sys.path.insert(0, str(_SRC / "simulation" / "mujoco_scenes"))
sys.path.insert(0, str(_SRC / "robot_learning"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # leader_mapping, arm_limits, servo_leader
sys.path.insert(0, str(Path(__file__).resolve().parent))

from humanoid_robot_learning.sim.sim_teleop_record import add_record_args, load_record_schema, make_sim_recorder  # noqa: E402

from arm_limits import GRIPPER_OPEN_DEG  # noqa: E402
from leader_mapping import CONTROL_DT, ROBOT_SIDE_SIGNS, LeaderMapping  # noqa: E402
from servo_leader import LAYOUTS, parse_signs  # noqa: E402

ROBOT = "8dof"   # pioneer_bimanual_arm_8dof, the only robot synthetic demos use
# The operator's hand (the left arm's last link) and its fingers.
HAND, FINGERS = "left_link7", ("left_finger_a", "left_finger_b")
GRASP_PITCH_DEG = 20.0   # with no task plan (the bare scene of --self-test); a task sets its own


class TeleopSim:
    """mujoco_sim.py's control/record loop, driven by leader angles instead of the serial leader."""

    def __init__(self, scene: str, seed: int, cameras: dict[str, tuple[int, int]] | None = None, filter_alpha: float = 0.35):
        """``cameras``: {name: (height, width)} to render with ``render_at`` (the recording's render workers)."""
        import mujoco
        import numpy as np
        from humanoid_mujoco_scenes import make_model, scene_progress, scene_reset, scene_step, scene_success
        from pioneer_humanoid import arm_8dof_params as params
        from pioneer_humanoid.mujoco_bimanual_arm_8dof import set_home

        LEFT_ARM_JOINTS, LEFT_GRIPPER_JOINTS = params.LEFT_ARM_JOINTS, params.LEFT_GRIPPER_JOINTS
        LEFT_GRIPPER_OPEN, LEFT_GRIPPER_CLOSED = params.LEFT_GRIPPER_OPEN, params.LEFT_GRIPPER_CLOSED
        self.mujoco, self.np = mujoco, np
        self.scene = scene
        self.model = model = make_model(scene, cameras=cameras, robot=ROBOT)
        self.data = data = mujoco.MjData(model)
        self.hook, self.progress, self.success = scene_step(scene), scene_progress(scene), scene_success(scene)
        self.joints = LEFT_ARM_JOINTS
        self.arm_acts = [model.actuator(j).id for j in LEFT_ARM_JOINTS]
        self.grip_acts = [model.actuator(j).id for j in LEFT_GRIPPER_JOINTS]
        self.grip_open = [LEFT_GRIPPER_OPEN[j] for j in LEFT_GRIPPER_JOINTS]
        self.grip_closed = [LEFT_GRIPPER_CLOSED[j] for j in LEFT_GRIPPER_JOINTS]
        self.arm_qpos = [model.joint(j).qposadr[0] for j in LEFT_ARM_JOINTS]
        self.grip_qpos = [model.joint(j).qposadr[0] for j in LEFT_GRIPPER_JOINTS]
        set_home(model, data)
        randomise = scene_reset(scene)
        if randomise is not None:
            randomise(model, data, np.random.default_rng([seed, 0]))
        mujoco.mj_forward(model, data)
        self.home = [data.ctrl[a] for a in self.arm_acts]
        layout = LAYOUTS[ROBOT]
        self.signs = parse_signs(ROBOT_SIDE_SIGNS[ROBOT]["left"], layout.servo_ids)
        self.mapping = LeaderMapping(
            self.signs, filter_alpha,
            home_rad=self.home,
            limits_rad=[tuple(model.jnt_range[model.joint(j).id]) for j in LEFT_ARM_JOINTS],
            layout=layout,
        )
        self.substeps = max(1, round(CONTROL_DT / model.opt.timestep))
        self.control_dt = self.substeps * model.opt.timestep
        # One renderer per image size, shared by the cameras of that size (each one is a whole GL context).
        self.cameras = dict(cameras or {})
        self.renderers = {size: mujoco.Renderer(model, *size) for size in set(self.cameras.values())}
        self.record_every, self.steps = 0, 0
        self.frame_sink = None        # frame_sink(action, state, task, extras, qpos, meta) on every recorded frame
        self.on_frame = None          # optional callback(sim) on every recorded/preview frame

    def resume(self, state) -> None:
        """Continue from a snapshot (recap sidecar, e.g. where a policy got stuck): the leader is taken to be where
        the follower is, already engaged, so the operator takes over without a jump."""
        from humanoid_robot_learning.recap.sidecar import restore
        restore(self.model, self.data, state)
        self.mapping.target = [float(self.data.qpos[q]) for q in self.arm_qpos]
        self.mapping.grip = self.closure()
        self.mapping.engaged = True

    def closure(self) -> float:
        """Mean finger closure, 0 open .. 1 closed."""
        data = self.data
        c = sum((data.qpos[q] - o) / (c - o) for q, o, c in zip(self.grip_qpos, self.grip_open, self.grip_closed)) / len(self.grip_qpos)
        return min(max(float(c), 0.0), 1.0)

    def leader_angles(self, q_arm, grip: float) -> tuple[float, ...]:
        """Servo readings that LeaderMapping turns into exactly ``q_arm`` (rad) and ``grip`` (0..1)."""
        import math
        arm = [q / s for q, s in zip(q_arm, self.signs)]
        return (*arm, -math.radians(grip * GRIPPER_OPEN_DEG) / self.signs[len(arm)])

    def tick(self, q_leader, grip: float) -> None:
        """One control step: leader -> mapping -> follower targets, record, scene hook, physics."""
        np, model, data = self.np, self.model, self.data
        target, g = self.mapping.update(self.leader_angles(q_leader, grip))
        data.ctrl[self.arm_acts] = target
        data.ctrl[self.grip_acts] = [o + g * (c - o) for o, c in zip(self.grip_open, self.grip_closed)]
        if self.mapping.engaged and self.record_every and self.steps % self.record_every == 0:
            if self.frame_sink is not None:
                from humanoid_robot_learning.recap.sidecar import capture
                # Same features as mujoco_sim.py: the arm joints + mean finger closure / joint targets + leader grip.
                state = np.append(data.qpos[self.arm_qpos], self.closure()).astype(np.float32)
                action = np.append(target, g).astype(np.float32)
                task, extras = None, None
                if self.progress is not None:
                    index, _, task = self.progress(model, data)
                    extras = {"subtask_index": np.array([index], dtype=np.float32)}
                # meta: the RECAP sidecar's snapshot of the frame (recap/sidecar.py), for the value function.
                self.frame_sink(action, state, task, extras, data.qpos.copy(), capture(model, data, self.progress, self.success))
            if self.on_frame is not None:
                self.on_frame(self)
        if self.hook is not None:
            self.hook(model, data)
        self.mujoco.mj_step(model, data, nstep=self.substeps)
        self.steps += 1

    def render_at(self, qpos):
        """Camera images of the scene posed at ``qpos`` (rendering needs only the poses)."""
        self.data.qpos[:] = qpos
        self.mujoco.mj_forward(self.model, self.data)
        images = {}
        for name, size in self.cameras.items():
            renderer = self.renderers[size]
            renderer.update_scene(self.data, name)
            images[name] = renderer.render()
        return images

    def close(self) -> None:
        for r in self.renderers.values():
            r.close()


_WORKER_SIMS: dict = {}


def _render_job(job):
    """Render pool worker: images of episode (scene, seed) at one recorded frame's qpos."""
    scene, seed, cameras, qpos = job
    key = (scene, seed)
    if key not in _WORKER_SIMS:
        for old in _WORKER_SIMS.values():
            old.close()
        _WORKER_SIMS.clear()
        _WORKER_SIMS[key] = TeleopSim(scene, seed, cameras)   # same seed: same layout (e.g. peg_insert's block)
    return _WORKER_SIMS[key].render_at(qpos)


class _Recording:
    """Feeds one take's frames into the recorder in order, rendering the cameras on a process pool while the
    simulation runs (CPU rendering is the slow part; physics and the operator stay on this process)."""

    def __init__(self, recorder, pool, scene: str, seed: int, cameras):
        self.recorder, self.pool, self.job = recorder, pool, (scene, seed, cameras)
        self.pending = []
        self.metas = []           # sidecar snapshot of every frame, in recording order

    def __call__(self, action, state, task, extras, qpos, meta) -> None:
        self.metas.append(meta)
        self.pending.append((action, state, task, extras, self.pool.submit(_render_job, (*self.job, qpos))))
        self.drain(block=len(self.pending) > 64)   # bounded queue: images wait in the recorder, not here

    def drain(self, block: bool = False) -> None:
        while self.pending and (block or self.pending[0][4].done()):
            self._push()
            block = block and len(self.pending) > 32

    def flush(self) -> None:
        """Push every pending frame (drain(block=True) stops waiting with 32 left: a take's last ~1.3 s)."""
        while self.pending:
            self._push()

    def _push(self) -> None:
        action, state, task, extras, fut = self.pending.pop(0)
        self.recorder.push_frame_to_buffer(action, state, fut.result(), extras=extras, task=task)


def run_episode(scene: str, seed: int, frame_sink=None, record_every: int = 0, on_frame=None, pace: float = 1.0,
                clean: bool = False, operator_opts: dict | None = None, start=None):
    """Play one synthetic take; returns (success, sim seconds, notes, the operator's style as a dict).
    ``operator_opts``: HumanOperator attributes for demo variants (fumble, vary_grasp; see _operator_opts).
    ``start``: a sim state to take over from (a correction, --resume_from); the take then succeeds once it finishes
    the step it started in, and the plan stops there."""
    import dataclasses

    import numpy as np
    from human_operator import Style
    from humanoid_mujoco_scenes import scene_success
    from synthetic_tasks import TASKS, TaskFailed

    sim = TeleopSim(scene, seed)
    if start is not None:
        sim.resume(start)
    t0, step0 = sim.data.time, sim.progress(sim.model, sim.data)[0] if sim.progress else 0
    sim.frame_sink, sim.record_every, sim.on_frame = frame_sink, record_every, on_frame
    rng = np.random.default_rng([seed, 1])
    op = make_operator(sim, rng, style=Style.sample(rng, pace, clean), resume=start is not None)
    for k, v in (operator_opts or {}).items():
        setattr(op, k, v)
    task = TASKS[scene]
    notes = []
    try:
        task.plan(op, sim.model, sim.data, notes)
    except TaskFailed as exc:
        notes.append(f"gave up: {exc}")
    if start is None:
        ok = bool(scene_success(scene)(sim.model, sim.data))
    else:
        ok = sim.progress(sim.model, sim.data)[0] > step0
    if os.environ.get("SYNTH_TRACE"):
        print("\n".join(op.trace))
    sim.close()
    return ok, sim.data.time - t0, notes, {k: round(float(v), 5) for k, v in dataclasses.asdict(op.style).items()}


def make_operator(sim: TeleopSim, rng, style=None, resume: bool = False):
    """The simulated person on `sim`'s leader: the left hand and fingers, the task's grasp pitch and null-space pull.
    ``resume``: take over the leader where the follower is now (a correction), not at home; the plan is told the step
    to finish (op.until_step)."""
    import math

    from human_operator import HumanOperator
    from synthetic_tasks import TASKS
    task = TASKS.get(sim.scene)
    pitch, avoid = (task.grasp_pitch_deg, task.limit_avoid) if task is not None else (GRASP_PITCH_DEG, 0.0)
    pitch = float(os.environ.get("SYNTH_GRASP_PITCH_DEG", pitch))   # overrides for tuning runs
    avoid = float(os.environ.get("SYNTH_LIMIT_AVOID_GAIN", avoid))
    start = dict(q_start=list(sim.mapping.target), grip_start=sim.closure()) if resume else {}
    op = HumanOperator(sim.model, lambda: sim.data, sim.tick, sim.joints, sim.home, sim.control_dt, rng, style=style,
                       fingers=FINGERS, hand=HAND, grasp_pitch=math.radians(pitch), limit_avoid=avoid, **start)
    if resume and sim.progress is not None:
        op.until_step = sim.progress(sim.model, sim.data)[0] + 1
    return op


def _operator_opts(args) -> dict:
    """The take's demo-variant switches, set on the operator and logged with the take."""
    return {"fumble": args.fumble, "vary_grasp": args.vary_grasp}


_STARTS: dict = {}


def _starts(args) -> list[tuple[str, int, float, object]]:
    """--resume_from: (rollouts root, episode, sim time, state) of every stalled frame (recap sidecar), in order."""
    from humanoid_robot_learning.recap.sidecar import stalled_frames
    key = (tuple(args.resume_from), args.resume_stall, args.resume_every)
    if key not in _STARTS:
        _STARTS[key] = [(root, *f) for root in args.resume_from for f in stalled_frames(root, args.resume_stall, args.resume_every)]
        if not _STARTS[key]:
            raise SystemExit(f"no stalled frames in {args.resume_from} (failed episodes, --resume_stall {args.resume_stall})")
    return _STARTS[key]


def _start(args, seed: int):
    """The state take ``seed`` takes over from (seeds cycle through the starts), or None for a fresh take."""
    if not args.resume_from:
        return None
    starts = _starts(args)
    return starts[seed % len(starts)]


def _probe(job):
    scene, seed, pace, clean, opts, start = job
    os.environ.setdefault("MUJOCO_GL", "egl")
    t0 = time.time()
    ok, sim_t, notes, _ = run_episode(scene, seed, pace=pace, clean=clean, operator_opts=opts,
                                      start=None if start is None else start[3])
    return seed, ok, sim_t, time.time() - t0, notes


def self_test() -> None:
    """Check the virtual leader without recording: angle math, motion model, a short reach."""
    import numpy as np
    from human_operator import _Channel, minimum_jerk

    sim = TeleopSim("bare", 0, filter_alpha=1.0)   # no low-pass: targets must equal the leader exactly
    sim.mapping.update(sim.leader_angles(sim.home, 0.0))
    assert sim.mapping.engaged
    q = np.array(sim.home) + 0.1
    target, grip = sim.mapping.update(sim.leader_angles(q, 0.7))
    assert np.allclose(target, q) and abs(grip - 0.7) < 1e-9, (target, grip)

    assert minimum_jerk(0.0) == 0.0 and minimum_jerk(1.0) == 1.0 and abs(minimum_jerk(0.5) - 0.5) < 1e-12
    ch = _Channel([0.0, 0.0])
    ch.add(0.0, 1.0, [1.0, 0.0])
    ch.add(0.5, 1.0, [0.0, 2.0])
    assert np.allclose(ch.goal(), [1.0, 2.0]) and np.allclose(ch.at(2.0), [1.0, 2.0])

    sim = TeleopSim("bare", 0)
    op = make_operator(sim, np.random.default_rng(0))
    goal = op.follower_tcp() + (0.05, -0.05, 0.0)
    err = op.move(goal, tol=0.005)
    assert err < 0.01, f"reach missed by {err * 1000:.1f} mm"
    print(f"self-test ok, {ROBOT} (reach error {err * 1000:.1f} mm in {sim.data.time:.1f} s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthetic human-like leader-arm teleop demos (MuJoCo, headless).")
    parser.add_argument("--scene", default=None, help="scene with a plan in synthetic_tasks.py")
    parser.add_argument("--seed", type=int, default=0, help="first episode seed (episodes use seed, seed+1, ...)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--max_tries", type=int, default=0, help="seeds to try at most (default: 3 x num_episodes)")
    parser.add_argument("--pace", type=float, default=1.0,
                        help="operator tempo: 1 a practised operator, 0.5 a slow careful beginner, 1.5 brisk")
    parser.add_argument("--clean", action="store_true",
                        help="idealised operator for smooth reference demos: no tremor, drift, wobble or misjudged "
                             "positions, near-perfect aim and short pauses (human_operator.Style.sample)")
    parser.add_argument("--max_retries", type=int, default=None,
                        help="keep only takes with at most this many recoveries (regrasp, missed drawer, ...; the notes "
                             "printed per seed); 0 = clean first-try takes only. Default: keep every successful take")
    parser.add_argument("--min_retries", type=int, default=0,
                        help="keep only takes with at least this many recoveries: 1 records recovery demos (the "
                             "operator misses, then corrects) for training a policy to recover")
    parser.add_argument("--retry_match", type=str, default=None,
                        help="with --min_retries, count only recoveries whose note matches this regex, e.g. 'regrasp' "
                             "for grasp-recovery demos, 'by the drawer|in the way' for drawer_stow's drawer-side ones")
    parser.add_argument("--fumble", type=float, default=0.0,
                        help="chance the operator botches a first grasp (closes off-centre or too high), sees the block "
                             "did not come up and regrasps: recovery demos for the states a policy gets stuck in. "
                             "drawer_stow notes the block nearest the drawer ('regrasp red by the drawer')")
    parser.add_argument("--vary_grasp", action="store_true",
                        help="vary how the operator takes a block (drawer_stow): jaws turned round the cube or off square, hand "
                             "tilted, grip off centre or high, last descent from a side")
    parser.add_argument("--resume_from", nargs="+", default=None, metavar="ROLLOUTS",
                        help="corrections: take over from where a policy got stuck, in these RECAP rollout datasets "
                             "(sim/evaluate.py --record; their recap/ sidecar), and finish the step it was stuck on. "
                             "Starts are frames of failed episodes from --resume_stall s after their last progress, every "
                             "--resume_every s; seed n takes over from start n mod (number of starts)")
    parser.add_argument("--resume_stall", type=float, default=5.0, help="s after an episode's last progress before taking over")
    parser.add_argument("--resume_every", type=float, default=3.0, help="s between starts within one stall")
    parser.add_argument("--preview", type=str, default=None, help="also write an mp4 of the kept takes (scene camera)")
    parser.add_argument("--self-test", action="store_true", help="check the leader math and motion model and exit")
    add_record_args(parser, task_description="")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    record = load_record_schema(parser, args, arms=["left"], robot=ROBOT)
    os.environ.setdefault("MUJOCO_GL", "egl")

    from synthetic_tasks import TASKS
    if args.scene is None or args.scene not in TASKS:
        raise SystemExit(f"no synthetic plan for --scene {args.scene!r}; have: {sorted(TASKS)}")
    args.task_description = args.task_description or TASKS[args.scene].instruction
    if args.record and args.dataset_root is None:   # never mixed into the human recordings under <root>/sim
        from humanoid_robot_learning.recording.record_utils import resolve_dataset_root
        args.dataset_root = str(resolve_dataset_root(record.cfg, subdir=f"sim_synthetic/{args.scene}"))

    # Takes already in the dataset (an interrupted run picks up where it stopped).
    done = _recorded_takes(args.dataset_root) if args.record else []
    done_seeds = {t["seed"] for t in done}
    if done:
        print(f"[SYNTH] {len(done)} takes already in {args.dataset_root}: seeds {sorted(done_seeds)}")

    # 1. Find seeds whose take succeeds (no cameras: fast, parallel).
    want, tries = args.num_episodes - len(done), args.max_tries or 3 * args.num_episodes
    if want <= 0:
        return
    kept, takes = [], {}
    if args.resume_from:
        print(f"[SYNTH] {len(_starts(args))} stalled states to take over from in {args.resume_from}", flush=True)
    jobs = [(args.scene, args.seed + i, args.pace, args.clean, _operator_opts(args), _start(args, args.seed + i))
            for i in range(tries) if args.seed + i not in done_seeds]
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(args.workers) as pool:
        for seed, ok, sim_t, wall, notes in pool.imap(_probe, jobs):
            print(f"[SYNTH] seed {seed}: {'ok  ' if ok else 'FAIL'} {sim_t:5.1f} s take ({wall:.0f} s wall)"
                  + (f"  [{'; '.join(notes)}]" if notes else ""), flush=True)
            matched = [n for n in notes if args.retry_match is None or re.search(args.retry_match, n)]
            if ok and args.min_retries <= len(matched) and (args.max_retries is None or len([n for n in notes if not n.startswith("take over")]) <= args.max_retries):
                kept.append(seed)
                takes[seed] = sim_t
            if len(kept) >= want:
                pool.terminate()
                break
    print(f"[SYNTH] {len(kept)}/{want} successful takes: seeds {kept}", flush=True)
    status = 0 if len(kept) == want else 1
    if status:
        print(f"[SYNTH] ERROR: only {len(kept)} of {want} takes succeeded; raise --max_tries", flush=True)

    # 2. Re-run the kept seeds with cameras into the dataset (and/or the preview video).
    if not (args.record or args.preview) or not kept:
        sys.exit(status)
    preview = _Preview(args.preview, args.scene) if args.preview else None
    try:
        for seed in kept:
            t0 = time.time()
            if args.record:
                # Each take in a fresh process (it reopens the dataset and appends): a take's frame buffers, render
                # workers and video encode are all freed when it exits, instead of fragmenting this process's heap.
                ctx_spawn = multiprocessing.get_context("spawn")
                result = ctx_spawn.Queue()
                child = ctx_spawn.Process(target=_record_take, args=(args, record, seed, takes[seed], result))
                child.start()
                child.join()
                if child.exitcode != 0:
                    raise SystemExit(f"recording seed {seed} failed (exit code {child.exitcode}); rerun to resume")
                ok, sim_t, _ = result.get(timeout=5)
                if not ok:
                    raise SystemExit(f"seed {seed} succeeded without cameras but failed on its camera replay: not deterministic")
                print(f"[SYNTH] seed {seed}: saved ({sim_t:.1f} s, {time.time() - t0:.0f} s wall)", flush=True)
            if preview is not None:
                start = _start(args, seed)
                run_episode(args.scene, seed, record_every=4, on_frame=preview.frame, pace=args.pace, clean=args.clean,
                            operator_opts=_operator_opts(args), start=None if start is None else start[3])
    finally:
        if preview is not None:
            preview.close()
            print(f"[SYNTH] preview: {args.preview}")
    if args.record:
        print(f"[RECORD] Saved under {args.dataset_root}")
    sys.exit(status)


TAKES_FILE = "meta/synthetic_takes.jsonl"   # one line per saved episode: seed, operator style, what happened


def _recorded_takes(dataset_root) -> list[dict]:
    import json
    path = Path(dataset_root) / TAKES_FILE
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def _record_take(args, record, seed: int, take_s: float, result) -> None:
    """Child process: replay one (known good) take with cameras, append it to the dataset, note it in TAKES_FILE."""
    import json
    from concurrent.futures import ProcessPoolExecutor

    cameras = {n: (int(s["height"]), int(s["width"])) for n, s in record.images.items()}
    probe = TeleopSim(args.scene, seed, None)
    # Frame buffers sized to this take (not the default 120 s): ~0.9 GB per 10 s with two 640x480 cameras.
    recorder, record_every = make_sim_recorder(args, record, device="cpu", sim_dt=probe.control_dt,
                                               extra_features={"subtask_index": ["subtask_index"]} if probe.progress else None,
                                               buffer_capacity_s=take_s + 5.0)
    probe.close()
    episode = recorder.dataset.meta.total_episodes
    # CPU rendering is the slow part: 2 spawned render workers (~1.3 GB each with osmesa).
    pool = ProcessPoolExecutor(max_workers=min(args.workers, 2), mp_context=multiprocessing.get_context("spawn"))
    try:
        rec = _Recording(recorder, pool, args.scene, seed, cameras)
        start = _start(args, seed)
        ok, sim_t, notes, style = run_episode(args.scene, seed, rec, record_every, pace=args.pace, clean=args.clean,
                                              operator_opts=_operator_opts(args), start=None if start is None else start[3])
        rec.flush()
    finally:
        pool.shutdown(cancel_futures=True)
    if ok:
        recorder.save_episode()
        recorder.wait_saved()
        write_sidecar(recorder.dataset_root, episode, rec.metas, args.scene, seed, start)
        with open(Path(recorder.dataset_root) / TAKES_FILE, "a") as f:
            f.write(json.dumps({"episode_index": episode, "scene": args.scene, "robot": ROBOT, "seed": seed,
                                "pace": args.pace, "clean": args.clean, **_operator_opts(args), "take_s": round(sim_t, 2),
                                **({} if start is None else {"resume_from": start[0], "parent_episode": start[1],
                                                             "resume_s": round(start[2], 2)}),
                                "notes": notes, "operator": style}) + "\n")
    else:   # physics is deterministic, so this would be a bug; never save a failed take
        recorder.cancel_recording()
    recorder.finalize()
    result.put((ok, sim_t, notes))


def write_sidecar(root, episode: int, metas: list, scene: str, seed: int, start) -> None:
    """The take's RECAP sidecar (recap/sidecar.py): every frame's sim state, so the value function can read it. A fresh
    take is a demo; a --resume_from take is a correction of the rollout it took over (forced positive in the labels),
    truncated when it stopped after its step without finishing the task (its return is unknown: no value target)."""
    from humanoid_robot_learning.recap.sidecar import SidecarWriter

    success = bool(metas[-1].success)
    row = dict(source="demo", scene=scene, seed=seed, success=success)
    if start is not None:
        root_of_parent, parent, resume_s, _ = start
        row.update(source="correction", parent_episode=int(parent), parent_root=str(root_of_parent),
                   resume_s=float(resume_s), truncated=not success)
    SidecarWriter(root, episode).write(metas, **row)


class _Preview:
    """Scene-camera video of the takes (25 fps), with the current instruction burnt in."""

    def __init__(self, path: str, scene: str, size=(480, 640)):
        import subprocess

        import mujoco
        from humanoid_mujoco_scenes import scene_camera

        self.size, self.cam_cfg, self.renderer, self.r_model = size, scene_camera(scene) or {}, None, None
        h, w = size
        self.proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                      "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", path],
                                     stdin=subprocess.PIPE)
        self.mujoco = mujoco

    def frame(self, sim: TeleopSim) -> None:
        import numpy as np
        from PIL import Image, ImageDraw
        if self.r_model is not sim.model:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer, self.r_model = self.mujoco.Renderer(sim.model, *self.size), sim.model
        cam = self.mujoco.MjvCamera()
        for k, v in self.cam_cfg.items():
            setattr(cam, k, v) if k != "lookat" else cam.lookat.__setitem__(slice(None), v)
        self.renderer.update_scene(sim.data, cam)
        img = Image.fromarray(self.renderer.render())
        if sim.progress is not None:
            k, n, txt = sim.progress(sim.model, sim.data)
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 0, self.size[1], 22], fill=(0, 0, 0))
            draw.text((8, 5), f"step {min(k + 1, n)}/{n}: {txt}" if k < n else "all steps done", fill=(255, 255, 255))
        self.proc.stdin.write(np.asarray(img).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()
        if self.renderer is not None:
            self.renderer.close()


if __name__ == "__main__":
    main()
