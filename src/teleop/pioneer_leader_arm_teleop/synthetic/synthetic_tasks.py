"""What the synthetic operator (human_operator.py) does in each scene, for synthetic_teleop.py.

A plan is written like instructions to a person at the leader arm: look where things are, reach,
grasp, check it worked (and try again if not), carry, let go. Where to aim comes from ``op.see`` /
``op.see_offset`` (judged a few mm off); yes/no checks a person reads at a glance (did it come up, did it
click, is the drawer open, how deep is the peg) look at the scene directly. Every move goes through the
operator's human motion model. ``success`` decides whether the take is kept.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np



class TaskFailed(RuntimeError):
    """A plan gave up (e.g. too many failed grasps): the take is discarded."""


@dataclass
class Task:
    plan: Callable          # plan(op, model, data, notes): notes collects what happened (retries, ...)
    instruction: str        # dataset task text (multi-step scenes label each frame with its step instead)
    # How the operator holds the 8dof arm for this task: grasp pitch (deg down) and the IK's null-space pull off the
    # joint limits (0 = none). Picked per task from synthetic-demo runs, seeds 1-8; checked on fresh seeds.
    grasp_pitch_deg: float = 20.0
    limit_avoid: float = 0.05


# op.jaw_half: how far the tool point is above the fingers' lowest point in the grasp pose (their tips, tipped the
# operator's grasp pitch down, plus the jaw's own depth); see human_operator.jaw_half.
# peg_insert: tool point this far above the peg's bottom when held
GRIP_Z = 0.08


def _finish(op, rest=None) -> None:
    """Back off and settle, like an operator before pressing N."""
    if rest is not None:
        op.move(rest, grip=op.rng.uniform(0.0, 0.3), tol=0.03, corrections=0)
    op.pause(0.3, 0.8)


# ----------------------------------------------------------------------------- drawer_stow
# A botched grasp (--fumble), like the misses an eval policy gets stuck after: the jaws close this far beside the
# block, or this far too high over the 4 cm block.
FUMBLE_SIDE = (0.03, 0.045)     # m
FUMBLE_HIGH = (0.035, 0.05)     # m
# The jaws open along y, toward the cabinet. Once the drawer has been nudged partly shut, its front panel stands beside
# a block this close to the cabinet side (y) and the outer finger lands on the panel's top edge, so the gripper never
# gets down to the block (and each try pushes the drawer further in). For such a block the operator first pulls the
# drawer fully open (within FULL_OPEN_SLACK of its travel, the same "all the way" as opening it).
NEAR_CABINET = 0.08             # m
FULL_OPEN_SLACK = 0.012         # m
# Varied grasps (--vary_grasp), so a policy sees a block taken many ways: the jaws off square, the hand tilted, the
# grip off centre or high on the block, and the last descent coming in from a side. (Jaws a quarter turn round the cube
# were tried too: with the 30 deg grasp pitch along the other axis the grasps miss, 0/30 with vs 2/30 without, N=30.)
VARY_SKEW = 15.0                # deg, off square
VARY_TILT = 12.0                # deg, about world Y
VARY_SHIFT = 0.006              # m, grip point off the block centre
VARY_HIGH = 0.012               # m, grip higher up the 4 cm block
VARY_SIDE = (0.02, 0.05)        # m, hover this far to one side before the descent
# Corrections (--resume_from): the operator takes over where a policy got stuck and finishes that step. Stuck states
# seen in Pioneer-1 rollouts (eval seeds 1000-1004), and what the take-over does in each:
#   situation           trigger (at take-over)                          behaviour
#   stacked <colour>    a block resting on another one (in the tray)    reach it, grasp it at its own height, drop it at the
#                                                                        free spot (drop_spot); 20 of 22 failed RECAP round-1
#                                                                        rollouts ended with the 2nd block on the 1st
#   holding <colour>    jaws closed / a block up off the table          open, lift clear, then as below
#   over wrong <colour> hand within OVER_BLOCK (xy) of a block not asked   lift clear, go to the asked block, grasp
#   over target         hand within OVER_BLOCK of the asked block          from where it is (no lift): re-centre, line the jaws up
#                                                                        (wrist yaw) on the way down, grasp
#   elsewhere           none of the above                               reach the asked block, grasp
# then carry it to the drawer as usual; the take ends once that step's block is in the drawer.
# Blocked descent: for a block beside the open drawer's front panel, at the 30 deg grasp pitch the outer finger's body
# reaches back over the panel's top corner and lands on it (every failed take-over grasp in 19 resumed takes, rollouts
# of step 35,095). When the descent stops this far short, the operator lifts and turns the wrist steeper for the retry.
BLOCKED = 0.02                  # m
BLOCKED_TILT = 30.0             # deg, extra about world Y on the retries (stuck-step completion from 65 resumed takes:
                                # 39/65 with, 23/65 without; 45 deg: 6/19 vs 30 deg: 11/19)
OVER_BLOCK = 0.05               # m
HELD = 0.02                     # m, a block this far up off the table is in the hand
CLEAR = 0.05                    # m, lift straight up this far above the blocks before moving across
DROP_WATCH = 30                 # x 0.1 s, longest wait for a released block to settle in the drawer
GRASP_OPEN = (0.15, 0.25)       # grip closure (0 open .. 1 shut) on the way down to a block and to let go. At 0.35-0.45 the
                                # fingers stood 24-37 mm apart at the 30 deg grasp pitch, under the 4 cm block, and
                                # one landed on top of it: two-block takes 23/30 -> 29/30, retries ~50 -> 2 (N=30)


def drawer_plan(op, model, data, notes) -> None:
    import humanoid_mujoco_scenes.drawer_stow.scene as S

    rng, T = op.rng, S.T
    high = T + 0.17 + rng.uniform(-0.01, 0.015)        # carrying height: a held block clears the drawer front
    tab_y = sum(S.CAB_Y) / 2
    tab_top = T + S.CAB_HEIGHT - 0.006
    tab_z = tab_top - S.TAB[2] / 2 + 0.005
    jx = 0.0305 + 0.018                    # jaw half-length (along X, gripper down) + margin off the drawer front

    def front():                           # drawer frame origin = its front face
        return op.see("drawer")[0]

    def grab_tab():
        x = front() - S.FRONT_T - jx
        op.arc((x, tab_y, tab_top + op.jaw_half + 0.015), high, R=op.down(), grip=rng.uniform(0.3, 0.4), tol=0.005,
               axes=(1, 1, 0))                                                     # over the tab, lined up
        op.move((x, tab_y, tab_z), tol=0.004)
        op.set_grip(1.0)
        op.pause(0.1, 0.3)

    def slide_drawer(travel: float, done) -> None:
        """Pull/push the gripped tab until the drawer is at ``travel`` (watching the drawer, not the hand)."""
        for _ in range(4):
            before = S.drawer_travel(model, data)
            x = op.follower_tcp()[0] - (travel - before)
            # a steady pull: the drawer's damping fights a fast one and the jaws slip off the tab
            op.move((x, tab_y + rng.normal(0, 0.002), tab_z), tol=0.01, corrections=0, speed=0.5)
            op.settle()
            if done():
                return
            notes.append(f"drawer at {S.drawer_travel(model, data) * 1000:.0f} mm: again")
            if abs(S.drawer_travel(model, data) - before) < 0.01:   # hand slid off the tab: let go, grab it again
                op.set_grip(0.3)
                op.move(op.follower_tcp() + (0, 0, 0.05), tol=0.02, via=True)
                grab_tab()
        raise TaskFailed("drawer stuck")

    op.pause(0.3, 0.8)                     # takes a moment to start after pressing S
    start = op.home_tcp

    def done() -> bool:                    # a correction stops once the step it took over is done
        return op.until_step is not None and S.progress(model, data)[0] >= op.until_step

    def on_block(colour) -> bool:
        """Resting on top of another block (a policy dropped it there): centred within a block width, one block up."""
        p = data.xpos[model.body(f"block_{colour}").id]
        others = (data.xpos[model.body(f"block_{c}").id] for c in S._order(data) if c != colour)
        return any(np.linalg.norm(p[:2] - q[:2]) < S.BLOCK and 0.5 * S.BLOCK < p[2] - q[2] < 1.5 * S.BLOCK for q in others)

    def situation(colour) -> str:
        """Where the policy left things, for a correction's notes (the case table above)."""
        tool = op.follower_tcp()
        stacked = [c for c in S._order(data) if on_block(c)]
        if stacked:
            return f"stacked {stacked[0]}"
        held = [c for c in S._order(data) if not S.in_drawer(model, data, c)
                and data.xpos[model.body(f"block_{c}").id][2] > T + S.BLOCK / 2 + HELD]
        if held or op.grip.goal()[0] > 0.6:
            return f"holding {held[0] if held else 'nothing'}"
        out = [c for c in S._order(data) if not S.in_drawer(model, data, c)]
        near = min(out, key=lambda c: np.linalg.norm(data.xpos[model.body(f"block_{c}").id][:2] - tool[:2]))
        if np.linalg.norm(data.xpos[model.body(f"block_{near}").id][:2] - tool[:2]) > OVER_BLOCK:
            return "elsewhere"
        return "over target" if near == colour else f"over wrong {near}"

    def take_over(colour) -> None:
        """A correction's first moves: let go of anything held; lift clear of the blocks only when leaving a wrong
        block or a held one. Over the target or elsewhere, grasp() goes from where the hand is."""
        case = situation(colour)
        notes.append(f"take over: {case}")
        if op.grip.goal()[0] > 0.6:
            op.set_grip(rng.uniform(*GRASP_OPEN))
        if case in ("over target", "elsewhere") or case.startswith("stacked"):
            return
        tool = op.follower_tcp()
        clear = T + S.BLOCK + op.jaw_half + CLEAR
        if tool[2] < clear:
            op.move((tool[0], tool[1], clear + rng.uniform(0.0, 0.02)), tol=0.02, via=True)

    def open_drawer():
        grab_tab()
        slide_drawer(S.DRAWER_TRAVEL + 0.005, lambda: S.drawer_travel(model, data) >= S.DRAWER_TRAVEL - FULL_OPEN_SLACK)
        op.set_grip(rng.uniform(0.25, 0.4))
        op.move(op.follower_tcp() + (0, 0, 0.03), tol=0.02, via=True)   # off the tab before moving away

    def nearest_drawer(colour) -> bool:
        """Of the blocks still out, is this the one standing closest to the drawer (the cabinet is at +y)?"""
        out = [c for c in S._order(data) if c == colour or not S.in_drawer(model, data, c)]   # it may have been knocked in
        return colour == max(out, key=lambda c: data.xpos[model.body(f"block_{c}").id][1])

    def botch():
        """Where a botched grasp closes (--fumble): FUMBLE_SIDE off-centre, or FUMBLE_HIGH above the block."""
        if rng.random() < 0.5:
            a = rng.uniform(0, 2 * math.pi)
            return np.array([math.cos(a), math.sin(a), 0.0]) * rng.uniform(*FUMBLE_SIDE)
        return np.array([0.0, 0.0, rng.uniform(*FUMBLE_HIGH)])

    def variation():
        """A varied grasp (--vary_grasp): extra yaw (rad), tilt (deg), grip offset (m) and hover offset (m) from it."""
        if not op.vary_grasp:
            return 0.0, 0.0, np.zeros(3), np.zeros(3)
        yaw = math.radians(rng.uniform(-VARY_SKEW, VARY_SKEW))
        grip = np.array([*rng.uniform(-VARY_SHIFT, VARY_SHIFT, 2), rng.uniform(0.0, VARY_HIGH)])
        a = rng.uniform(0, 2 * math.pi)
        side = np.array([math.cos(a), math.sin(a), 0.0]) * rng.uniform(*VARY_SIDE)
        return yaw, rng.uniform(-VARY_TILT, VARY_TILT), grip, side

    def drawer_in_the_way(body) -> bool:
        """A block on the table beside the cabinet while the drawer is not fully open: its front panel blocks the outer
        finger. (A block already over the tray, e.g. stacked, is not beside the panel.)"""
        p = data.xpos[model.body(body).id]
        near = p[1] > S.CAB_Y[0] - NEAR_CABINET and p[2] < T + S.BLOCK
        return near and S.drawer_travel(model, data) < S.DRAWER_TRAVEL - FULL_OPEN_SLACK

    def grasp(colour):
        """Down onto the block, close, lift; if it did not come up, open and try again (up to 3 times). A drawer
        slid partly shut beside the block is pulled fully open first. With op.fumble the first try may be botched
        on purpose, so the take shows the miss and the regrasp."""
        body = f"block_{colour}"
        by_drawer = " by the drawer" if nearest_drawer(colour) else ""
        steep = 0.0
        for attempt in range(3):
            if drawer_in_the_way(body):
                notes.append(f"drawer in the way of {colour}: open it fully")
                open_drawer()
            b = op.see(body)
            # what the block rests on: the table, or (stacked by a policy) the block under it
            base = T if data.xpos[model.body(body).id][2] < T + S.BLOCK else b[2] - S.BLOCK / 2
            off = botch() if attempt == 0 and op.fumble > 0 and rng.random() < op.fumble else np.zeros(3)
            vyaw, tilt, vgrip, side = variation()
            off = off + vgrip
            x, y = b[0] + off[0], b[1] + off[1]
            yaw = op.see_yaw(body) * rng.uniform(0.4, 1.0) + vyaw    # roughly lines the jaws up with the block
            R = op.down(yaw, tilt + steep)
            # Already over it (a correction from a hover, or a retry): re-centre and line up on the way down, no lift.
            # Lifting to the carrying height first taught the hovering policy to go up exactly where it should descend.
            above = np.linalg.norm(op.follower_tcp()[:2] - b[:2]) < OVER_BLOCK
            op.arc((x + side[0], y + side[1], base + S.BLOCK + op.jaw_half + 0.015 + off[2]), 0.0 if above else high, R=R,
                   grip=rng.uniform(*GRASP_OPEN), tol=0.005, axes=(1, 1, 0))         # over the block, lined up
            if op.move((x, y, base + op.jaw_half + 0.004 + off[2]), R=R, tol=0.004) > BLOCKED:   # landed on something
                notes.append(f"blocked over {colour}: wrist steeper")
                steep = BLOCKED_TILT
                op.move(op.follower_tcp() + (0, 0, 0.04), tol=0.02, via=True)
                continue
            op.set_grip(1.0)
            op.move((x, y, base + 0.10), tol=0.02, corrections=0, axes=(0, 0, 1), via=True)   # up off what it rests on
            if data.xpos[model.body(body).id][2] > base + 0.03:    # it came up with the gripper
                return
            notes.append(f"regrasp {colour}{by_drawer}")
            op.set_grip(rng.uniform(*GRASP_OPEN))
        raise TaskFailed(f"grasp {colour}")

    def landed_in_drawer(colour) -> bool:
        # Watch it drop and settle. A block can hang in the opening jaws for over a second: after a 1 s watch, 14
        # "missed" calls in 30 takes were blocks still in the hand or falling, which then landed in the tray and the
        # operator went back to grasp them out of the drawer, banging and pushing it shut.
        for _ in range(DROP_WATCH):
            op.run(0.1)
            if S.in_drawer(model, data, colour):
                return True
        return False

    def drop_spot(k) -> tuple[float, float]:
        """Where to let go of the k-th block (drawer frame: x back from the front face, y from the tab): spots[k], or,
        with blocks already in the tray (a policy may have put one anywhere), the spot farthest from them. At a fixed
        spot the block landed on top of a policy-placed one in 25 of 40 corrections, then tipped out of reach."""
        placed = [(data.xpos[model.body(f"block_{c}").id][0] - front(), data.xpos[model.body(f"block_{c}").id][1] - tab_y)
                  for c in S._order(data) if S.in_drawer(model, data, c)]
        if not placed:
            return spots[k]
        return max(spots, key=lambda s: min(math.hypot(s[0] - p[0], s[1] - p[1]) for p in placed))

    # 1. open
    if S.progress(model, data)[0] == 0:
        open_drawer()
    if done():
        return

    # 2-4. blocks, in the announced order. Drop spots far enough back that the jaws (wider than a block) stay clear
    # of the drawer front: catching it pushes the drawer shut.
    spots = [(0.06, -0.027), (0.06, 0.027), (0.105, 0.0)]
    if op.until_step is not None:
        take_over(next(c for c in S._order(data) if not S.in_drawer(model, data, c)))
    for k, colour in enumerate(S._order(data)):
        if S.in_drawer(model, data, colour):   # a correction: already stowed
            continue
        op.glance()
        for attempt in range(3):
            if S.drawer_travel(model, data) < S.DRAWER_TRAVEL - 0.03:     # got pushed in: open it again
                notes.append("drawer pushed in: open again")
                open_drawer()
            grasp(colour)
            spot = drop_spot(k)
            sx = min(front() + spot[0], S.CAB_X - S.BLOCK / 2 - 0.012) + rng.normal(0, 0.004)   # over the open part
            sy = tab_y + spot[1] + rng.normal(0, 0.003)
            op.arc((sx, sy, T + 0.127), high, R=op.down(rng.normal(0, 0.05)), tol=0.006, land=0.75)   # over the front, in
            op.set_grip(rng.uniform(*GRASP_OPEN))   # let go: as wide as for the grasp, or the block can stay wedged in the jaws
            op.move((sx, sy, T + 0.16), tol=0.03, via=True)
            if landed_in_drawer(colour):
                if done():
                    return
                break
            notes.append(f"{colour} missed the drawer: again")
        else:
            raise TaskFailed(f"stow {colour}")

    # 5. close
    op.glance()
    grab_tab()
    slide_drawer(-0.01, lambda: S.drawer_travel(model, data) <= S.CLOSED_TRAVEL - 0.002)
    op.set_grip(rng.uniform(0.25, 0.4))
    op.move(op.follower_tcp() + (0, 0, 0.03), tol=0.02, via=True)
    _finish(op, rest=start + rng.normal(0, 0.02, 3))


# ----------------------------------------------------------------------------- peg_insert
def peg_plan(op, model, data, notes) -> None:
    import humanoid_mujoco_scenes.peg_insert.scene as S

    rng, T = op.rng, S.TABLE_TOP_Z
    peg = model.body("peg").id
    # Tool point above the peg's bottom when held: near its top, so the fingertips pass over the block, not into it.
    grip_z = GRIP_Z + rng.uniform(-0.003, 0.003)
    jaw_yaw = rng.normal(0.0, 0.03)
    block_top = T + S.BLOCK_HEIGHT
    high = block_top + grip_z + 0.05

    def peg_bottom():
        return data.xpos[peg][2] - S.PEG_HEIGHT / 2

    def tilt_deg():
        return float(np.degrees(np.arccos(np.clip(data.xmat[peg][8], -1, 1))))

    def in_hole():
        hole = data.xpos[model.body("hole_block").id]
        return (np.all(np.abs(data.xpos[peg][:2] - hole[:2]) < (S.PEG_SIZE + S.CLEARANCE) / 2) and tilt_deg() < 10
                and peg_bottom() < block_top - 0.01)

    def grasp():
        for attempt in range(3):
            p = op.see("peg")
            op.arc((p[0], p[1], T + S.PEG_HEIGHT + op.jaw_half + 0.015), max(high, T + S.PEG_HEIGHT + op.jaw_half + 0.03),
                   R=op.down(jaw_yaw), grip=rng.uniform(0.0, 0.08), tol=0.004, axes=(1, 1, 0), via=True)   # on down, no stop above it
            op.move((p[0], p[1], T + grip_z), tol=0.003)
            op.set_grip(1.0)
            op.move((p[0], p[1], T + grip_z + 0.04), tol=0.01, via=True)   # up off the table, on into the carry
            if peg_bottom() > T + 0.01:
                return
            notes.append("regrasp peg")
            op.set_grip(0.4)
        raise TaskFailed("grasp peg")

    def set_down():
        """The peg sits crooked in the jaws: stand it back on the table and take it again."""
        p = op.see("peg")
        x, y = S.PEG_POS[0] + rng.uniform(-0.01, 0.01), S.PEG_POS[1] + rng.uniform(-0.01, 0.01)
        off = op.follower_tcp() - p
        op.move((x + off[0], y + off[1], high), tol=0.01, axes=(1, 1, 0))
        op.move((x + off[0], y + off[1], T + S.PEG_HEIGHT / 2 + off[2] + 0.003), tol=0.004, corrections=0, speed=0.6)
        op.set_grip(0.35)
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], high), tol=0.02, via=True)
        grasp()

    def align(tol=0.001, tries=6):
        """Line the peg up over the hole by eye: peg against hole, side by side, not the hand."""
        for _ in range(tries):
            err = op.see_offset("peg", "hole_block")[:2]
            if np.linalg.norm(err) < tol:
                return
            op.nudge((err[0], err[1], 0.0))

    def lower_peg_to(z, speed):
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], z + (tcp[2] - peg_bottom())), tol=0.003, corrections=0, speed=speed)
        op.settle()

    op.pause(0.3, 0.8)
    start = op.follower_tcp()
    if S.is_inserted(model, data):
        attempts = 0                            # already in: just the finish below
    else:
        grasp()
        attempts = 5
    for attempt in range(attempts):
        if tilt_deg() > 6:
            notes.append("peg crooked: set it down, take it again")
            set_down()
        h = op.see("hole_block")
        off = op.follower_tcp() - op.see("peg")
        op.arc((h[0] + off[0], h[1] + off[1], block_top + 0.012 + S.PEG_HEIGHT / 2 + off[2]), high, tol=0.003,
               speed=0.8, land=0.7, via=True)                                   # over the block's edge, on down
        align()
        lower_peg_to(block_top + 0.004, 0.6)     # just above the hole: look again
        align(tries=4)
        lower_peg_to(block_top - 0.004, 0.4)     # into the mouth, look again
        align(tries=2)
        # Push it in a bit at a time, feeling for it: if it stops going down it's caught on the rim, so ease off
        # (don't lean on it, it twists in the jaws) and nudge it towards the hole.
        for _ in range(10):
            if in_hole():
                break
            before = peg_bottom()
            x, y = op.pos.goal()[:2]
            op.move((x, y, op.follower_tcp()[2] - 0.01), tol=0.003, corrections=0, speed=0.8)
            op.settle(limit=0.3)
            if peg_bottom() > before - 0.003:
                tcp = op.follower_tcp()
                op.move((x, y, tcp[2] + 0.002), tol=0.003, corrections=0)
                err = op.see_offset("peg", "hole_block")[:2]
                d = err / (np.linalg.norm(err) + 1e-9) * min(np.linalg.norm(err), 0.0015) + rng.normal(0, 0.0005, 2)
                op.nudge((d[0], d[1], 0.0))
        if in_hole():
            break
        notes.append("lift and retry peg")
        lower_peg_to(block_top + 0.012, 0.8)
    else:
        if attempts:
            raise TaskFailed("insert")
    # It's in: let go and it slides down the hole; push it home with the closed jaws if it sticks.
    op.set_grip(rng.uniform(0.3, 0.45))
    tcp = op.follower_tcp()
    op.move((tcp[0], tcp[1], tcp[2] + 0.06), tol=0.02, via=True)
    op.settle(limit=0.3)
    if not S.is_inserted(model, data):
        notes.append("push peg home")
        p = op.see("peg")
        op.move((p[0], p[1], p[2] + S.PEG_HEIGHT / 2 + op.jaw_half + 0.01), grip=1.0, tol=0.004, axes=(1, 1, 0))
        op.move((p[0], p[1], block_top + op.jaw_half - 0.005), tol=0.004, corrections=0, speed=0.7)
        op.settle(limit=0.3)
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], high), grip=0.4, tol=0.02, via=True)
    else:
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], high), tol=0.02, via=True)
    _finish(op, rest=start + rng.normal(0, 0.02, 3))


# ----------------------------------------------------------------------------- zip_tie
def zip_plan(op, model, data, notes) -> None:
    import humanoid_mujoco_scenes.zip_tie.scene as S

    rng = op.rng
    op.pause(0.4, 0.9)
    start = op.follower_tcp()
    head_west = S.SLOT_CENTRE[0] - S.HEAD_DEPTH / 2
    # Fingers forward as at home, jaws closing sideways across the flat tail, tipped down so the palm stays above the
    # tail behind the grasp (level, the wrist housing sits on the strap and the table).
    from scipy.spatial.transform import Rotation
    R = Rotation.from_euler("y", rng.uniform(20, 30), degrees=True).as_matrix() @ op.R_home

    def tail_at(x):
        """Where the tail is at this x (judged by eye along the strap's last segments)."""
        segs = np.array([op.see(f"strap{i}") for i in range(S.N_SEGMENTS - 8, S.N_SEGMENTS)])
        segs = segs[np.argsort(segs[:, 0])]
        return np.array([x, np.interp(x, segs[:, 0], segs[:, 1]), np.interp(x, segs[:, 0], segs[:, 2])])

    for attempt in range(3):
        g = tail_at(head_west - rng.uniform(0.055, 0.065))   # jaws (89 mm long) clear of the head
        op.arc(g + (0, 0, 0.02), g[2] + 0.07, R=R, grip=rng.uniform(0.0, 0.15), tol=0.004, axes=(1, 1, 0))
        op.move(g, tol=0.003)
        op.set_grip(1.0)
        pulled = 0.0
        while pulled < 0.075 and not S.is_tight(model, data):
            stroke = rng.uniform(0.02, 0.04)
            before = S.loop_length(model, data)
            tcp = op.follower_tcp()
            op.move((tcp[0] - stroke, tcp[1] + rng.normal(0, 0.002), tcp[2]), tol=0.006, corrections=0, speed=0.7)
            op.pause(0.1, 0.4)
            pulled += stroke
            if before - S.loop_length(model, data) < 0.003:
                break                                  # tail slipped out of the jaws
        if S.is_tight(model, data):
            break
        notes.append("regrab tail")
        op.set_grip(0.1)
        tcp = op.follower_tcp()
        op.move(tcp + (0, 0, 0.04), tol=0.02, via=True)
    else:
        raise TaskFailed("tighten")
    op.pause(0.2, 0.5)
    op.set_grip(rng.uniform(0.0, 0.2))
    tcp = op.follower_tcp()
    op.move(tcp + (rng.uniform(-0.03, 0.0), 0, 0.07), tol=0.02, via=True)
    _finish(op, rest=start + rng.normal(0, 0.02, 3))


# ----------------------------------------------------------------------------- duplo
def duplo_plan(op, model, data, notes) -> None:
    import math

    import humanoid_mujoco_scenes.duplo.scene as S

    rng, T = op.rng, S.T
    bz = S.BRICK[2]
    grip_z = op.jaw_half + 0.008 + rng.uniform(-0.002, 0.002)   # tool point above a brick's bottom when held (jaw tips clear of the plate)
    high = T + 0.14 + rng.uniform(-0.01, 0.01)
    plate_top = T + S.PLATE_T

    def yaw_of(body):
        R = data.xmat[model.body(body).id].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    hand_yaw = [0.0]

    def grasp(colour: str) -> None:
        brick = f"brick_{colour}"
        for attempt in range(3):
            b = op.see(brick)
            hand_yaw[0] = op.see_yaw(brick, symmetry=math.pi) * rng.uniform(0.5, 1.0)
            op.arc((b[0], b[1], b[2] + bz + S.STUD_H + op.jaw_half + 0.012), high, R=op.down(hand_yaw[0]),
                   grip=rng.uniform(0.35, 0.45), tol=0.004, axes=(1, 1, 0))
            op.move((b[0], b[1], b[2] + grip_z), tol=0.003)
            op.set_grip(1.0)
            op.move((b[0], b[1], b[2] + grip_z + 0.035), tol=0.01, corrections=0, axes=(0, 0, 1), via=True)   # up, clear
            if data.xpos[model.body(brick).id][2] > b[2] + 0.015:   # it came up with the gripper
                return
            notes.append(f"regrasp {colour}")
            op.set_grip(0.4)
        raise TaskFailed(f"grasp {colour}")

    def place(colour: str, support: str) -> None:
        brick = f"brick_{colour}"
        # Turn the wrist so the held brick comes square to what it goes on, then carry it over.
        turn = (yaw_of(support) - yaw_of(brick) + math.pi / 2) % math.pi - math.pi / 2 + math.radians(rng.normal(0, 1.5))
        hand_yaw[0] += turn
        top = plate_top if support == "baseplate" else data.xpos[model.body(support).id][2] + bz
        sp = op.see(support)
        off = op.follower_tcp() - op.see(brick)
        lift = top + S.STUD_H + 0.012 - (data.xpos[model.body(brick).id][2])   # brick bottom just over the studs
        op.arc((sp[0] + off[0], sp[1] + off[1], op.follower_tcp()[2] + lift), high, R=op.down(hand_yaw[0]), tol=0.004,
               land=0.6)
        for _ in range(5):   # line it up by eye, brick against the one below
            err = op.see_offset(brick, support)[:2]
            if np.linalg.norm(err) < 0.0015:
                break
            op.nudge((err[0], err[1], 0.0))
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], tcp[2] - (data.xpos[model.body(brick).id][2] - top) - 0.002), tol=0.003, corrections=0, speed=0.5)
        op.settle()
        op.set_grip(rng.uniform(0.35, 0.45))
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], tcp[2] + 0.03), tol=0.01, via=True)

    def press(colour: str) -> None:
        """Didn't click but nearly there: press it down with the closed jaws on its studs."""
        b = op.see(f"brick_{colour}")
        op.move((b[0], b[1], b[2] + bz + S.STUD_H + op.jaw_half + 0.01), grip=1.0, tol=0.004, axes=(1, 1, 0))
        op.move((b[0], b[1], b[2] + bz + op.jaw_half - 0.004), tol=0.003, corrections=0, speed=0.5)
        op.settle()
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], tcp[2] + 0.04), grip=0.4, tol=0.01, via=True)

    op.pause(0.3, 0.8)
    start = op.follower_tcp()
    order = S._order(data)
    for k, colour in enumerate(order):
        support = "baseplate" if k == 0 else f"brick_{order[k - 1]}"
        op.glance()
        grasp(colour)
        for attempt in range(3):
            place(colour, support)
            if S.snapped_to(model, data, colour) == support:
                break
            if np.linalg.norm(op.see_offset(f"brick_{colour}", support)[:2]) < 0.005:
                notes.append(f"press {colour}")
                press(colour)
                if S.snapped_to(model, data, colour) == support:
                    break
            notes.append(f"re-place {colour}")      # too far off to push in: pick it up again
            grasp(colour)
        else:
            raise TaskFailed(f"place {colour}")
        op.move(op.follower_tcp() + (0, 0, high - op.follower_tcp()[2]), tol=0.02, via=True)
    _finish(op, rest=start + rng.normal(0, 0.02, 3))


# ----------------------------------------------------------------------------- matcha
def matcha_plan(op, model, data, notes) -> None:
    import math

    import humanoid_mujoco_scenes.matcha.scene as S
    from scipy.spatial.transform import Rotation

    rng, T = op.rng, S.T
    rim = T + S.CUP["wall"] + S.CUP["h"]
    high = T + 0.24 + rng.uniform(-0.01, 0.01)          # a held tool's foot clears everything on the table
    # A handle's top this far above the tool point: short of the palm (35 mm up), and on the ladle's the jaw tips
    # stay above the cup's rim beside it.
    palm = 0.017 + rng.uniform(-0.002, 0.002)
    # Tipped, the hand lies level beside the cup: turned a little, the jaws stay off the whisk's handle.
    pour_yaw = math.radians(rng.uniform(-12, -6))

    def pose(body):
        b = model.body(body).id
        return data.xpos[b], data.xmat[b].reshape(3, 3)

    def take(body: str, post_x: float, grip_z: float, top: float, lift: float) -> None:
        """Grasp a tool by its handle post (``post_x`` from the body's origin, up to ``top`` above it), tool point
        ``grip_z`` above the origin, and lift it straight up."""
        for attempt in range(3):
            if pose(body)[1][2, 2] < 0.9:
                raise TaskFailed(f"{body} fallen over")
            b = op.see(body)
            yaw = op.see_yaw(body, symmetry=2 * math.pi)
            hx, hy = b[0] + post_x * math.cos(yaw), b[1] + post_x * math.sin(yaw)
            # jaws nearly closed on the way down: the ladle's and the pitcher's posts stand close to the cup
            op.arc((hx, hy, b[2] + top + op.jaw_half + 0.015), high, R=op.down(yaw), grip=rng.uniform(0.5, 0.58), tol=0.004,
                   axes=(1, 1, 0))
            op.move((hx, hy, b[2] + grip_z), tol=0.004)
            op.set_grip(1.0)
            op.move((hx, hy, b[2] + grip_z + lift), tol=0.01, corrections=0, axes=(0, 0, 1), speed=0.7)
            if pose(body)[0][2] > b[2] + 0.6 * lift:        # it came up with the gripper
                return
            notes.append(f"regrasp {body}")
            op.set_grip(0.5)
        raise TaskFailed(f"grasp {body}")

    def put(body: str, x: float, y: float, z: float, rest: str | None = None) -> None:
        """Stand the held tool with its origin at (x, y, z), let go and come up off its handle. ``rest``: the ring or
        holder it goes back into, lined up by eye first."""
        p, Rb = pose(body)
        # A vessel can slip in the jaws while tipped and hang crooked: stood down like that it topples, so the wrist
        # tilts the other way until it is upright (the whisk's deep holder rights it anyway).
        Rt = (data.xmat[op.hand].reshape(3, 3) @ op.R_down.T).T @ Rb
        lean = 0.0 if body == "whisk" else float(np.clip(math.degrees(math.atan2(Rt[0, 2], Rt[2, 2])), -40, 40))
        if abs(lean) > 5:
            notes.append(f"{body} crooked in the hand ({lean:.0f} deg)")
        off = Rotation.from_euler("y", -lean, degrees=True).as_matrix() @ Rt @ Rb.T @ (op.follower_tcp() - p)
        op.arc((x + off[0], y + off[1], z + off[2] + 0.02), high, R=op.down(0.0, -lean), tol=0.004, land=0.7)
        for _ in range(4 if rest else 0):
            err = op.see_offset(body, rest)[:2]
            if np.linalg.norm(err) < 0.002:
                break
            op.nudge((err[0], err[1], 0.0))
        x, y = op.follower_tcp()[:2] - off[:2]               # straight down from where the hand is now
        op.move((x + off[0], y + off[1], z + off[2] + 0.003), tol=0.004, corrections=0, speed=0.6)
        op.settle(limit=0.3)
        op.set_grip(rng.uniform(0.45, 0.55))
        tcp = op.follower_tcp()
        op.move((tcp[0], tcp[1], tcp[2] + 0.07), tol=0.02, via=True)

    def tip(body: str, lip, corner, clear: float, tilts, enough) -> None:
        """Carry the held vessel to the cup and tip it (wrist pitch) so it empties over its far lip. ``lip`` and
        ``corner`` (the foot below it): points in the vessel's frame, kept ``clear`` above the cup's rim."""
        p, Rb = pose(body)
        grip = Rb.T @ (op.follower_tcp() - p)                # where the tool point holds it
        c = op.see("cup")
        Rz = Rotation.from_euler("z", pour_yaw).as_matrix()

        def hand(tilt):
            Ry = Rotation.from_euler("y", tilt, degrees=True).as_matrix()
            a, b = Rz @ Ry @ (np.asarray(lip) - grip), Rz @ Ry @ (np.asarray(corner) - grip)
            return np.array([c[0] - a[0], c[1] - a[1], rim + clear - min(a[2], b[2])])

        op.arc(hand(0.0), max(high, hand(0.0)[2]), R=op.down(pour_yaw), tol=0.006, land=0.6)
        done = []
        for tilt in tilts:
            if len(done) >= 2 and enough():
                break
            op.move(hand(tilt), R=op.down(pour_yaw, tilt), tol=0.008, corrections=1, speed=0.7)
            done.append(tilt)
            op.pause(0.2, 0.5)                               # watch it run out
        for _ in range(2):
            if enough():
                break
            notes.append(f"shake {body}")
            tcp = op.follower_tcp()
            op.move(tcp + (0, 0, 0.012), tol=0.01, corrections=0, speed=1.5)
            op.move(tcp, tol=0.01, corrections=0, speed=1.5)
            op.pause(0.3, 0.6)
        # Level again the way it came (its foot swings back over the cup), unhurried: whipped back, it slips in the jaws.
        for tilt in done[-2::-1]:
            op.move(hand(tilt), R=op.down(pour_yaw, tilt), tol=0.02, corrections=0, speed=0.8)
        op.move(hand(0.0), R=op.down(pour_yaw), tol=0.02, corrections=0, speed=0.8)
        if not enough():
            raise TaskFailed(f"pour from {body}")

    op.pause(0.3, 0.8)
    start = op.follower_tcp()

    # 1. spoon. The ladle goes down beyond its ring, not back in it: there its handle is under the palm (16 cm wide)
    # when the cup is picked up.
    take("ladle", S.LADLE_R + 0.002 + S.HANDLE / 2, S.LADLE_TOP - palm, S.LADLE_TOP, 0.04)
    tip("ladle", (-S.LADLE_R, 0, S.LADLE_H + 0.002), (-S.LADLE_R - 0.002, 0, 0), 0.025, (-40, -75, -100, -120),
        lambda: S.balls_in_cup(model, data, "powder") >= S.POWDER_NEEDED)
    ring = op.see("ladle_rest")
    put("ladle", ring[0] - 0.02 + rng.uniform(-0.01, 0.01), ring[1] + 0.085 + rng.uniform(-0.01, 0.01), T)

    # 2. pour: jaws a good centimetre above the pitcher's rim (they overhang it: touching it on the way down turns
    # the pitcher)
    op.glance()
    home = pose("pitcher")[0].copy()
    ph = S.PITCHER["wall"] + S.PITCHER["h"]
    outer = S.PITCHER["r"] + S.PITCHER["wall"]
    take("pitcher", outer + S.HANDLE / 2, ph + op.jaw_half + 0.011, ph + S.PITCHER_HANDLE - 0.008, 0.04)
    tip("pitcher", (-S.PITCHER["r"], 0, ph), (-outer, 0, 0), 0.03, (-35, -65, -90, -110, -125),
        lambda: S.balls_in_cup(model, data, "water") >= S.WATER_NEEDED + 3)
    put("pitcher", home[0] + rng.uniform(-0.01, 0.01), home[1] + rng.uniform(-0.01, 0.01), T)

    # 3. whisk: stir in circles, tines among the drink, then back in the holder
    op.glance()
    take("whisk", 0.0, 0.10 - palm, 0.10, 0.07)
    off = op.follower_tcp() - pose("whisk")[0]
    c = op.see("cup")
    dip = T + S.CUP["wall"] + 0.048 + 0.022 + off[2]      # tines' foot a couple of balls above the cup's floor
    op.arc((c[0] + off[0], c[1] + off[1], rim + 0.048 + 0.02 + off[2]), high, R=op.down(), tol=0.005, land=0.7)
    op.move((c[0] + off[0], c[1] + off[1], dip), tol=0.005, corrections=0, speed=0.6)
    r, a, turn = rng.uniform(0.009, 0.012), rng.uniform(0, 2 * math.pi), rng.choice([-1, 1])
    for _ in range(40):
        if S.whisk_path(data) >= S.WHISK_PATH + 0.02:
            break
        a += turn * rng.uniform(1.3, 2.2)
        c = pose("cup")[0]
        op.move((c[0] + off[0] + r * math.cos(a), c[1] + off[1] + r * math.sin(a), dip), tol=0.006, corrections=0, via=True)
    else:
        raise TaskFailed("whisk")
    tcp = op.follower_tcp()
    op.move((tcp[0], tcp[1], rim + 0.048 + 0.02 + off[2]), tol=0.01, corrections=0, speed=0.7)   # straight up out of the cup
    holder = op.see("whisk_holder")
    put("whisk", holder[0], holder[1], T + 0.003 + 0.05, rest="whisk_holder")

    # 4. serve: jaws across the cup, turned so the fingers and the palm go down clear of the whisk
    op.glance()
    (tx0, tx1), (ty0, ty1) = S.TRAY
    cup_yaw = math.radians(rng.uniform(20, 30))
    grip_z = 0.054 + rng.uniform(-0.004, 0.004)
    for attempt in range(3):
        c = op.see("cup")
        op.arc((c[0], c[1], rim + op.jaw_half + 0.02), high, R=op.down(cup_yaw), grip=rng.uniform(0.1, 0.2), tol=0.005,
               axes=(1, 1, 0))
        op.move((c[0], c[1], T + grip_z), tol=0.004)
        op.set_grip(1.0)
        op.move((c[0], c[1], T + grip_z + 0.04), tol=0.01, corrections=0, axes=(0, 0, 1), speed=0.6)
        if pose("cup")[0][2] > T + 0.02:
            break
        notes.append("regrasp cup")
        op.set_grip(0.15)
    else:
        raise TaskFailed("grasp cup")
    off = op.follower_tcp() - pose("cup")[0]
    x, y = (tx0 + tx1) / 2 + rng.uniform(-0.01, 0.01), (ty0 + ty1) / 2 + rng.uniform(-0.006, 0.006)
    op.arc((x + off[0], y + off[1], T + 0.006 + off[2] + 0.015), T + 0.05 + off[2], R=op.down(0.0), tol=0.006, speed=0.7,
           land=0.7)                                         # carried low and steady: nothing slops out
    op.move((x + off[0], y + off[1], T + 0.006 + off[2] + 0.002), tol=0.004, corrections=0, speed=0.5)
    op.settle()
    op.set_grip(rng.uniform(0.1, 0.2))
    tcp = op.follower_tcp()
    op.move((tcp[0], tcp[1], high), tol=0.02, via=True)
    _finish(op, rest=start + rng.normal(0, 0.02, 3))


TASKS: dict[str, Task] = {
    "drawer_stow": Task(drawer_plan, "put the blocks in the drawer", grasp_pitch_deg=30.0),
    "drawer_stow_two": Task(drawer_plan, "put the blocks in the drawer", grasp_pitch_deg=30.0),
    "peg_insert": Task(peg_plan, "insert the peg into the hole", limit_avoid=0.0),   # null space hurt the insert
    "zip_tie": Task(zip_plan, "pull the zip tie tight"),
    "duplo": Task(duplo_plan, "stack the duplo bricks", grasp_pitch_deg=30.0, limit_avoid=0.02),
    "matcha": Task(matcha_plan, "make the matcha and serve it on the tray"),
}
