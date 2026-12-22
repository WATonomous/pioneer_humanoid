"""Self-collision for the whole-body Pioneer.

The robot's collision shapes overlap between parts that are close in the joint tree (head and torso, foot and shank, hand
and forearm), even standing still. So self-collision is on, but those pairs are filtered out: arms still hit the body and
legs, and legs still hit each other.
"""
from __future__ import annotations

from itertools import combinations

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg
from isaaclab.sim import schemas
from pxr import Usd, UsdPhysics

from pioneer_humanoid.leg_only import _spawn_coloured

# links this many joints apart or fewer don't collide
FILTER_DISTANCE = 3


def _filter_near_pairs(root: Usd.Prim) -> None:
    prims = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    bodies = {p.GetName(): p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    neighbours = {name: set() for name in bodies}
    for prim in prims:
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        ends = [t.name for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()) for t in rel.GetTargets()]
        if len(ends) == 2 and all(e in bodies for e in ends):
            neighbours[ends[0]].add(ends[1])
            neighbours[ends[1]].add(ends[0])
    if not any(neighbours.values()):
        raise RuntimeError(f"no joints found under {root.GetPath()}")

    near = set()
    for name in bodies:
        reached = {name}
        for _ in range(FILTER_DISTANCE):
            reached |= {n for r in reached for n in neighbours[r]}
        near |= {frozenset((name, other)) for other in reached - {name}}

    for pair in combinations(sorted(bodies), 2):
        if frozenset(pair) not in near:
            continue
        first, second = pair
        if bodies[first].HasAPI(UsdPhysics.ArticulationRootAPI):
            first, second = second, first
        targets = [bodies[second].GetPath()]
        # filtering against the articulation root's own prim would filter the whole robot: target its shapes instead
        if bodies[second].HasAPI(UsdPhysics.ArticulationRootAPI):
            targets = [p.GetPath() for p in Usd.PrimRange(bodies[second], Usd.TraverseInstanceProxies())
                       if p.HasAPI(UsdPhysics.CollisionAPI) and not p.HasAPI(UsdPhysics.ArticulationRootAPI)]
            if not targets:
                raise RuntimeError(f"no collision shapes under the articulation root {second}")
        relationship = UsdPhysics.FilteredPairsAPI.Apply(bodies[first]).CreateFilteredPairsRel()
        for target in targets:
            relationship.AddTarget(target)


@sim_utils.clone
def spawn_with_self_collision(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The robot's usual spawn, then self-collision switched on in the stage.

    Converts with self-collision off, so the cached USD other tasks share is unchanged. A module-level function, because
    the training config stores it by name.
    """
    off = cfg.replace(func=_spawn_coloured, articulation_props=cfg.articulation_props.replace(enabled_self_collisions=False))
    prim = _spawn_coloured(prim_path, off, translation, orientation, **kwargs)
    _filter_near_pairs(prim)
    schemas.modify_articulation_root_properties(str(prim.GetPath()), cfg.articulation_props)
    return prim


def with_self_collision(robot_cfg: ArticulationCfg) -> ArticulationCfg:
    """A copy of ``robot_cfg`` that spawns with self-collision on, between links more than FILTER_DISTANCE joints apart."""
    props = robot_cfg.spawn.articulation_props.replace(enabled_self_collisions=True)
    return robot_cfg.replace(spawn=robot_cfg.spawn.replace(func=spawn_with_self_collision, articulation_props=props))
