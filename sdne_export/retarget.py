"""Transfer only shared named local motions between authored SDNE bind rigs."""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from .motion import Bone, Skeleton


def _rotation_length(value):
    return sqrt(sum(component * component for component in value))


def _normalize(value):
    length = _rotation_length(value)
    if length < 1e-8:
        raise ValueError("Degenerate authored bind rotation")
    return tuple(component / length for component in value)


def _product(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


@dataclass(frozen=True)
class Binding:
    source_index: int
    target_index: int
    source: Bone
    target: Bone

    def apply_position(self, key):
        return tuple(old + (value - bind) for old, value, bind
                     in zip(self.target.local.position, key, self.source.local.position))

    def apply_rotation(self, key):
        sx, sy, sz, sw = _normalize(self.source.local.rotation)
        return _normalize(_product(_product(_normalize(self.target.local.rotation),
                                           (-sx, -sy, -sz, sw)), _normalize(key)))


def map_shared_rig(source: Skeleton, target: Skeleton) -> tuple[list[Binding], list[str]]:
    """Map same-name joints only when the entire shared ancestor chain agrees."""
    target_by_name = {bone.name: index for index, bone in enumerate(target.bones)}
    if len(target_by_name) != len(target.bones) or len({b.name for b in source.bones}) != len(source.bones):
        raise ValueError("Duplicate bone names in an authored animation rig")
    links = {}
    rejected = []
    bindings = []
    for source_index, bone in enumerate(source.bones):
        target_index = target_by_name.get(bone.name)
        peer = target.bones[target_index] if target_index is not None else None
        parent_matches = (peer is not None and
                          (peer.parent is None if bone.parent is None
                           else bone.parent in links and peer.parent == links[bone.parent]))
        if not parent_matches:
            rejected.append(bone.name)
            continue
        links[source_index] = target_index
        bindings.append(Binding(source_index, target_index, bone, peer))
    if not bindings:
        raise ValueError("The authored source and target rigs have no shared hierarchy")
    return bindings, rejected
