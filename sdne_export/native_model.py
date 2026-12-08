"""Produce a private ZOA model carrier from audited SDNE geometry.

The first-generation carrier below uses bone-parented rigid mesh nodes. Shared
and blended vertices remain in the source evidence and are counted explicitly
so visual acceptance can reject unsupported approximations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence
import struct

import numpy as np
from owner.maps import ani_format, mod_format

from .model import Mesh, triangle_ranges


@dataclass
class NativeEmission:
    carrier: mod_format.ModFile
    approximate_faces: int
    unweighted_faces: int
    output_triangles: int


def _point_row(position, matrix):
    return (np.append(position, 1.0) @ matrix)[:3]


def _direction_row(normal, matrix):
    value = normal @ matrix[:3, :3]
    length = np.linalg.norm(value)
    return value / length if length else value


def _select_bone(mesh: Mesh, vertices: tuple[int, int, int], rigid_bone: int | None):
    if rigid_bone is not None:
        return rigid_bone, False, False
    if mesh.weights is None:
        return 0, False, True
    influences = [Counter() for _ in vertices]
    for influence, vertex in zip(influences, vertices, strict=True):
        for joint, weight in mesh.weights[vertex]:
            if weight:
                influence[joint] += weight
    votes = Counter()
    for items in influences:
        votes.update(items)
    if not votes:
        return 0, False, True
    bone = min(votes, key=lambda index: (-votes[index], index))
    inexact = any(influence.get(bone, 0) != sum(influence.values()) for influence in influences)
    return bone, inexact, any(not influence for influence in influences)


def _new_mesh(
    name: str,
    parent: int,
    material: int,
    world: np.ndarray,
    triangles: Sequence[tuple[int, int, int]],
    positions: np.ndarray,
    normals: np.ndarray,
    uvs: Sequence[tuple[float, float]],
) -> mod_format.Node:
    inverse = np.linalg.inv(world)
    point_slots = {}
    vertex_bytes = bytearray()
    index_bytes = bytearray()
    local_positions = []
    for triangle in triangles:
        for source_index in triangle:
            if source_index not in point_slots:
                point = _point_row(positions[source_index], inverse)
                normal = _direction_row(normals[source_index], inverse)
                point_slots[source_index] = len(point_slots)
                local_positions.append(point)
                vertex_bytes.extend(struct.pack("<8f", *point, *normal, *uvs[source_index]))
            index_bytes.extend(struct.pack("<H", point_slots[source_index]))
    return mod_format.Node(
        name=name,
        kind=mod_format.NODE_MESH,
        vertex_format=mod_format.VF_POS_NORMAL_UV,
        parent=parent,
        world_tm=tuple(world.ravel()),
        offset_tm=tuple(inverse.ravel()),
        bbox_min=tuple(np.min(local_positions, axis=0)),
        bbox_max=tuple(np.max(local_positions, axis=0)),
        mesh=mod_format.Mesh(
            vertex_count=len(point_slots),
            vertex_data=bytes(vertex_bytes),
            index_data=bytes(index_bytes),
            groups=[mod_format.MaterialGroup(0, len(triangles), material)],
        ),
    )


def emit_rigid_model(
    mesh: Mesh,
    skeleton: Sequence[ani_format.SkeletonBone],
    model_to_target: np.ndarray,
    textures: Sequence[str],
    animations: Sequence[mod_format.Animation],
    collision: Sequence[mod_format.OBB] = (),
    material_colours: Sequence[tuple[tuple[float, ...], tuple[float, ...]]] = (),
    attachment_aliases: dict[str, str] | None = None,
) -> NativeEmission:
    """Build a carrier for explicit appearance and deformation trials."""
    if mesh.primitive != 0:
        raise ValueError("Rigid emitter requires a triangle-list model")
    parts = triangle_ranges(mesh)
    if len(skeleton) == 0 or not mesh.normals or not mesh.uvs or not textures:
        raise ValueError("A rig, complete vertex channels, and textures are required")
    if len(textures) != len(mesh.materials):
        raise ValueError("Every source material must have a mapped native texture")
    if len({bone.name for bone in skeleton}) != len(skeleton):
        raise ValueError("Duplicate native bone names would make actions ambiguous")
    if model_to_target.shape != (4, 4) or not np.isfinite(model_to_target).all():
        raise ValueError("Invalid model coordinate transform")
    positions = np.asarray([_point_row(point, model_to_target) for point in mesh.positions])
    normal_matrix = np.eye(4)
    normal_matrix[:3, :3] = np.linalg.inv(model_to_target[:3, :3]).T
    normals = np.asarray([_direction_row(normal, normal_matrix) for normal in mesh.normals])
    reverse_winding = np.linalg.det(model_to_target[:3, :3]) < 0
    worlds = []
    nodes = []
    for index, bone in enumerate(skeleton):
        if not -1 <= bone.parent < index:
            raise ValueError(f"Non-parent-first rig at {bone.name}")
        local = np.asarray(bone.local_tm or ani_format.compose(bone.scale, bone.rotation, bone.translation)).reshape((4, 4))
        world = local if bone.parent < 0 else local @ worlds[bone.parent]
        worlds.append(world)
        nodes.append(mod_format.Node(
            name=bone.name,
            kind=mod_format.NODE_HELPER,
            local_tm=tuple(local.ravel()),
            world_tm=tuple(world.ravel()),
            offset_tm=tuple(np.linalg.inv(world).ravel()),
            scale=bone.scale,
            rotation=bone.rotation,
            position=bone.translation,
            parent=bone.parent,
            index=index,
        ))
    bone_indices = {bone.name: index for index, bone in enumerate(skeleton)}
    for alias, target in (attachment_aliases or {}).items():
        if alias in bone_indices or target not in bone_indices:
            raise ValueError(f"Attachment alias lacks an unambiguous source joint: {alias}")
        parent = bone_indices[target]
        world = worlds[parent]
        nodes.append(mod_format.Node(
            name=alias, kind=mod_format.NODE_DUMMY, local_tm=mod_format.IDENTITY,
            world_tm=tuple(world.ravel()), offset_tm=tuple(np.linalg.inv(world).ravel()),
            parent=parent, index=len(nodes),
        ))
    groups = defaultdict(list)
    covered = 0
    approximate = 0
    unweighted = 0
    for part in parts:
        stop = part.first_index + part.index_count
        for idx in range(part.first_index, stop, 3):
            source = mesh.indices[idx:idx + 3]
            bone, inexact, missing = _select_bone(mesh, source, part.bone)
            if not 0 <= bone < len(worlds):
                raise ValueError(f"Mesh uses a bone outside its bound rig: {bone}")
            triangle = (source[0], source[2], source[1]) if reverse_winding else source
            groups[bone, part.material].append(triangle)
            covered += 1
            approximate += int(inexact)
            unweighted += int(missing)
    for (bone, material), triangles in sorted(groups.items()):
        for start in range(0, len(triangles), 20000):
            node = _new_mesh(
                f"sd2_mesh_{len(nodes)}", bone, material, worlds[bone], triangles[start:start + 20000],
                positions, normals, mesh.uvs,
            )
            node.index = len(nodes)
            nodes.append(node)
    padded_paths = [path.replace("/", chr(92)) for path in [*textures, *([textures[0]] * max(0, 10 - len(textures)))]]
    defaults = mod_format.Material()
    if material_colours and len(material_colours) != len(textures):
        raise ValueError("Material colour bindings differ from source material count")
    colours = list(material_colours) or [(defaults.diffuse, defaults.ambient)] * len(textures)
    colours += [colours[0]] * (len(padded_paths) - len(colours))
    carrier = mod_format.ModFile(
        materials=[mod_format.Material(diffuse=diffuse, ambient=ambient, texture=texture)
                   for texture, (diffuse, ambient) in zip(padded_paths, colours)],
        kudiz_materials=[mod_format.KudizMaterial(
            diffuse=diffuse, ambient=ambient, textures=[texture, "", "", ""])
            for texture, (diffuse, ambient) in zip(padded_paths, colours)],
        bone_names=[bone.name for bone in skeleton],
        nodes=nodes,
        animations=list(animations),
        obbs=list(collision),
    )
    if errors := mod_format.validate(carrier):
        raise ValueError("Invalid native carrier: " + "; ".join(errors))
    return NativeEmission(carrier, approximate, unweighted, covered)
