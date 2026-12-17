"""Convert source weapon geometry into native material and model carriers."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import re
import struct

import numpy as np

from owner.maps import ani_format, mod_format

from .candidate import AXIS, _material_paths, _xml_materials, rest_to_native
from .model import parse_mesh, triangle_ranges
from .motion import parse_model_skeleton
from .native_model import _direction_row, _point_row, emit_rigid_model
from .roster import AssetIndex


def _filter_weapon_submeshes(mesh, role_tag: str):
    """Strip stowed *_hold submeshes on active weapons, or active blade submeshes on stowed hilts."""
    if not mesh.material_names:
        return mesh
    hold_mats: set[int] = set()
    active_blade_mats: set[int] = set()
    for mi, mname in enumerate(mesh.material_names):
        ml = mname.lower()
        if any(tok in ml for tok in ("blade_hold", "hold_blade", "_hold", "/hold", "stowed", "folded")):
            hold_mats.add(mi)
        elif "blade" in ml:
            active_blade_mats.add(mi)
    # On a physical axe blade_hold is the metal blade carrier, not an
    # alternate folded weapon. The glowing edge does not touch the shaft.
    if role_tag in ("melee", "melee_dual"):
        names = {n.casefold() for n in mesh.material_names}
        hold_mats = {
            i for i in hold_mats if not (
                mesh.material_names[i].casefold().endswith("/blade_hold")
                and mesh.material_names[i].casefold().removesuffix("_hold") in names
                and mesh.material_names[i].casefold().rsplit("/", 1)[0] + "/grip_stick" in names
            )
        }
    if role_tag == "stowed_saber":
        drop_mats = active_blade_mats if (hold_mats and active_blade_mats) else set()
    else:
        drop_mats = hold_mats
    if not drop_mats:
        return mesh
    parts = triangle_ranges(mesh)
    kept_parts = [p for p in parts if p.material not in drop_mats]
    if not kept_parts or len(kept_parts) == len(parts):
        return mesh
    new_indices: list[int] = []
    new_submeshes = []
    for part in kept_parts:
        first_idx = len(new_indices)
        new_indices.extend(mesh.indices[part.first_index : part.first_index + part.index_count])
        new_submeshes.append(replace(part, first_index=first_idx))
    return replace(mesh, indices=tuple(new_indices), submeshes=new_submeshes)


def compile_weapon_model(
    index: AssetIndex, logical_model: str, prefix: str, scale: float, *,
    native_material_colours: bool = False, allow_mesh_diffuse: bool = False,
    toon_enhance: bool = False, role_tag: str = "melee",
) -> tuple[dict, dict[str, bytes]]:
    """Transfer a prefab's own weapon mesh, UVs and authored diffuse textures."""
    if not re.fullmatch(r"[a-z0-9]{3,18}", prefix) or not 0.001 <= scale <= 10:
        raise ValueError("Invalid private weapon model prefix or scale")
    raw = index.read(logical_model)
    mesh = _filter_weapon_submeshes(parse_mesh(raw), role_tag)
    rig = parse_model_skeleton(raw)
    if rig is None and mesh.weights:
        raise ValueError("Weighted weapon model requires its authored rig")
    if mesh.weights is None:
        skeleton = [
            ani_format.SkeletonBone(name="NULL", parent=-1, translation=(0.0, 0.0, 0.0),
                                    rotation=(0.0, 0.0, 0.0, 1.0)),
        ]
        if rig is not None:
            rig_bones = rest_to_native(rig, scale)
            used_names = {"NULL"}
            for b in rig_bones:
                bname = b.name if b.name not in used_names else f"{b.name}_rig"
                used_names.add(bname)
                skeleton.append(replace(
                    b,
                    name=bname,
                    parent=(0 if b.parent < 0 else b.parent + 1),
                ))
    else:
        skeleton = rest_to_native(rig, scale)
    material_xml = logical_model + "_data/materials.xml"
    resources: dict[str, bytes] = {}
    material_source = index.describe(material_xml)
    if not material_source["asset_path"] and allow_mesh_diffuse:
        authored = {}
    else:
        authored = _xml_materials(
            index, material_xml,
            use_authored_ambient=native_material_colours,
        )
    textures, colours = _material_paths(
        mesh, index, resources, prefix, authored,
        bake_tint=not native_material_colours,
        toon_enhance=toon_enhance,
        material_xml=material_xml if material_source["asset_path"] else None,
    )
    basis = np.eye(4)
    basis[:3, :3] = AXIS * scale
    emission = emit_rigid_model(mesh, skeleton, basis, textures, (), material_colours=colours)
    if authored and native_material_colours and toon_enhance:
        from .emission import authored_slots, apply_emission
        slots = authored_slots(emission.carrier, index, [(raw, material_xml)])
        apply_emission(emission.carrier, index, slots)
    model_path = f"mdrs/{prefix}.mod"
    native = resources[model_path] = mod_format.serialize(emission.carrier)
    if mod_format.serialize(mod_format.parse(native)) != native:
        raise ValueError("Native weapon model failed the byte-exact round trip")
    return {
        "source_model": index.describe(logical_model),
        "source_materials": material_source,
        "diffuse_source": "authored-material" if authored else "embedded-source-geometry",
        "native_model": model_path,
        "triangles": emission.output_triangles,
        "approximate_deformation_triangles": emission.approximate_faces,
        "resource_sha256": {path: sha256(content).hexdigest() for path, content in sorted(resources.items())},
    }, resources


def mount_weapon_model(
    body: mod_format.ModFile, weapon: mod_format.ModFile, target_mesh: str,
    source_marker: str, target_marker: str,
) -> None:
    """Replace one native drawable while keeping its animation and muzzle nodes."""
    def unique(model: mod_format.ModFile, name: str) -> tuple[int, mod_format.Node]:
        matches = [(offset, node) for offset, node in enumerate(model.nodes) if node.name == name]
        if len(matches) != 1:
            raise ValueError(f"Weapon mounting needs one node named {name}")
        return matches[0]

    target_index, target = unique(body, target_mesh)
    _, target_socket = unique(body, target_marker)
    _, source_socket = unique(weapon, source_marker)
    if target_socket.parent != target_index:
        raise ValueError("The target marker must be attached directly to the replaced mesh")
    if len(body.materials) != len(body.kudiz_materials) or len(weapon.materials) != len(weapon.kudiz_materials):
        raise ValueError("Weapon mounting requires aligned native material tables")
    transform = (
        np.linalg.inv(np.asarray(source_socket.world_tm).reshape(4, 4))
        @ np.asarray(target_socket.world_tm).reshape(4, 4)
        @ np.linalg.inv(np.asarray(target.world_tm).reshape(4, 4))
    )
    if not np.allclose(transform[:3, :3] @ transform[:3, :3].T, np.eye(3), atol=1e-4):
        raise ValueError("The weapon markers do not define a rigid transform")
    material_base = len(body.materials)
    points = []
    vertices = bytearray()
    indices = bytearray()
    groups = []
    for node in weapon.nodes:
        mesh = node.mesh
        if mesh is None:
            continue
        if node.vertex_format != mod_format.VF_POS_NORMAL_UV or mesh.bones:
            raise ValueError(f"Unsupported weapon vertices in {node.name}")
        local = np.asarray(node.world_tm).reshape(4, 4) @ transform
        reverse_winding = np.linalg.det(local[:3, :3]) < 0
        base = len(points)
        for vertex in struct.iter_unpack("<8f", mesh.vertex_data):
            position = _point_row(vertex[:3], local)
            normal = _direction_row(vertex[3:6], local)
            points.append(position)
            vertices.extend(struct.pack("<8f", *position, *normal, *vertex[6:]))
        if len(points) > 65536:
            raise ValueError("Mounted weapon exceeds the native mesh index range")
        for group in mesh.groups:
            groups.append(mod_format.MaterialGroup(
                len(indices) // 2 + group.start_index, group.face_count, material_base + group.material))
        for a, b, c in struct.iter_unpack("<3H", mesh.index_data):
            if reverse_winding:
                b, c = c, b
            indices.extend(struct.pack("<3H", base + a, base + b, base + c))
    if not points or not indices:
        raise ValueError("Mounted weapon has no native drawable mesh")
    body.materials.extend(weapon.materials)
    body.kudiz_materials.extend(weapon.kudiz_materials)
    target.kind = mod_format.NODE_MESH
    target.vertex_format = mod_format.VF_POS_NORMAL_UV
    target.mesh = mod_format.Mesh(vertex_count=len(points), vertex_data=bytes(vertices),
                                  index_data=bytes(indices), groups=groups)
    target.bbox_min = tuple(np.min(points, axis=0))
    target.bbox_max = tuple(np.max(points, axis=0))
    body.mesh_count = None


def attach_authored_weapon(
    body: mod_format.ModFile, weapon: mod_format.ModFile, socket_name: str, prefix: str,
) -> int:
    """Attach the native carrier using the SD2 spawn attachment's identity offset."""
    matches = [(index, node) for index, node in enumerate(body.nodes) if node.name == socket_name]
    if len(matches) != 1:
        raise ValueError(f"Authored attach joint must exist exactly once: {socket_name}")
    if not re.fullmatch(r"[a-z0-9_]{3,18}", prefix):
        raise ValueError("Invalid authored weapon node prefix")
    if len(body.materials) != len(body.kudiz_materials) or len(weapon.materials) != len(weapon.kudiz_materials):
        raise ValueError("Weapon mounting requires aligned native material tables")

    socket_index, socket = matches[0]
    mount = np.asarray(socket.world_tm).reshape(4, 4)
    first_node = len(body.nodes)
    first_material = len(body.materials)
    nodes = []
    existing_names = {node.name for node in body.nodes}
    triangles = 0
    for offset, original in enumerate(weapon.nodes):
        if not -1 <= original.parent < offset:
            raise ValueError("Authored weapon nodes must be in parent-first order")
        name = f"{prefix}_{original.name}"
        if name in existing_names:
            raise ValueError(f"Repeated authored weapon node {name}")
        existing_names.add(name)
        world = np.asarray(original.world_tm).reshape(4, 4) @ mount
        mesh = original.mesh
        if mesh is not None:
            if mesh.bones:
                raise ValueError("Weapon meshes with independent skin weights require a separate carrier")
            mesh = replace(mesh, groups=[replace(group, material=first_material + group.material)
                                         for group in mesh.groups])
            triangles += mesh.face_count
        parent = socket_index if original.parent == -1 else first_node + original.parent
        node = replace(original, name=name, parent=parent, index=first_node + offset,
                       world_tm=tuple(world.ravel()), offset_tm=tuple(np.linalg.inv(world).ravel()),
                       mesh=mesh)
        nodes.append(node)
    if not triangles:
        raise ValueError("Authored weapon has no visible triangles")
    body.materials.extend(weapon.materials)
    body.kudiz_materials.extend(weapon.kudiz_materials)
    body.nodes.extend(nodes)
    body.mesh_count = None
    return triangles


def bind_native_muzzle(model: mod_format.ModFile, native_socket: str, source_socket: str) -> None:
    """Keep the native launcher name at the source weapon's authored muzzle."""
    if not native_socket or ";" in native_socket or "\0" in native_socket:
        raise ValueError("Expected one native projectile socket name")
    if len(native_socket.encode("utf-16-le")) >= 256:
        raise ValueError("Native projectile socket name does not fit the model")
    if any(node.name == native_socket for node in model.nodes):
        raise ValueError(f"A node already uses native projectile socket {native_socket}")
    matches = [(i, node) for i, node in enumerate(model.nodes) if node.name == source_socket]
    if len(matches) != 1:
        raise ValueError(f"Authored projectile socket must exist exactly once: {source_socket}")
    index, node = matches[0]
    model.nodes.append(mod_format.Node(name=native_socket, parent=index, index=len(model.nodes),
                                       world_tm=node.world_tm, offset_tm=node.offset_tm))
