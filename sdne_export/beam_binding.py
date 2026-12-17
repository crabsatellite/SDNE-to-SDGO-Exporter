"""Bind ranged presentation to physical mounts and verified native launch frames."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
import math
import re
import struct

import numpy as np

from owner.maps import ani_format, mod_format
from .animation_events import parse_effect_bindings, parse_effect_target_prefix
from .candidate import position_to_native, rotation_to_native
from .retarget_1stgen import _quat_from_row_matrix
from .weapons import bind_native_muzzle


@dataclass(frozen=True)
class RangedSockets:
    attachments: dict[int, list[str]]
    aliases: dict[str, str]
    unresolved: dict[int, str]


@dataclass(frozen=True)
class BuiltinMuzzles:
    slots: dict[int, dict[str, str]]
    sources: dict[int, dict]
    unresolved: dict[int, str]


_NON_MUZZLE = re.compile(r"boost|center|headlight|steam|wing|dust|smoke|shield|saber|sword", re.I)
_MUZZLE = re.compile(r"bazoo[ck]a|rifle|riple|lifle|gun|cannon|launcher|missile|muzzle|grenad|vulcan", re.I)
_ATTACK_SLOT = re.compile(r"atk0([1-9])(?:_|$)", re.I)
_HEAD_GUN = re.compile(r"head[ _]*(?:machine[ _]*gun|vulcan)", re.I)
_HEAD = re.compile(r"bip0*1 head$", re.I)
_NATIVE_HEAD = re.compile(r"(?:bip0*1 head|(?:\d+_)?head)$", re.I)
_FOREARM = re.compile(r"(?:bip0*1 [lr] forearm|bip[lr]02|[lr]02)$", re.I)
_HEAVY_MUZZLE = re.compile(r"(?:bazoo[ck]a|cannon|120mm|gatling|mortar)", re.I)
_AUTHORED_TIP = re.compile(r"dummy[_ ]?po(?:in|ni)t[_ ]?\d+$", re.I)


def _names(names):
    return list({name.casefold(): name for name in names if name}.values())


def _muzzle_frames(events):
    if events is None:
        return {}
    result = {}
    for frame, records in events.frames:
        if frame < 0:
            continue
        names = [
            mod_format.decode_wstr(record[44:])[0].strip()
            for record in records
            if len(record) == mod_format.ANIM_EVENT_SIZE
            and struct.unpack_from("<i", record, 4)[0] == 6
        ]
        if names:
            result[frame] = _names(names)
    return result


def launch_frame_pairs(action, native_action, socket_name):
    """Pair muzzle flashes explicitly bound to this weapon's socket."""
    key = socket_name.casefold()
    frames = [
        [frame for frame, names in _muzzle_frames(clip.events).items()
         if any(name.casefold() == key for name in names)]
        for clip in (action, native_action)
    ]
    return list(zip(*frames, strict=True)) if len(frames[0]) == len(frames[1]) else []


def native_ranged_muzzles(stock_model, stock_slots, attack_slots):
    """Recover native muzzle names by logical weapon slot, keeping native twin emitters."""
    names = defaultdict(list)
    stock_nodes = {node.name.casefold() for node in stock_model.nodes}
    for native_slot, logical_slot in attack_slots.items():
        names[logical_slot].extend(stock_slots.get(logical_slot, ()))
        for action in stock_model.animations:
            match = _ATTACK_SLOT.match(action.name)
            if not match or int(match[1]) != native_slot:
                continue
            names[logical_slot].extend(
                name for frame_names in _muzzle_frames(action.events).values()
                for name in frame_names
                if name.casefold() in stock_nodes and _MUZZLE.search(name) and not _NON_MUZZLE.search(name)
            )
    return {slot: _names(values) for slot, values in names.items()}


def _authored_launch_targets(effect_data, resource_markers, action_clips=()):
    parsed = parse_effect_bindings(effect_data)
    prefix = parse_effect_target_prefix(effect_data, parsed["unparsed_effect_table"]["offset"])
    target_key = parsed["version"] - 2
    selected = {name.casefold() for name in action_clips}
    referenced = defaultdict(list)
    for clip, events in parsed["clips"].items():
        if selected and clip.casefold() not in selected:
            continue
        for event, bindings in events.items():
            for binding in bindings:
                referenced[binding["words"][target_key]].append({"clip": clip, "event": event})

    matches = []
    for target in prefix["targets"]:
        name = re.sub(r"[^a-z0-9]", "", target["resource"].casefold().replace("\\", "/").rsplit("/", 1)[-1])
        used_by = referenced.get(target["index"])
        if (
            used_by and target["kind"] == "particle"
            and "loop" not in name and any(marker in name for marker in resource_markers)
        ):
            matches.append({**target, "used_by": used_by})
    return matches


def authored_body_launch_nodes(effect_data, source_bone_names, resource_markers, *, action_clips=()):
    """Return body fire nodes with their exact source particle records as evidence."""
    matches = {}
    for target in _authored_launch_targets(effect_data, resource_markers, action_clips):
        index = target["bone_index"]
        if 0 <= index < len(source_bone_names):
            matches.setdefault(source_bone_names[index], target)
    return matches


def body_muzzle_nodes(model, source_targets, scale):
    """Resolve a source body mount at the authored emitter offset."""
    by_name = {node.name.casefold(): node for node in model.nodes}
    mounted = []
    for source, target in source_targets.items():
        parent = by_name.get(source.casefold())
        if parent is None:
            continue
        position = position_to_native(target["position"], scale)
        margin = 2 * scale
        # A dedicated locator can differ slightly from the effect's muzzle offset.
        close = []
        parent_world = np.asarray(parent.world_tm).reshape(4, 4)
        target_world = np.asarray(position) @ parent_world[:3, :3] + parent_world[3, :3]
        for node in model.nodes:
            direct = node.parent == parent.index
            locator = re.search(r"point|ponit|tip|muzzle", node.name, re.I)
            branch = node.parent >= 0 and model.nodes[node.parent].parent == parent.index
            physical_locator = locator and node.mesh is None and (direct or branch)
            if physical_locator or (node.kind == mod_format.NODE_DUMMY and direct):
                distance = float(np.linalg.norm(np.asarray(node.world_tm[12:15]) - target_world))
                if distance <= margin:
                    close.append((distance, node.name))
        if close:
            mounted.append(min(close)[1])
            continue
        name = f"{source}_fire_{target['index']}"
        existing = by_name.get(name.casefold())
        if existing is not None:
            if existing.parent == parent.index and existing.position == position:
                mounted.append(existing.name)
            continue
        rotation = ani_format.quat_normalize(rotation_to_native(target["quaternion_wire"]))
        local = ani_format.compose((1.0, 1.0, 1.0), rotation, position)
        world = ani_format.mat_mul(local, parent.world_tm)
        muzzle = mod_format.Node(
            name=name, index=len(model.nodes), parent=parent.index, position=position, rotation=rotation,
            local_tm=local, world_tm=world, offset_tm=tuple(np.linalg.inv(np.asarray(world).reshape(4, 4)).ravel()),
        )
        model.nodes.append(muzzle)
        by_name[muzzle.name.casefold()] = muzzle
        mounted.append(muzzle.name)
    return mounted


def _branch_nodes(model, parent):
    for node in model.nodes:
        cursor = node.parent
        while cursor >= 0 and cursor != parent.index:
            cursor = model.nodes[cursor].parent
        if cursor == parent.index:
            yield node


def _rigid_world_vertices(node):
    if (
        node.mesh is None or not node.mesh.vertex_count or node.mesh.bones or "_ol" in node.name.casefold()
        or node.vertex_format not in (mod_format.VF_POS_NORMAL, mod_format.VF_POS_NORMAL_UV)
    ):
        return None
    points = np.asarray(node.mesh.vertices(node.vertex_format))[:, :3]
    world = np.asarray(node.world_tm).reshape(4, 4)
    return points @ world[:3, :3] + world[3, :3]


def _mesh_components(mesh, points):
    unique, remap = np.unique(np.round(points, 4), axis=0, return_inverse=True)
    edges = [set() for _ in unique]
    for a, b, c in mesh.faces():
        a, b, c = int(remap[a]), int(remap[b]), int(remap[c])
        edges[a].update((b, c))
        edges[b].update((a, c))
        edges[c].update((a, b))
    remaining = set(range(len(unique)))
    while remaining:
        indices = [remaining.pop()]
        for item in indices:
            connected = edges[item] & remaining
            indices.extend(sorted(connected))
            remaining.difference_update(connected)
        yield unique[indices]


def _shared_head_ports(model, stock_model, native, source_bones):
    """Match physical small head ports using the retained native outlets as evidence."""
    heads = [node for node in model.nodes if node.name.casefold() in source_bones and _HEAD.fullmatch(node.name)]
    stock_heads = [node for node in stock_model.nodes if _HEAD.fullmatch(node.name)] or [
        node for node in stock_model.nodes if _NATIVE_HEAD.fullmatch(node.name)
    ]
    if len(heads) != 1 or len(stock_heads) != 1 or not 1 <= len(native) <= 2:
        return {}
    head, = heads
    stock_head, = stock_heads
    source_origin, stock_origin = map(np.asarray, (head.world_tm[12:15], stock_head.world_tm[12:15]))
    parts = [(node, _rigid_world_vertices(node)) for node in _branch_nodes(model, head)]
    parts = [(node, points) for node, points in parts if points is not None and len(points)]
    if not parts:
        return {}
    size = float(np.ptp(np.vstack([points for _, points in parts])[:, 0]))
    if size <= 0:
        return {}
    small = []
    for node, points in parts:
        for component in _mesh_components(node.mesh, points):
            limits = np.ptp(component, axis=0)
            centre = component.mean(axis=0)
            if (
                12 <= len(component) <= 96 and 0.025 * size <= float(limits.max()) <= 0.18 * size
                and 0.32 * limits.max() <= limits.min()
                and abs(centre[0] - source_origin[0]) >= 0.09 * size and centre[2] < source_origin[2]
            ):
                muzzle = centre.copy()
                muzzle[2] = component[:, 2].min()
                small.append((node, muzzle, centre, component))
    matches = {}
    used = set()
    stock_branch = {node.index for node in _branch_nodes(stock_model, stock_head)}
    for marker in native:
        if marker.index not in stock_branch:
            return {}
        relative = np.asarray(marker.world_tm[12:15]) - stock_origin
        expected = source_origin + relative
        local = [(float(np.linalg.norm(centre - expected)), i)
                 for i, (_, _, centre, _) in enumerate(small)
                 if (centre[0] - source_origin[0]) * relative[0] > 0]
        local.sort()
        if (
            not local or local[0][0] > 0.32 * size or local[0][1] in used
            or (len(local) > 1 and local[1][0] - local[0][0] < 0.025 * size)
        ):
            return {}
        distance, choice = local[0]
        component_mesh, muzzle, _, component = small[choice]
        used.add(choice)
        matches[marker.name] = (head, muzzle, {
            "kind": "native_head_weapon_on_physical_source_port",
            "mesh": component_mesh.name, "surface_vertices": len(component),
            "native_offset_match_distance": distance,
        })
    return matches


def _forearm_tips(model, parent, source_target, scale):
    world = np.asarray(parent.world_tm).reshape(4, 4)
    offset = np.asarray(position_to_native(source_target["position"], scale)) @ world[:3, :3]
    axis = _unit(offset)
    if axis is None:
        return []
    reach = float(np.linalg.norm(offset))
    tips = []
    for mesh in _branch_nodes(model, parent):
        points = _rigid_world_vertices(mesh)
        if points is None or not len(points):
            continue
        depth = (points - world[3, :3]) @ axis
        end = float(depth.max())
        span = float(np.ptp(depth))
        if not (0.86 * reach <= end <= 1.16 * reach and 0.18 * reach <= span <= 0.66 * reach):
            continue
        lip = points[depth >= end - 0.07 * span]
        tip = np.unique(lip.round(4), axis=0).mean(axis=0)
        if len(lip) >= 6:
            tips.append((model.nodes[mesh.parent], tip, {"kind": "authored_forearm_barrel_tip", "mesh": mesh.name,
                                                        "source_target": source_target["index"]}))
    return tips


def _barrel_ring_angles(centres, anchor):
    axis = _unit(centres.mean(axis=0) - anchor)
    if axis is None:
        return None
    up = _unit(np.array([0.0, 1.0, 0.0]) - axis[1] * axis)
    if up is None:
        return None
    across = np.cross(up, axis)
    ring = centres - centres.mean(axis=0)
    return np.arctan2(ring @ up, ring @ across)


def _pair_four_barrels(markers, stock_parent, tips, source_parent):
    src_angles = _barrel_ring_angles(np.asarray([tip[1] for tip in tips]), np.asarray(source_parent.world_tm[12:15]))
    ref_angles = _barrel_ring_angles(np.asarray([n.world_tm[12:15] for n in markers]),
                                    np.asarray(stock_parent.world_tm[12:15]))
    if src_angles is None or ref_angles is None:
        return {}
    def cost(perm):
        return float(np.abs(np.angle(np.exp(1j * (src_angles[list(perm)] - ref_angles)))).max())
    best_cost, chosen = min((cost(perm), perm) for perm in permutations(range(4)))
    phase = "nearest stock cross-section orientation"
    if math.radians(37) < best_cost <= math.radians(52):
        # Preserve native cyclic order on a square-to-diamond transition.
        # Its first explicit native barrel corresponds to the upper source barrel.
        native_cycle = np.argsort(ref_angles).tolist()
        source_cycle = np.argsort(src_angles).tolist()
        first = max(range(4), key=lambda index: tips[index][1][1])
        start_native, start_source = native_cycle.index(0), source_cycle.index(first)
        pairs = {native_cycle[(start_native + i) % 4]: source_cycle[(start_source + i) % 4] for i in range(4)}
        chosen = [pairs[i] for i in range(4)]
        if cost(chosen) > math.radians(52):
            return {}
        phase = "native first barrel mapped to source upper barrel, cyclic order retained"
    elif best_cost > math.radians(37):
        return {}
    return {
        marker.name: (tips[index][0], tips[index][1], {**tips[index][2], "barrel_phase": phase})
        for marker, index in zip(markers, chosen, strict=True)
    }


def _paired_forearms(model, stock_model, native, sources, scale):
    native_groups = defaultdict(list)
    for marker in native:
        if marker.parent < 0:
            return {}
        native_groups[marker.parent].append(marker)
    if sorted(map(len, native_groups.values())) != [4, 4]:
        return {}
    by_name = {node.name.casefold(): node for node in model.nodes}
    body = [
        (by_name[name.casefold()], target) for name, target in sources.items()
        if name.casefold() in by_name and _FOREARM.fullmatch(name)
    ]
    if len(body) != 2:
        return {}
    native_ids = sorted(native_groups, key=lambda index: stock_model.nodes[index].world_tm[12])
    body.sort(key=lambda row: row[0].world_tm[12])
    matches = {}
    for index, (parent, target) in zip(native_ids, body, strict=True):
        tips = _forearm_tips(model, parent, target, scale)
        stock_parent = stock_model.nodes[index]
        if len(tips) != 4 or stock_parent.world_tm[12] * parent.world_tm[12] <= 0:
            return {}
        result = _pair_four_barrels(native_groups[index], stock_parent, tips, parent)
        if len(result) != 4:
            return {}
        matches.update(result)
    return matches


def _record_geometry_markers(model, matches):
    names = {}
    evidence = {}
    for native_name, (parent, point, row) in matches.items():
        world = np.asarray(parent.world_tm).reshape(4, 4).copy()
        world[3, :3] = point
        local = world @ np.linalg.inv(np.asarray(parent.world_tm).reshape(4, 4))
        name = f"{native_name}_physical"
        existing = next((node for node in model.nodes if node.name.casefold() == name.casefold()), None)
        if existing is None:
            model.nodes.append(mod_format.Node(
                name=name, index=len(model.nodes), parent=parent.index,
                position=tuple(local[3, :3]), local_tm=tuple(local.ravel()), world_tm=tuple(world.ravel()),
                offset_tm=tuple(np.linalg.inv(world).ravel()),
            ))
        elif existing.parent != parent.index or not np.allclose(existing.world_tm[12:15], point, atol=1e-5):
            continue
        names[native_name] = name
        evidence[native_name] = {**row, "bone": parent.name, "bind_world_position": point.tolist()}
    return names, evidence


def _authored_physical_locators(model, source_bones, *, head=None):
    search = _branch_nodes(model, head) if head is not None else model.nodes
    results = []
    for tip in search:
        if tip.name.casefold() not in source_bones or not _AUTHORED_TIP.fullmatch(tip.name) or tip.parent < 0:
            continue
        parent = model.nodes[tip.parent]
        point = np.asarray(tip.world_tm[12:15])
        axis = _unit(point - np.asarray(parent.world_tm[12:15]))
        length = float(np.linalg.norm(tip.position))
        if axis is None or length <= 0.2 or (head is None and axis[2] > -0.75):
            continue
        for mesh in _branch_nodes(model, parent):
            if mesh.parent != parent.index:
                continue
            vertices = _rigid_world_vertices(mesh)
            if vertices is None or not len(vertices):
                continue
            relative = vertices - point
            nearest = float(np.linalg.norm(relative, axis=1).min())
            maximum = float((relative @ axis).max())
            tolerance = max(0.41 if head is not None else 0.32, min(0.58, 0.087 * length))
            if nearest <= tolerance and abs(maximum) <= tolerance:
                results.append((tip, mesh, nearest))
                break
    return results


def _detached_head_locator(model, stock_model, native, source_bones):
    if len(native) != 1 or not _NATIVE_HEAD.fullmatch(stock_model.nodes[native[0].parent].name):
        return {}
    heads = [node for node in model.nodes if node.name.casefold() in source_bones and _HEAD.fullmatch(node.name)]
    if len(heads) != 1:
        return {}
    head = heads[0]
    source = _authored_physical_locators(model, source_bones, head=head)
    if len(source) != 1:
        return {}
    tip, mesh, distance = source[0]
    stock_parent = stock_model.nodes[native[0].parent]
    stock_side = native[0].world_tm[12] - stock_parent.world_tm[12]
    source_side = tip.world_tm[12] - head.world_tm[12]
    if stock_side * source_side <= 0 or min(abs(stock_side), abs(source_side)) < 0.4:
        return {}
    return {
        "attachments": {native[0].name: tip.name},
        "kind": "authored_side_head_locator_on_physical_port",
        "mesh": mesh.name,
        "nearest_vertex_distance": distance,
    }


def _paired_fixed_cannon_locators(model, stock_parents, source_bones, targets):
    locators = _authored_physical_locators(model, source_bones)
    if len(stock_parents) != 2:
        return []
    common_carrier = stock_parents[0].name == stock_parents[1].name
    world_targets = [t for t in targets if t["bone_index"] == -1]
    corroborated_pair = (
        len(world_targets) == 2 and world_targets[0]["position"][0] * world_targets[1]["position"][0] < 0
        and bool({r["clip"] for r in world_targets[0]["used_by"]} & {r["clip"] for r in world_targets[1]["used_by"]})
    )
    pairs = []
    for (left, left_mesh, left_dist), (right, right_mesh, right_dist) in permutations(locators, 2):
        lp, rp = np.asarray(left.world_tm[12:15]), np.asarray(right.world_tm[12:15])
        if lp[0] >= -0.45 or rp[0] <= 0.45 or np.linalg.norm(lp[1:] - rp[1:]) > 0.5:
            continue
        same_mesh = left_mesh.index == right_mesh.index
        if (common_carrier and same_mesh) or (corroborated_pair and not same_mesh):
            pairs.append([(left, left_mesh, left_dist), (right, right_mesh, right_dist)])
    return pairs[0] if len(pairs) == 1 else []


def infer_builtin_muzzles(model, stock_model, stock_slots, attack_slots, configured_slots, *,
                          source_bone_names, effect_data, scale):
    """Resolve slots whose native and source rigs independently identify body-mounted hardware."""
    slots, evidence, unresolved = {}, {}, {}
    names = native_ranged_muzzles(stock_model, stock_slots, attack_slots)
    native_by = {node.name.casefold(): node for node in stock_model.nodes}
    source_bones = {name.casefold() for name in source_bone_names}
    for slot, candidates in names.items():
        if slot in configured_slots or not candidates:
            continue
        native = [native_by[name.casefold()] for name in candidates if name.casefold() in native_by]
        if len(native) != len(candidates) or any(node.parent < 0 for node in native):
            unresolved[slot] = "Native launcher nodes are missing or lack a physical mount"
            continue
        if all(_HEAD_GUN.search(node.name) for node in native):
            measured = _shared_head_ports(model, stock_model, native, source_bones)
            if measured:
                slots[slot], evidence[slot] = _record_geometry_markers(model, measured)
            else:
                locator = _detached_head_locator(model, stock_model, native, source_bones)
                if locator:
                    slots[slot], evidence[slot] = locator["attachments"], locator
                else:
                    unresolved[slot] = "No unambiguous physical source head ports matching the native outlets"
            continue
        stock_parents = [stock_model.nodes[node.parent] for node in native]
        is_four_barrel = len(native) == 8 and all(_FOREARM.fullmatch(node.name) for node in stock_parents)
        is_fixed_cannon = (
            1 <= len(native) <= 2 and all(_HEAVY_MUZZLE.search(n.name) for n in native)
            and all(_HEAVY_MUZZLE.search(n.name) for n in stock_parents)
        )
        if not ((effect_data and is_four_barrel) or is_fixed_cannon):
            unresolved[slot] = "No matching authored built-in launcher for this slot"
            continue
        markers = ("armroketfire", "armrocketfire", "gatlingfire", "gatlingflash") if is_four_barrel else ("cannonfire",)
        try:
            targets = _authored_launch_targets(effect_data, markers) if effect_data else []
        except (ValueError, struct.error) as exc:
            unresolved[slot] = f"Could not read the body weapon effect table: {exc}"
            continue
        source = {}
        for target in targets:
            if 0 <= target["bone_index"] < len(source_bone_names):
                source.setdefault(source_bone_names[target["bone_index"]], target)
        if is_four_barrel:
            measured = _paired_forearms(model, stock_model, native, source, scale)
            if measured:
                slots[slot], evidence[slot] = _record_geometry_markers(model, measured)
            else:
                unresolved[slot] = "The source forearm emitters and physical barrel count could not both be verified"
            continue
        present = {node.name.casefold() for node in model.nodes}
        source = {name: target for name, target in source.items() if name.casefold() in present}
        if len(native) != len(source):
            found = _paired_fixed_cannon_locators(model, stock_parents, source_bones, targets)
            if not found:
                unresolved[slot] = "The number of authored source cannon outlets differs from the native slot"
                continue
            ordered_native = sorted(native, key=lambda node: node.world_tm[12])
            slots[slot] = {node.name: locator.name for node, (locator, _, _) in zip(ordered_native, found, strict=True)}
            evidence[slot] = {
                "kind": "paired_authored_locators_on_physical_barrels",
                "meshes": {locator.name: {"mesh": mesh.name, "nearest_vertex_distance": distance}
                           for locator, mesh, distance in found},
                "source_effects": targets,
            }
            continue
        locators = body_muzzle_nodes(model, source, scale)
        by_name = {node.name: node for node in model.nodes}
        if len(set(locators)) != len(native):
            unresolved[slot] = "The authored cannon outlets do not resolve to distinct body mounts"
            continue
        ordered_native = sorted(native, key=lambda node: node.world_tm[12])
        ordered_source = sorted(locators, key=lambda name: by_name[name].world_tm[12])
        slots[slot] = {node.name: name for node, name in zip(ordered_native, ordered_source, strict=True)}
        evidence[slot] = {"kind": "authored_cannon_outlets", "mounts": source}
    return BuiltinMuzzles(slots, evidence, unresolved)


def bind_ranged_launch_sockets(model, stock_model, stock_slots, attack_slots, mounted_slots, body_slots):
    """Keep projectile and flash sockets on each slot's own mounted or built-in weapon."""
    existing = {node.name.casefold(): node for node in model.nodes}
    stock_nodes = {node.name.casefold(): node for node in stock_model.nodes}
    aliases = {}
    attachments = {}
    unresolved = {}
    names = native_ranged_muzzles(stock_model, stock_slots, attack_slots)
    owners = defaultdict(set)
    for slot, candidates in names.items():
        for name in candidates:
            owners[name.casefold()].add(slot)

    for slot, candidates in names.items():
        mounted = mounted_slots.get(slot)
        body_binding = body_slots.get(slot, ())
        body = [existing[name.casefold()] for name in body_binding if name.casefold() in existing]
        visible = []
        if isinstance(body_binding, dict) and body_binding:
            visible = [
                (name, existing[source.casefold()]) for name, source in body_binding.items()
                if len(owners[name.casefold()]) == 1 and source.casefold() in existing
            ]
            if len(visible) != len(body_binding):
                unresolved[slot] = "A verified body muzzle alias collides with a different slot or is missing"
        elif body:
            # The native name ordering varies. Position along the lateral axis identifies the two sides.
            source = sorted(body, key=lambda node: node.world_tm[12])
            ordered = sorted(
                (name for name in candidates if name.casefold() in stock_nodes and len(owners[name.casefold()]) == 1),
                key=lambda name: stock_nodes[name.casefold()].world_tm[12],
            )
            if len(ordered) == len(source):
                visible = list(zip(ordered, source, strict=True))
            else:
                unresolved[slot] = f"Native muzzle count {len(ordered)} differs from authored body count {len(source)}"
        elif mounted and mounted.casefold() in existing:
            visible = [
                (name, existing[mounted.casefold()]) for name in candidates
                if len(owners[name.casefold()]) == 1 or
                all(mounted_slots.get(other) == mounted for other in owners[name.casefold()])
            ]
        else:
            present = [existing[name.casefold()].name for name in candidates if name.casefold() in existing]
            attachments[slot] = present
            if not present:
                unresolved[slot] = "No verified mounted or built-in muzzle for this ranged slot"
            continue

        for name, source_node in visible:
            key = name.casefold()
            target = existing.get(key)
            if target is None:
                bind_native_muzzle(model, name, source_node.name)
                target = model.nodes[-1]
                existing[key] = target
            if target is source_node or target.parent == source_node.index:
                aliases[target.name] = source_node.name
            else:
                unresolved[slot] = f"Existing muzzle {target.name!r} has a different verified mount"
        requested = [
            existing[name.casefold()].name for name in stock_slots.get(slot, ())
            if name.casefold() in existing and existing[name.casefold()].name in aliases
        ]
        if body_binding and visible:
            requested = requested or [existing[name.casefold()].name for name, _ in visible
                                      if existing[name.casefold()].name in aliases]
        if mounted and not requested and not body_binding and mounted.casefold() in existing:
            requested = [existing[mounted.casefold()].name]
        attachments[slot] = _names(requested)
    return RangedSockets(attachments, aliases, unresolved)


def _pose(model, frame, node_index, bone_map, cache):
    if node_index not in cache:
        node = model.nodes[node_index]
        bone = bone_map.get(node.name)
        local = np.asarray(ani_format.evaluate_local(bone, frame) if bone else node.local_tm).reshape(4, 4)
        if node.parent >= 0:
            local = local @ _pose(model, frame, node.parent, bone_map, cache)
        cache[node_index] = local
    return cache[node_index]


def _unit(vector):
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else None


def align_mounted_launch(model, action_ani, mount_name, stock_model, stock_ani, native_name, launches):
    """Ease the mounted gun around its grip to the stock muzzle direction at launch.

    A launch pair records the corresponding (ported frame, stock frame).
    Input action body bones, duration and gameplay events are preserved.
    """
    by_name = {node.name.casefold(): node for node in model.nodes}
    native_by_name = {node.name.casefold(): node for node in stock_model.nodes}
    marker = by_name.get(mount_name.casefold())
    native = native_by_name.get(native_name.casefold())
    if marker is None or native is None or marker.parent < 0 or native.parent < 0:
        return action_ani, {}
    grip = model.nodes[marker.parent]
    if grip.parent < 0:
        return action_ani, {}
    action_bones = {bone.name: bone for bone in action_ani.bones}
    native_bones = {bone.name: bone for bone in stock_ani.bones}
    if grip.name in action_bones:
        return action_ani, {}
    launch_angles = {}
    quats = {}
    for frame, native_frame in launches:
        if not (0 <= frame < action_ani.num_frames and 0 <= native_frame < stock_ani.num_frames):
            continue
        pose = {}
        ref_pose = {}
        grip_world = _pose(model, frame, grip.index, action_bones, pose)
        marker_world = _pose(model, frame, marker.index, action_bones, pose)
        native_grip = _pose(stock_model, native_frame, native.parent, native_bones, ref_pose)
        native_marker = _pose(stock_model, native_frame, native.index, native_bones, ref_pose)
        hand = _pose(model, frame, grip.parent, action_bones, pose)
        # Compare the muzzle-to-grip directions in the ported hand coordinate frame.
        inv_hand = np.linalg.inv(hand[:3, :3])
        actual = _unit((marker_world[3, :3] - grip_world[3, :3]) @ inv_hand)
        target = _unit((native_marker[3, :3] - native_grip[3, :3]) @ inv_hand)
        if actual is None or target is None:
            continue
        dot = float(np.clip(actual @ target, -1.0, 1.0))
        launch_angles[frame] = round(math.degrees(math.acos(dot)), 3)
        if launch_angles[frame] <= 2:
            quats[frame] = grip.rotation
            continue
        axis = np.cross(actual, target)
        if dot < -0.999999:
            axis = np.cross(actual, np.eye(3)[int(np.argmin(abs(actual)))])
        axis = _unit(axis)
        if axis is None:
            continue
        angle = math.acos(dot)
        relative = (*tuple(axis * math.sin(angle / 2)), math.cos(angle / 2))
        correction = np.asarray(ani_format.compose((1, 1, 1), relative, (0, 0, 0))).reshape(4, 4)[:3, :3]
        local = np.asarray(grip.local_tm).reshape(4, 4)[:3, :3] @ correction
        scale = np.linalg.norm(local, axis=1)
        quats[frame] = _quat_from_row_matrix(local / scale[:, None])
    if not quats or max(launch_angles.values()) <= 2:
        return action_ani, launch_angles

    keys = {frame: quat for frame, quat in quats.items()}
    keys.setdefault(0, grip.rotation)
    keys.setdefault(action_ani.num_frames - 1, grip.rotation)
    for frame in quats:
        for edge in (max(0, frame - 4), min(action_ani.num_frames - 1, frame + 4)):
            if min(abs(edge - firing_frame) for firing_frame in quats) >= 4:
                keys.setdefault(edge, grip.rotation)
    scale = tuple(np.linalg.norm(np.asarray(grip.local_tm).reshape(4, 4)[:3, :3], axis=1))
    skeleton = [ani_format.SkeletonBone(grip.name, -1, scale, grip.rotation, grip.position,
                                        local_tm=grip.local_tm, world_tm=grip.world_tm)]
    track = ani_format.BoneTrack(rotation=[(frame / ani_format.FPS, quat) for frame, quat in sorted(keys.items())])
    correction_bone, = ani_format.build_ani(skeleton, {grip.name: track}, num_frames=action_ani.num_frames).bones
    return ani_format.AniFile(action_ani.num_frames, [*action_ani.bones, correction_bone], action_ani.version), launch_angles

def _append_marker(model, parent, name, local_pos):
    if any(n.name.casefold() == name.casefold() for n in model.nodes):
        raise ValueError(f"Duplicate mount marker {name}")
    position = tuple(map(float, local_pos))
    local = ani_format.compose((1, 1, 1), (0, 0, 0, 1), position)
    world = ani_format.mat_mul(local, parent.world_tm)
    model.nodes.append(mod_format.Node(
        name=name, index=len(model.nodes), parent=parent.index, kind=mod_format.NODE_DUMMY,
        position=position, local_tm=local, world_tm=world,
        offset_tm=tuple(np.linalg.inv(np.asarray(world).reshape(4, 4)).ravel()),
    ))
    return name


def mounted_mesh_tip(model, start, socket, weapon, axis, name):
    """A rigid barrel without an authored marker can use the center of its end cap."""
    points = [_rigid_world_vertices(node) for node in weapon.nodes if node.mesh is not None]
    points = [p for p in points if p is not None and len(p)]
    if not points:
        return None
    xyz = np.concatenate(points)
    proj = xyz @ axis
    span = float(np.ptp(proj))
    if not np.isfinite(span) or span < .5:
        return None
    tip = xyz[proj >= proj.max() - .025 * span].mean(axis=0)
    roots = [n for n in model.nodes[start:] if n.parent == socket]
    if len(roots) != 1 or not weapon.nodes:
        return None
    root = roots[0]
    rest = np.asarray(weapon.nodes[root.index - start].world_tm).reshape(4, 4)
    local = (np.append(tip, 1.0) @ np.linalg.inv(rest))[:3]
    return _append_marker(model, root, name, local)


def reference_launch_sockets(model, stock, names, stock_slots, resolved, vehicles):
    """Adapt remaining native hardpoints in their own joint frame. Keep provenance distinct."""
    from .retarget_1stgen import SD2_TO_STOCK_BONE

    existing = {n.name.casefold(): n for n in model.nodes}
    reference = {n.name.casefold(): n for n in stock.nodes}
    pivots = {}
    for name, refs in SD2_TO_STOCK_BONE.items():
        if name.casefold() in existing:
            for ref in refs:
                pivots.setdefault(ref.casefold(), existing[name.casefold()])
    # The native split-motion binder renames these two SD2 pivots.
    for key in ("bipcore", "bip03a"):
        if key in existing:
            pivots[key] = existing[key]
    for name, ref in vehicles.items():
        target = existing.get(name.casefold())
        if target is None and name == "Bip001 Pelvis":
            target = existing.get("bipcore")
        if target is not None:
            pivots[ref.casefold()] = target
    adapted = {}
    for slot, markers in names.items():
        required = stock_slots.get(slot, ())
        if resolved.attachments.get(slot) and slot not in resolved.unresolved:
            continue
        sources = {}
        for name in markers:
            key = name.casefold()
            if key in existing:
                continue
            marker = reference.get(key)
            if marker is None and key.startswith("bazooca_"):
                marker = reference.get(key.replace("bazooca_", "bazooka_"))
            if marker is None:
                continue
            parent = marker.parent
            if parent < 0 and key in ("head_01", "head_02") and "bip01 head" in reference:
                parent = reference["bip01 head"].index
            while parent >= 0:
                joint = stock.nodes[parent]
                target = pivots.get(joint.name.casefold())
                if target is not None:
                    origin = np.asarray(joint.world_tm).reshape(4, 4)[3, :3]
                    offset = np.asarray(marker.world_tm).reshape(4, 4)[3, :3] - origin
                    local = offset @ np.linalg.inv(np.asarray(target.world_tm).reshape(4, 4)[:3, :3])
                    if np.isfinite(local).all() and .001 < np.linalg.norm(local) < 100:
                        _append_marker(model, target, name, local)
                        existing[key] = model.nodes[-1]
                        sources[name] = {"marker": marker.name, "native_joint": joint.name, "target_joint": target.name,
                                         "local_offset": list(map(float, local))}
                    break
                parent = joint.parent
        if sources:
            adapted[slot] = sources
        if not required and markers and all(name.casefold() in existing for name in markers):
            required = markers
        if required and all(name.casefold() in existing for name in required):
            resolved.attachments[slot] = [existing[name.casefold()].name for name in required]
            if all(name.casefold() in existing for name in markers):
                resolved.unresolved.pop(slot, None)
    return adapted
