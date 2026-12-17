"""Compile all 80 families / 98 forms in full-sd2-unit-catalog.json into 1st-gen SDGO assets."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import time

import numpy as np

from owner.maps import ani_format, mod_format, txr_format
from owner.units import codec, model_audio_events
from owner.units.assets import Baseline
from owner.units.effect_resources import texture_carriers
from owner.units.repository import ITEM_COLUMNS, UNIT_COLUMNS, WEAPON_COLUMNS

from .animation_events import extract_unit_clip_sounds
from .attachments import DUMMY_CUBE_SHA256
from .candidate import AXIS, _collect_tracks, _material_paths, _xml_materials, resolve_missing_materials, rest_to_native
from .decal_materials import DECAL_SLOTS
from .emission import apply_emission, authored_slots
from .model import parse_mesh, triangle_ranges
from .motion import parse_model_skeleton, parse_motion
from .native_blend_roots import LOWER_ROOT, PELVIS, SPINE, THIGHS, bind_ani, bind_roots
from .native_model import _direction_row, _new_mesh, _point_row, emit_rigid_model
from .particle_port import (
    build_particle_and_audio_bank,
    ensure_sd2_sound,
    matches_fire_sound,
    patch_weapon_effects,
    pick_event_sound,
    remap_stock_event_zfx,
    weapon_patch_targets,
)
from .portrait_gen import build_unit_portraits
from .retarget_1stgen import (
    pick_stock_motion_for_action,
    retarget_stock_ani_to_sd2,
    sd2_supports_bipedal_retarget,
    splice_moving_fire_legs,
)
from .roster import AssetIndex
from .source_archive import DEFAULT_PROFILE, DEFAULT_ROSTER, VerifiedAssetIndex
from .weapons import attach_authored_weapon, bind_native_muzzle, compile_weapon_model


ARMOR_SPECULAR = (0.16, 0.16, 0.17, 1.0)
ARMOR_SPECULAR_POWER = 20.0

SHARED_COMMON_ANIM = r"models\character\pc\commonani\common_pc_01.anim"
ZFX_TYPE = 0x20003
SOUND_TYPE = 0x30000

RIGHT_HAND_SOCKETS = frozenset({"dummy_weapon_01", "dummy_rifle_01", "bip001 r hand", "bipr03", "bip01 r hand"})
LEFT_HAND_SOCKETS = frozenset({"dummy_weapon_02", "dummy_rifle_02", "bip001 l hand", "bipl03", "bip01 l hand"})
RIGHT_ARM_ANCESTORS = ("r hand", "r forearm", "r upperarm", "r clavicle", "arm_dummy_r", "bipr0")
LEFT_ARM_ANCESTORS = ("l hand", "l forearm", "l upperarm", "l clavicle", "arm_dummy_l", "bipl0")
STOWAGE_ANCESTORS = ("booster", "backpack", "skirt", "thigh", "pelvis", "waist")
STOWAGE_SOCKETS = frozenset({"dummy_saber_01", "dummy_saber_02", "dummy_bazooka", "dummy_rifle_02", "dummy_rifle_03"})
SHIELD_FALLBACK_SOCKETS = (
    "Dummy_Shield_01", "Dummy_Shield_02", "Bone_Shield",
    "Bip001 L Forearm", "Bip01 L Forearm", "BipL02",
    "Bip001 L UpperArm", "BipL01",
)
RIGHT_HAND_FALLBACK_SOCKETS = (
    "Dummy_Weapon_01", "Dummy_Rifle_01", "Bip001 R Hand",
    "Bip01 R Hand", "BipR03", "Bip001 R Forearm", "BipR02",
)
LEFT_HAND_FALLBACK_SOCKETS = (
    "Dummy_Weapon_02", "Dummy_Rifle_02", "Bip001 L Hand",
    "Bip01 L Hand", "BipL03", "Bip001 L Forearm", "BipL02",
)


def _relocate_all_decal_slots(model: mod_format.ModFile) -> list[dict]:
    """Relocate any mesh faces using 1st-gen decal slots 7/8/9 to >= 10."""
    affected: Counter[int] = Counter()
    for node in model.nodes:
        if node.mesh:
            for group in node.mesh.groups:
                if group.material in DECAL_SLOTS and group.face_count:
                    affected[group.material] += group.face_count
    if not affected:
        return []
    moved = {slot: len(model.materials) + i for i, slot in enumerate(sorted(affected))}
    for slot in moved:
        model.materials.append(replace(model.materials[slot]))
        model.kudiz_materials.append(replace(model.kudiz_materials[slot]))
    for node in model.nodes:
        if node.mesh:
            node.mesh.groups = [
                replace(group, material=moved[group.material]) if group.material in moved else group
                for group in node.mesh.groups
            ]
    return [{"original": s, "native": n, "faces": affected[s]} for s, n in moved.items()]


def _apply_uniform_armor_specular(model: mod_format.ModFile, start: int = 0) -> None:
    """Apply 1st-gen specular response to all non-emissive SD2 materials."""
    for mat, kmat in zip(model.materials[start:], model.kudiz_materials[start:], strict=True):
        if any(mat.emissive[:3]) or any(kmat.emissive[:3]):
            continue
        mat.specular = kmat.specular = ARMOR_SPECULAR
        mat.power = kmat.power = ARMOR_SPECULAR_POWER


def _apply_cel_armor_lighting(model: mod_format.ModFile, start: int = 0) -> None:
    """Preserve author colours and use the stock specular path without a second uniform reflection."""
    for mat, kmat in zip(model.materials[start:], model.kudiz_materials[start:], strict=True):
        if any(mat.emissive[:3]) or any(kmat.emissive[:3]):
            continue
        # In the source lighting pass ambient illuminates the coloured surface.
        # The legacy fixed-function pass instead adds the ambient material
        # directly. A neutral value on every part would turn the armour grey.
        tint = tuple(min(1.0, (0.37 + a * 0.55) * d)
                     for a, d in zip(mat.ambient[:3], mat.diffuse[:3], strict=True))
        mat.ambient = kmat.ambient = (*tint, mat.ambient[3])
        mat.specular = kmat.specular = ARMOR_SPECULAR
        mat.power = kmat.power = ARMOR_SPECULAR_POWER


def _add_cartoon_outline_hull(model: mod_format.ModFile, prefix: str, resources: dict[str, bytes]) -> None:
    """Approximate the screen-space edge pass with a bone-parented inverted hull."""
    if len(model.materials) != len(model.kudiz_materials):
        raise ValueError("Outline hull requires aligned material tables")
    while len(model.materials) < 10:
        if model.materials:
            model.materials.append(replace(model.materials[0]))
            model.kudiz_materials.append(replace(model.kudiz_materials[0]))
        else:
            model.materials.append(mod_format.Material())
            model.kudiz_materials.append(mod_format.KudizMaterial())

    ol_vpath = f"txrs/{prefix}ol.txr"
    if ol_vpath not in resources:
        resources[ol_vpath] = txr_format.build_png_txr(8, 8, bytes([18, 20, 26, 255]) * 64)
    ol_wtex = ol_vpath.replace("/", "\\")
    ol_slot = len(model.materials)
    model.materials.append(mod_format.Material(
        diffuse=(0.0, 0.0, 0.0, 1.0),
        ambient=(0.0, 0.0, 0.0, 1.0),
        specular=(0.0, 0.0, 0.0, 1.0),
        emissive=(0.07, 0.075, 0.095, 1.0),
        power=0.0,
        texture=ol_wtex,
    ))
    model.kudiz_materials.append(mod_format.KudizMaterial(
        textures=[ol_wtex, "", "", ""],
        diffuse=(0.0, 0.0, 0.0, 1.0),
        ambient=(0.0, 0.0, 0.0, 1.0),
        specular=(0.0, 0.0, 0.0, 1.0),
        emissive=(0.07, 0.075, 0.095, 1.0),
        power=0.0,
    ))

    bb = mod_format.model_bounds(model)
    height = max(8.0, float(bb[1][1] - bb[0][1]))
    world_thickness = float(np.clip(height * 0.0024, 0.025, 0.065))
    orig_nodes = list(model.nodes)
    existing_names = {n.name for n in model.nodes}
    for node in orig_nodes:
        if node.mesh is None or node.vertex_format != mod_format.VF_POS_NORMAL_UV or node.mesh.bones:
            continue
        if node.flags & (mod_format.FLAG_SCREEN_ALPHA | mod_format.FLAG_ADDITIVE | mod_format.FLAG_TWO_SIDED):
            continue
        mesh = node.mesh
        raw_verts = mesh.vertices(node.vertex_format)
        if not raw_verts:
            continue
        faces = np.frombuffer(mesh.index_data, dtype=np.uint16).reshape((-1, 3))
        tris: list[tuple[int, int, int]] = []
        for grp in mesh.groups:
            if grp.face_count <= 0:
                continue
            mat = model.materials[grp.material] if grp.material < len(model.materials) else None
            if mat is not None and any(mat.emissive[:3]):
                continue
            s = grp.start_index // 3
            for a, b, c in faces[s:s + grp.face_count]:
                tris.append((int(a), int(b), int(c)))
        if not tris:
            continue

        arr = np.asarray(raw_verts, dtype=np.float32)
        pos = arr[:, :3]
        nrm = arr[:, 3:6]
        uv = arr[:, -2:]

        wtm = np.asarray(node.world_tm, dtype=np.float32).reshape((4, 4))
        col_scale = max(float(np.linalg.norm(wtm[0, :3])), 1e-4)
        local_thickness = world_thickness / col_scale

        # Weld normals across coincident seam vertices so outlines stay watertight at sharp edges
        qpos = np.round(pos * 1000.0).astype(np.int64)
        uniq, inv = np.unique(qpos, axis=0, return_inverse=True)
        nrm_sum = np.zeros((len(uniq), 3), dtype=np.float32)
        np.add.at(nrm_sum, inv, nrm)
        sum_len = np.linalg.norm(nrm_sum, axis=1, keepdims=True)
        smooth_uniq = np.where(sum_len > 1e-6, nrm_sum / np.maximum(sum_len, 1e-6), 0.0)
        smooth_nrm = smooth_uniq[inv]
        sn_len = np.linalg.norm(smooth_nrm, axis=1, keepdims=True)
        n_len = np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        smooth_nrm = np.where(sn_len > 1e-6, smooth_nrm / np.maximum(sn_len, 1e-6), nrm / n_len)

        out_pos = pos + smooth_nrm * local_thickness
        out_nrm = -(nrm / n_len)

        rev_tris = [(a, c, b) for a, b, c in tris]
        for ci, start in enumerate(range(0, len(rev_tris), 20000)):
            chunk = rev_tris[start:start + 20000]
            used_v, local_idx = np.unique(np.asarray(chunk, dtype=np.int32).ravel(), return_inverse=True)
            remapped = local_idx.reshape((-1, 3)).astype(np.uint16)
            sub_verts = np.column_stack([out_pos[used_v], out_nrm[used_v], uv[used_v]]).astype(np.float32)
            p_sub = out_pos[used_v]
            ol_name = f"{node.name}_ol" if ci == 0 else f"{node.name}_ol{ci}"
            while ol_name in existing_names:
                ol_name = f"{ol_name}_x"
            existing_names.add(ol_name)
            idx_new = len(model.nodes)
            model.nodes.append(mod_format.Node(
                name=ol_name,
                kind=mod_format.NODE_MESH,
                vertex_format=mod_format.VF_POS_NORMAL_UV,
                flags=0,
                cubemap_color=mod_format.DEFAULT_CUBEMAP_COLOR,
                local_tm=node.local_tm,
                scale=node.scale,
                rotation=node.rotation,
                position=node.position,
                world_tm=node.world_tm,
                offset_tm=node.offset_tm,
                index=idx_new,
                parent=node.parent,
                bbox_min=tuple(float(x) for x in p_sub.min(axis=0)),
                bbox_max=tuple(float(x) for x in p_sub.max(axis=0)),
                mesh=mod_format.Mesh(
                    vertex_count=len(used_v),
                    vertex_data=sub_verts.tobytes(),
                    index_data=remapped.tobytes(),
                    groups=[mod_format.MaterialGroup(0, len(chunk), ol_slot)],
                ),
            ))
    model.mesh_count = None


def _finalize_mod_bytes(model: mod_format.ModFile) -> bytes:
    """Clear stale offsets, relocate decals, validate, and verify round-trip serialization."""
    for action in model.animations:
        action.end_offset = None
    _relocate_all_decal_slots(model)
    encoded = mod_format.serialize(model)
    parsed = mod_format.parse(encoded)
    if problems := mod_format.validate(parsed):
        raise ValueError("Invalid native model: " + "; ".join(problems))
    for node in parsed.nodes:
        if node.mesh:
            for g in node.mesh.groups:
                if g.material in DECAL_SLOTS and g.face_count > 0:
                    raise ValueError(f"Decal slot {g.material} still has {g.face_count} faces on {node.name}")
    if mod_format.serialize(parsed) != encoded:
        raise ValueError("Model serialization failed exact round-trip")
    return encoded


_LARGE_MA_TOKENS = ("apsaras", "psycho", "destroy", "shamblo", "big_zam", "neue_ziel")
_TALL_MS_TOKENS = (
    "sinanju", "sazabi", "virtue", "geara_doga", "jagd_doga",
    "kshatriya", "nu_gundam", "tieren", "unicorn", "providence",
)
_COMPACT_UNIT_TARGETS = {"sd2_ball_k": 11.5, "sd2_guntank": 14.8, "sd2_guntank_mp": 14.8}
_NON_PARTICLE_ACTION_PREFIXES = (
    "wait", "choice", "ready", "appear", "win", "victory", "lose",
    "guard", "swap", "run_", "damage", "hit", "hurt", "down",
    "groggy", "knockdown", "getup", "standup",
)


def _desired_wait0_height_band(family_key: str, form: dict) -> tuple[float, float, float] | None:
    """Return `(min_h, max_h, aim_h)` for `wait_01` body height parity on root forms."""
    if not form.get("is_root", True):
        return None
    fk = family_key.lower()
    if any(tok in fk for tok in _LARGE_MA_TOKENS):
        return (20.5, 25.5, 22.5)
    if fk == "sd2_ball_k":
        return (11.5, 13.0, 12.2)
    if fk in ("sd2_guntank", "sd2_guntank_mp"):
        return (16.0, 16.8, 16.4)
    if any(tok in fk for tok in _TALL_MS_TOKENS):
        return (17.2, 18.7, 18.0)
    return (16.2, 17.7, 16.8)


def _compute_canonical_unit_scale(
    form: dict,
    family_key: str,
    raw_model: bytes,
    root_scale_by_family: dict[str, float] | None = None,
) -> tuple[float, float]:
    """Return `(scale, target_height)` normalizing MS peers to consistent lore heights without weapon distortion."""
    fk = family_key.lower()
    # Transformed flight/MA forms inherit their robot form's exact physical scale when compiled in sequence.
    if not form.get("is_root", True) and root_scale_by_family and fk in root_scale_by_family:
        inherit_s = root_scale_by_family[fk]
        pts = np.asarray(parse_mesh(raw_model).positions, dtype=np.float64) @ AXIS
        h_est = max(4.0, float(pts[:, 1].max() - pts[:, 1].min()) * inherit_s)
        return inherit_s, min(22.0, max(12.0, h_est))

    mesh = parse_mesh(raw_model)
    skel = parse_model_skeleton(raw_model)
    pts = np.asarray(mesh.positions, dtype=np.float64) @ AXIS

    # Exclude tall/wide weapon, shield, wing, and container submeshes by leaf material token (never unit prefix).
    body_verts: list[int] = []
    if mesh.material_names:
        skip_tokens = (
            "weapon", "rifle", "machinegun", "beamgun", "handgun", "shotgun", "gatling",
            "saber", "sabre", "sword", "scythe", "launcher", "bazooka",
            "shield", "wing", "funnel", "container", "backpack",
        )
        for part in triangle_ranges(mesh):
            mn = mesh.material_names[part.material] if part.material < len(mesh.material_names) else ""
            leaf = mn.rsplit("/", 1)[-1].rsplit("\\", 1)[-1].lower()
            if any(tok in leaf for tok in skip_tokens):
                continue
            body_verts.extend(mesh.indices[part.first_index : part.first_index + part.index_count])
    body_pts = pts[np.fromiter(set(body_verts), dtype=np.int32)] if body_verts else pts
    if len(body_pts) < 40:
        body_pts = pts

    min_y = float(np.percentile(body_pts[:, 1], 0.5))
    max_y = float(np.percentile(body_pts[:, 1], 98.5))
    is_large_ma = any(tok in fk for tok in _LARGE_MA_TOKENS)
    # Cap top height via head bone on non-boss MS so tall dorsal pods/horns cannot shrink the chassis,
    # and enforce balanced head-height parity across Zaku/GM/Gundam peers.
    head_y = None
    if skel is not None:
        binds_unit = rest_to_native(skel, 1.0)
        ws: list[np.ndarray] = []
        foot_ys: list[float] = []
        for b in binds_unit:
            loc = np.asarray(ani_format.compose(b.scale, b.rotation, b.translation), dtype=np.float64).reshape(4, 4)
            w_m = loc if b.parent < 0 else loc @ ws[b.parent]
            ws.append(w_m)
            bnl = b.name.lower()
            if bnl in ("bip001 head", "bip01 head"):
                head_y = float(w_m[3, 1])
            elif "foot" in bnl or "toe" in bnl:
                foot_ys.append(float(w_m[3, 1]))
        if foot_ys:
            min_y = max(min_y, min(foot_ys) - 22.0)
        if not is_large_ma and head_y is not None and head_y > min_y + 10.0:
            crown_cap = head_y + 0.30 * (head_y - min_y)
            max_y = min(max_y, crown_cap)
    sd2_body_h = max(10.0, max_y - min_y)
    if not is_large_ma and head_y is not None and head_y > min_y + 10.0:
        head_span = head_y - min_y
        sd2_body_h = float(np.clip(sd2_body_h, 1.22 * head_span, 1.32 * head_span))

    if is_large_ma:
        target_h = 22.0
    elif fk in _COMPACT_UNIT_TARGETS:
        target_h = _COMPACT_UNIT_TARGETS[fk]
    elif any(tok in fk for tok in _TALL_MS_TOKENS):
        target_h = 17.0
    else:
        target_h = 16.0

    scale = float(np.clip(target_h / sd2_body_h, 0.005, 0.25))
    if not is_large_ma:
        upright_pts = pts[pts[:, 1] >= min_y]
        if len(upright_pts):
            upper_span = float(np.percentile(upright_pts[:, 1], 99.5)) - min_y
            max_cap = 17.2 if fk in _COMPACT_UNIT_TARGETS else (19.3 if any(tok in fk for tok in _TALL_MS_TOKENS) else 18.8)
            scale = min(scale, max_cap / max(upper_span, 10.0))
    return scale, target_h


def _compute_stock_body_bounds(stock_mod: mod_format.ModFile, stock_raw: bytes, family_key: str) -> tuple[float, float]:
    """Return (min_y, body_height) using body-only stock vertices so upright backpack cannons don't inflate scale."""
    equip_names: set[str] = set()
    for off, size in ((339, 40), (0x326, 300), (0x452, 300), (0x57E, 300), (0x6AA, 300), (0x7D6, 300)):
        txt = stock_raw[off : off + size].decode("utf-16-le", "ignore").split("\0", 1)[0]
        for tok in txt.split(";"):
            tok = tok.strip()
            if tok:
                equip_names.add(tok.casefold())

    ys: list[float] = []
    for node in stock_mod.nodes:
        mesh = node.mesh
        if mesh is None:
            continue
        nl = node.name.casefold()
        if nl in equip_names or any(k in nl for k in ("weapon", "rifle", "gun", "cannon", "bazooka", "launcher", "sword", "saber", "shield", "funnel")):
            continue
        verts = mesh.vertices(node.vertex_format)
        if not verts:
            continue
        if mesh.bones:
            for v in verts:
                ys.append(float(v[1]))
        else:
            wtm = np.asarray(node.world_tm, dtype=np.float64).reshape(4, 4)
            for v in verts:
                pt = _point_row(v[:3], wtm)
                ys.append(float(pt[1]))

    if ys:
        min_y, max_y = min(ys), max(ys)
    else:
        bb = mod_format.model_bounds(stock_mod)
        min_y, max_y = float(bb[0][1]), float(bb[1][1])
    height = max(1.0, max_y - min_y)
    if not any(tok in family_key.lower() for tok in _LARGE_MA_TOKENS):
        height = min(height, 20.5)
    return float(min_y), float(height)


def _pick_state_clips_for_unit(clips: dict) -> dict[str, str]:
    """Only use clips belonging to the requested state, never a high-motion outlier."""
    names = {key.lower(): key for key in clips}

    def first(*options: str) -> str | None:
        return next((names[n] for n in options if n in names), None)

    idle = first("idle_01", "idle", "wait_01", "wait", "stand_01", "stand", "idle_02")
    if idle is None:
        raise ValueError("No compatible idle clip for non-combat states")
    return {
        "wait": idle,
        "choice": first("choice_01", "ready_01", "ready", "pose_01", "idle_02") or idle,
        "win": first("victory_01", "victory", "win_01", "win", "pose_02", "idle_02") or idle,
        "lose": first("defeat_01", "lose_01", "lose", "groggy_01", "groggy_02", "groggy", "shock_01") or idle,
    }


def _can_retarget(binds, family_key: str, is_tread: bool) -> bool:
    return (
        sd2_supports_bipedal_retarget(binds)
        and not is_tread
        and not any(tok in family_key.lower() for tok in ("ball_k", "guntank", "apsaras", "destroy"))
    )


def _heat_axe(form):
    return next((w for w in form.get("held_weapons", ()) if w["role"] == "melee"
                 and w["model_path"].replace("\\", "/").lower().endswith("/heathawk.model")), None)


def _fit_ready_grip(form, stock_mod, stock_ani, stock_raw, model, binds, tracks):
    """Transfer the animated axe's shaft and cutting plane, keeping the new grip at the hand."""
    if not stock_raw or stock_raw[0x248] != 1:
        return tracks
    axe = _heat_axe(form)
    if not axe:
        return tracks
    displayed = mod_format.decode_wstr(stock_raw[0x326:0x326 + 300])[0].lower().split(";")
    ref = next((n for n in stock_mod.nodes if n.mesh and n.name.lower() in displayed), None)
    parent = next((n for n in model.nodes if n.name.casefold() == axe["socket"].casefold()), None)
    if ref is None or parent is None or parent.parent < 0 or ref.vertex_format != mod_format.VF_POS_NORMAL_UV:
        return tracks
    # Infer the two signed principal axes of the reference mesh in its own
    # bind frame. The source grip extends along +X and its edge faces -Z.
    xyz = np.frombuffer(ref.mesh.vertex_data, dtype=np.float32).reshape(-1, 8)[:, :3]
    axes = np.argsort(np.ptp(xyz, axis=0))[::-1]
    shaft, edge = (np.eye(3)[k] * (1 if xyz[:, k].max() > -xyz[:, k].min() else -1)
                   for k in axes[:2])
    basis = np.stack((shaft, np.cross(shaft, edge), -edge))
    baked = ani_format.build_ani(binds, tracks, num_frames=stock_ani.num_frames)
    keys = []
    for frame in range(stock_ani.num_frames + 1):
        stock_pose = _evaluate_pose_worlds(stock_mod, stock_ani, frame)
        target_pose = _evaluate_pose_worlds(model, baked, frame)
        local = basis @ stock_pose[ref.index][:3, :3] @ np.linalg.inv(target_pose[parent.parent][:3, :3])
        q = _quat_from_row_matrix(local)
        if keys and np.dot(q, keys[-1][1]) < 0:
            q = tuple(-v for v in q)
        keys.append((frame / ani_format.FPS, q))
    return {**tracks, parent.name: replace(tracks[parent.name], rotation=keys)}


def _presentation_motion(
    action_name: str, states: dict[str, str], stock_mod: mod_format.ModFile,
    baseline: Baseline | None, can_retarget: bool,
):
    """A room pose may use this form's own reference motion, never a generic donor."""
    if not can_retarget or baseline is None:
        return None
    role = _state_role_for_action(action_name)
    if role not in ("choice", "win"):
        return None
    if role == "win" and states["win"].lower().startswith(("victory", "win")):
        return None
    return pick_stock_motion_for_action(action_name, stock_mod, baseline, own_only=True)


def _state_role_for_action(action_name: str) -> str:
    low = action_name.lower()
    if low.startswith("wait"):
        return "wait"
    if low.startswith(("choice", "ready", "appear")):
        return "choice"
    if low.startswith(("win", "victory")):
        return "win"
    if low.startswith("lose"):
        return "lose"
    return "combat"


def _clamp_pedestal_tracks(
    tracks: dict[str, ani_format.BoneTrack],
    wait_tracks: dict[str, ani_format.BoneTrack] | None,
) -> dict[str, ani_format.BoneTrack]:
    """Keep non-combat Hangar/Room/Result states centered on the pedestal with bounded XZ/Y root excursion."""
    root_names = ("bip001", "bip001 pelvis", "bip01", "bip01 pelvis", "scene_root", "bipcore")
    clamped: dict[str, ani_format.BoneTrack] = {}
    for bname, tr in tracks.items():
        if bname.lower() not in root_names or not tr.translation:
            clamped[bname] = tr
            continue
        ref_list = (wait_tracks.get(bname).translation if (wait_tracks and wait_tracks.get(bname) and wait_tracks[bname].translation) else None)
        ref_x, ref_y, ref_z = ref_list[0][1] if ref_list else tr.translation[0][1]
        new_trans: list[tuple[float, tuple[float, float, float]]] = []
        for t, (x, y, z) in tr.translation:
            dx = float(x) - float(ref_x)
            dz = float(z) - float(ref_z)
            horiz = math.hypot(dx, dz)
            if horiz > 1.2:
                s = 1.2 / horiz
                nx = float(ref_x) + dx * s
                nz = float(ref_z) + dz * s
            else:
                nx, nz = float(x), float(z)
            ny = max(float(ref_y) - 1.5, min(float(ref_y) + 2.2, float(y)))
            new_trans.append((t, (nx, ny, nz)))
        clamped[bname] = ani_format.BoneTrack(
            translation=new_trans,
            rotation=tr.rotation,
            scale=tr.scale,
            interpolation=tr.interpolation,
        )
    return clamped


def _pick_clip_for_action(
    action_name: str,
    clips: dict,
    weapon_bindings: dict[int, dict] | None = None,
    forward_ranged_clip: str | None = None,
    state_clips: dict[str, str] | None = None,
) -> str:
    """Map a 1st-gen stock animation slot onto the best direction- & weapon-aware SD2 clip."""
    by_low = {k.lower(): k for k in clips}
    low = action_name.lower()
    role = _state_role_for_action(low)
    if role != "combat":
        return (state_clips or _pick_state_clips_for_unit(clips))[role]
    if low in by_low:
        return by_low[low]

    def first_present(*candidates: str, allow_substring: bool = False) -> str | None:
        for c in candidates:
            if c.lower() in by_low:
                return by_low[c.lower()]
        if allow_substring:
            for c in candidates:
                cl = c.lower()
                for k_low, k_orig in by_low.items():
                    if cl in k_low:
                        return k_orig
        return None

    idle = (state_clips or {}).get("wait") or first_present("Idle_01", "Idle", "Wait_01", "Wait", allow_substring=True) or next(iter(clips))
    if low.startswith("swap"):
        return first_present("Atk_Wait_01", "Atk_Wait_02", "Booster_Start", "Guard_01") or idle
    if low.startswith("guard"):
        return first_present("Guard_01", "Guard_02", "Guard_Ing", "Guard", allow_substring=True) or idle
    if low.startswith("change"):
        if "ms" in low or "02" in low:
            return first_present("Change_02", "Change_01", "Change", allow_substring=True) or idle
        return first_present("Change_01", "Change_02", "Change", allow_substring=True) or idle
    if low.startswith("run"):
        if "left" in low:
            return first_present("Walk_Left", "QuickBooster_Left", "Booster_Ing", "Run") or idle
        if "right" in low:
            return first_present("Walk_Right", "QuickBooster_Right", "Booster_Ing", "Run") or idle
        if "back" in low:
            return first_present("Walk_Back", "QuickBooster_Back", "Booster_Back", "Run", "Booster_Ing") or idle
        return first_present("Run", "Walk_Front", "Booster_Ing", "Move") or idle
    if low.startswith("boost"):
        if low.endswith("_01"):
            if "back" in low:
                return first_present("QuickBooster_Back", "Booster_Ing") or idle
            if "left" in low:
                return first_present("QuickBooster_Left", "Booster_Ing") or idle
            if "right" in low:
                return first_present("QuickBooster_Right", "Booster_Ing") or idle
            return first_present("QuickBooster_Front", "Booster_Ing") or idle
        if low.endswith("_02"):
            return first_present("Booster_Ing", "QuickBooster_Front") or idle
        return first_present("Landing_00", "Booster_End", "Jump_End", "Booster_Ing") or idle
    if "jump" in low and not low.startswith("atk"):
        if low.endswith("_01") or "start" in low:
            return first_present("Jump_Start", "Jump_Up", "Jump", "Booster_Ing") or idle
        if low.endswith("_03") or "down" in low:
            return first_present("Jump_Down", "Landing_00", "Booster_Ing") or idle
        return first_present("Jump_Up", "Jump_Loop", "Booster_Ing", "Jump_Down") or idle

    if low.startswith("atk"):
        if low == "atk0" or low.startswith("atk0_"):
            # A suffix like stay02_1 identifies a stage, not skill number 1.
            match = re.search(r"(?:stay|dash)(\d+)(?:[-_](\d+))?", low)
            stage = int(match[1]) if match else 1
            part = int(match[2] or 1) if match else 1
            exact = first_present(
                f"Skill_{stage:02d}_{part:02d}", f"Skill_{stage:02d}",
                f"Special_{stage:02d}", f"Atk_{stage:02d}",
            )
            if exact:
                return exact
            return first_present(
                "Atk_extra_01", "Skill_01", "Skill_01_01", "Atk_01", "Summons_Atk_01",
                f"RangeAtk_{max(stage, 1):02d}", "RangeAtk_01",
            ) or idle

        b = _attack_binding(low, weapon_bindings or {})
        is_ranged = (b.get("range_type", 1) >= 2) if b is not None else low.startswith(("atk02", "atk03"))
        slot = (b or {}).get("source_slot", int(low[4]) if re.match(r"atk0[1-9]", low) else None)
        if is_ranged:
            if slot in (3, 4):
                direction = next((d for d in ("left", "right", "back") if d in low), "front")
                mode = "run_" if "_run_" in low else ("booster_" if "_dash_" in low else "")
                own = first_present(f"RangeAtk_{slot - 2:02d}_{mode}{direction}")
                if own:
                    return own
            if "_run_" in low:
                if "left" in low:
                    c = first_present("RangeAtk_00_Run_Left", "RangeAtk_01_Run_Left", "RangeAtk_00_Left", "RangeAtk_01_Left")
                elif "right" in low:
                    c = first_present("RangeAtk_00_Run_Right", "RangeAtk_01_Run_Right", "RangeAtk_00_Right", "RangeAtk_01_Right")
                elif "back" in low:
                    c = first_present("RangeAtk_00_Run_Back", "RangeAtk_01_Run_Back", "RangeAtk_00_Back", "RangeAtk_01_Back")
                else:
                    c = first_present("RangeAtk_00_Run_Front", "RangeAtk_01_Run_Front", "RangeAtk_00_Front", "RangeAtk_01_Front")
                if c:
                    return c
            if "_dash_" in low:
                if "left" in low:
                    c = first_present("RangeAtk_00_Booster_Left", "RangeAtk_01_Booster_Left", "RangeAtk_00_Left")
                elif "right" in low:
                    c = first_present("RangeAtk_00_Booster_Right", "RangeAtk_01_Booster_Right", "RangeAtk_00_Right")
                elif "back" in low:
                    c = first_present("RangeAtk_00_Booster_Back", "RangeAtk_01_Booster_Back", "RangeAtk_00_Back")
                else:
                    c = first_present("RangeAtk_00_Booster_Front", "RangeAtk_01_Booster_Front", "RangeAtk_00_Front")
                if c:
                    return c
            if slot == 2:
                return first_present(
                    "RangeAtk_00_Front", "RangeAtk_01_Front", "RangeAtk_01", "RangeAtk_02",
                    "Summons_Atk_01", "Atk_charge_01",
                ) or (
                    forward_ranged_clip if (forward_ranged_clip and forward_ranged_clip in clips) else None
                ) or first_present(
                    "Skill_01", "Skill_02_02", "Skill_02", "Skill_03", "Booster_Ing",
                ) or first_present("RangeAtk", allow_substring=True) or first_present("Atk_01", "Atk_02") or idle
            return first_present(
                "RangeAtk_01_Front", "RangeAtk_02", "Summons_Atk_01", "RangeAtk_00_Front",
            ) or (
                forward_ranged_clip if (forward_ranged_clip and forward_ranged_clip in clips) else None
            ) or first_present(
                "Skill_01", "Skill_02_02", "Skill_02", "Skill_03", "Atk_charge_01", "Booster_Ing",
            ) or first_present("RangeAtk", allow_substring=True) or first_present("Atk_01", "Atk_03") or idle

        # Melee slots (handle atk01_dash01..03 and both stay1..5 / stay01..05)
        combo = re.search(r"(?:dash|stay|combo)(\d+)(?:[_-](\d+))?", low)
        if combo and slot == 1:
            step, part = int(combo[1]), int(combo[2] or 1)
            staged = first_present(f"Atk_{step:02d}_{part:02d}", f"Atk_01_{step:02d}")
            if staged and f"atk_{step:02d}" not in by_low:
                return staged
        if "dash" in low:
            m_dash = re.search(r"dash(\d+)", low)
            d_step = int(m_dash.group(1)) if m_dash else 1
            if d_step >= 3:
                return first_present("Atk_03", "Atk_extra_01", "Booster_Atk", "Atk_01") or idle
            if d_step == 2:
                return first_present("Atk_02", "Booster_Atk", "Atk_03", "Atk_01") or idle
            return first_present("Booster_Atk", "Atk_01", "Atk_02", "Atk_03") or idle
        if low.startswith("atk04"):
            return first_present("Atk_04", "Atk_03", "Atk_02", "Atk_01", "Skill_01") or idle
        if low.startswith("atk03"):
            return first_present("Atk_03", "Atk_02", "Atk_04", "Atk_01", "Skill_01") or idle
        if low.startswith("atk02"):
            return first_present("Atk_02", "Atk_01", "Atk_03") or idle
        m_step = re.search(r"(?:stay|atk0\d_|combo)?0*([1-5])$", low)
        step = int(m_step.group(1)) if m_step else 1
        if step >= 5:
            return first_present("Atk_05", "Atk_extra_01", "Skill_01", "Atk_04", "Atk_03", "Atk_01") or idle
        if step == 4:
            return first_present("Atk_04", "Atk_05", "Atk_extra_01", "Skill_01", "Atk_03", "Atk_01") or idle
        if step == 3:
            return first_present("Atk_03", "Atk_04", "Atk_extra_01", "Atk_02", "Atk_01") or idle
        if step == 2:
            return first_present("Atk_02", "Atk_03", "Atk_01") or idle
        return first_present("Atk_01", "Atk_02", "Atk_03", "Skill_01") or idle

    if any(k in low for k in ("down", "groggy", "damage", "hit", "dead", "hurt", "knockdown", "getup")):
        return first_present("Down_Normal", "Groggy_01", "Damage_01", "Down_Short", allow_substring=True) or idle
    return idle


def _action_source(
    action: str, clips: dict, states: dict[str, str], weapons: dict[int, dict],
    stock_mod: mod_format.ModFile, baseline: Baseline | None,
    can_retarget: bool, forward_ranged_clip: str | None = None,
):
    """Resolve an action once so its event clock follows the same source."""
    low = action.lower()
    direct = _presentation_motion(action, states, stock_mod, baseline, can_retarget)
    if can_retarget and not low.startswith("atk") and (
        low.startswith(("run_", "boost", "jump", "guard", "swap"))
        or any(k in low for k in ("down", "groggy", "damage", "hit", "hurt", "knockdown", "getup", "standup", "dead"))
    ):
        direct = pick_stock_motion_for_action(action, stock_mod, baseline)
    if direct is not None:
        return direct, None
    clip = _pick_clip_for_action(action, clips, weapons, forward_ranged_clip, state_clips=states)
    if low.startswith("atk") and clip == states["wait"]:
        if can_retarget and baseline is not None:
            own = pick_stock_motion_for_action(action, stock_mod, baseline, own_only=True)
            if own is not None:
                return own, None
        # Non-biped rigs may only provide numbered, multi-part skill clips.
        available = sorted(k for k in clips if re.fullmatch(r"(?:skill|atk|rangeatk)_\d+(?:_\d+)?", k, re.I))
        if available:
            step = re.search(r"(?:dash|stay|combo)(\d+)", low)
            index = int(step[1]) - 1 if step else 0
            clip = available[index] if 0 <= index < len(available) else available[0]
    return None, clip


def _pick_fallback_bone_clip(clip_tuple: tuple, target_skeleton) -> tuple | None:
    """When primary clip has incompatible bone names, return None."""
    clip, clip_skel = clip_tuple[0], clip_tuple[1]
    clip_names = {b.name for b in clip_skel.bones}
    target_names = {b.name for b in target_skeleton.bones}
    return clip_tuple if len(clip_names & target_names) >= min(4, len(target_names)) else None


def _detect_audio_traits(family_key: str, source_sounds: list[str] | None = None) -> tuple[bool, bool, bool]:
    """Return (is_tread, is_hover, is_gn) from unit family and source sound traits."""
    fk = family_key.lower()
    joined = " ".join(source_sounds or []).lower()
    is_tread = any(k in fk for k in ("guntank", "hildolfr", "zaku_tank")) or "909_caterpillar" in joined
    is_hover = any(k in fk for k in ("dom", "apsaras", "ball", "flag", "enact", "hellion", "aegis_ma", "kyrios_ma")) or "911_hover" in joined
    is_gn = any(k in fk for k in ("exia", "dynames", "kyrios", "virtue", "nadleeh", "astraea", "00", "0_gundam", "gn_")) or "914_gnboost" in joined
    return is_tread, is_hover, is_gn


def _bind_attack_variants(stock, unit_raw: bytes, bindings: dict[int, dict]) -> dict[int, dict]:
    """Identify alternate attack banks only from unique native attachment names."""
    owners = defaultdict(set)
    for slot in bindings:
        offset = 0x902 + (slot - 1) * 200
        names = mod_format.decode_wstr(unit_raw[offset:offset + 200])[0]
        for name in names.split(";"):
            if name.strip():
                owners[name.strip().casefold()].add(slot)
    candidates = defaultdict(set)
    for anim in stock.animations:
        match = re.match(r"atk0([1-9])(?:_|$)", anim.name, re.I)
        if not match or int(match[1]) in bindings or not anim.events:
            continue
        for fr, records in anim.events.frames:
            if fr < 0:
                continue
            for rec in records:
                if len(rec) == 172 and struct.unpack_from("<i", rec, 4)[0] == 6:
                    socket = mod_format.decode_wstr(rec[44:])[0].strip().casefold()
                    candidates[int(match[1])].update(owners.get(socket, ()))
    resolved = dict(bindings)
    for bank, slots in candidates.items():
        if len(slots) == 1:
            slot = next(iter(slots))
            resolved[bank] = dict(bindings[slot], source_slot=slot)
    return resolved


def _attack_binding(action: str, bindings: dict[int, dict]) -> dict | None:
    # atk0_* is a special sequence. Never alias it to slot 1 or borrow slot 2.
    match = re.match(r"atk0([1-9])(?:_|$)", action, re.I)
    return bindings.get(int(match[1])) if match else None


def _replace_audio(events: mod_format.FrameEvents | None, cues: dict[str, set[int]]) -> mod_format.FrameEvents:
    """Rebuild playback once, without changing non-audio resource indices or commands."""
    resources = list(events.resources) if events else []
    sound_slots = [i for i, (kind, _) in enumerate(resources) if kind == SOUND_TYPE]
    frames = defaultdict(list)
    for frame, records in events.frames if events else ():
        for rec in records:
            if len(rec) == mod_format.ANIM_EVENT_SIZE:
                slot, cmd = struct.unpack_from("<ii", rec)
                if cmd in (11, 12) or (cmd == 14 and slot in sound_slots):
                    continue
            frames[frame].append(rec)
    free = iter(sound_slots)
    for path, ticks in cues.items():
        norm = model_audio_events.normalize_sound_vpath(path)
        slot = next(free, len(resources))
        entry = (SOUND_TYPE, mod_format.encode_wstr(norm.replace("/", "\\"), mod_format.RESOURCE_PATH_SIZE))
        if slot == len(resources):
            resources.append(entry)
        else:
            resources[slot] = entry
        frames[-1].append(model_audio_events.build_sound_preload_event(slot, norm))
        for tick in sorted(ticks):
            frames[tick].append(model_audio_events.build_sound_play_event(slot))
    return mod_format.FrameEvents(resources=resources, frames=sorted(frames.items()))


def _ensure_sd2_action_audio(
    events: mod_format.FrameEvents | None,
    action_name: str,
    num_frames: int,
    weapon_bindings: dict[int, dict],
    *,
    src_clip_name: str | None = None,
    clip_sound_map: dict[str, list[tuple[float | None, str]]] | None = None,
    time_scale: float = 1.0,
    is_hover: bool = False,
    is_tread: bool = False,
    is_gn: bool = False,
    index: AssetIndex | None = None,
    baseline: Baseline | None = None,
    overlay: dict[str, bytes] | None = None,
) -> mod_format.FrameEvents | None:
    """Use a single sound timeline per action. Unresolved cues stay in the report."""
    if overlay is None or num_frames <= 0:
        return events
    low = action_name.lower()
    role = _state_role_for_action(low)
    clip = (src_clip_name or "").lower()
    if role in ("wait", "choice", "lose") or (role == "win" and not clip.startswith(("victory", "win"))):
        return events

    inherited = []
    if events is not None:
        for frame, records in events.frames:
            if frame < 0:
                continue
            for rec in records:
                if len(rec) == mod_format.ANIM_EVENT_SIZE and struct.unpack_from("<i", rec, 4)[0] == 11:
                    slot = int(struct.unpack_from("<f", rec, 8)[0])
                    path = mod_format.decode_wstr(events.resources[slot][1])[0].replace("\\", "/").lower()
                    inherited.append((frame, path))

    binding = _attack_binding(low, weapon_bindings)
    if binding and binding.get("preserve_native_audio"):
        return events
    fire = (binding or {}).get("fire_sfx")
    cues: dict[str, set[int]] = defaultdict(set)
    shots: dict[str, set[int]] = defaultdict(set)
    for seconds, path in (clip_sound_map or {}).get(clip, []):
        if seconds is None or index is None or baseline is None:
            continue
        pos = math.floor(seconds * ani_format.FPS * time_scale + 0.5)
        if pos >= num_frames + 1:
            continue  # deliberately sliced clips must not replay their entire tail
        frame = model_audio_events.clamp_trigger_frame(pos, num_frames)
        norm = path.lower().replace("\\", "/")
        is_shot = False
        if binding:
            # A shared ranged clip may be used by different weapons. Only accept
            # its firing sound for a compatible slot. Hits belong to the weapon.
            if "/hit/" in norm or "/hit_" in norm:
                continue
            is_shot = matches_fire_sound(path, binding["sound_class"])
            if not is_shot and ("/weapon/" in norm or norm.endswith((
                "/beam.mp3", "/saber.mp3", "/saber02.mp3", "/machinegun.mp3",
                "/bazooka.mp3", "/mega_01.mp3", "/tonfa.mp3", "/kick.mp3",
            ))):
                continue
        resolved = ensure_sd2_sound(path, index, baseline, overlay)
        if not resolved:
            raise ValueError(f"Cannot resolve audio for {action_name}/{clip}: {path}")
        (shots if is_shot else cues)[resolved].add(frame)

    if binding:
        # A first-generation burst can share a single-shot clip. Keep its
        # native shot count rather than layering an extra generic shot over it.
        native_shots = {fr for fr, snd in inherited if snd == fire}
        if len(native_shots) > sum(map(len, shots.values())):
            if not cues:
                return events
            shots = {fire: native_shots}
        for path, frames in shots.items():
            cues[path].update(frames)
    if cues:
        return _replace_audio(events, cues)
    if inherited or role != "combat":
        return events

    # A weapon can still have a native
    # muzzle trigger even when its source animation has no audio binding.
    if fire and events:
        muzzle = {fr for fr, recs in events.frames if fr >= 0 and any(
            len(rec) == mod_format.ANIM_EVENT_SIZE and struct.unpack_from("<i", rec, 4)[0] == 6
            for rec in recs
        )}
        if muzzle:
            return _replace_audio(events, {fire: {model_audio_events.clamp_trigger_frame(fr, num_frames) for fr in muzzle}})
    if low.startswith(("run", "boost", "jump", "change", "swap", "guard", "down", "groggy")):
        sound = pick_event_sound(low, None, overlay, is_hover=is_hover, is_tread=is_tread, is_gn=is_gn)
        if sound:
            # Keep the two-step cadence for movement without inherited events.
            if low.startswith("run") and num_frames > 4:
                second = "tread2" if is_tread else ("hover" if is_hover else "step2")
                other = f"sdrs/sd2s_{second}.zsd"
                cues[sound].add(model_audio_events.clamp_trigger_frame(num_frames // 4, num_frames))
                cues[other if other in overlay else sound].add(
                    model_audio_events.clamp_trigger_frame(3 * num_frames // 4, num_frames)
                )
                return _replace_audio(events, cues)
            return _replace_audio(events, {sound: {model_audio_events.clamp_trigger_frame(1, num_frames)}})
    return events


def _retarget_events(
    stock_events: mod_format.FrameEvents | None,
    action_name: str,
    target_frames: int,
    weapon_bindings: dict[int, dict],
    *,
    stock_num_frames: int | None = None,
    baseline: Baseline | None = None,
    index: AssetIndex | None = None,
    overlay: dict[str, bytes] | None = None,
    theme_color: str = "pink",
    is_hover: bool = False,
    is_tread: bool = False,
    is_gn: bool = False,
    allow_single_muzzle_only: bool = False,
) -> mod_format.FrameEvents | None:
    """Preserve native control commands and map only resolved presentation resources."""
    if stock_events is None:
        return None
    low = action_name.lower()
    strip_particles = low.startswith(_NON_PARTICLE_ACTION_PREFIXES) or low == "global_script"
    binding = _attack_binding(low, weapon_bindings)
    color = (binding or {}).get("event_color") or (binding or {}).get("color") or theme_color

    new_resources: list[tuple[int, bytes]] = []
    old_to_new_idx: dict[int, int] = {}
    idx_to_new_leaf: dict[int, tuple[int, str]] = {}
    for idx, (kind, res_bytes) in enumerate(stock_events.resources):
        orig_path = res_bytes.decode("utf-16-le", "ignore").split("\0", 1)[0].replace("\\", "/").lower()
        if kind == ZFX_TYPE:
            if strip_particles:
                continue
            use_muzzle = binding and binding.get("muzzle_fx") and Path(orig_path).name in (
                "0199.zfx", "0103.zfx", "0067.zfx",
            )
            if use_muzzle:
                target_zfx = binding["muzzle_fx"]
            elif baseline is not None and index is not None and overlay is not None and orig_path:
                target_zfx = remap_stock_event_zfx(orig_path, color, action_name, baseline, index, overlay)
            else:
                target_zfx = (binding or {}).get("muzzle_fx") or orig_path
            enc = target_zfx.replace("/", "\\").encode("utf-16-le")
            new_i = len(new_resources)
            new_resources.append((kind, enc.ljust(64, b"\0")[:64]))
            old_to_new_idx[idx] = new_i
            idx_to_new_leaf[new_i] = (kind, PurePosixPath(target_zfx).name)
        elif kind == SOUND_TYPE:
            target_zsd = orig_path
            if overlay is not None and _state_role_for_action(low) == "combat" and not (binding or {}).get("preserve_native_audio"):
                target_zsd = pick_event_sound(
                    action_name, binding, overlay, is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
                ) or orig_path
            enc = target_zsd.replace("/", "\\").encode("utf-16-le")
            new_i = len(new_resources)
            new_resources.append((kind, enc.ljust(64, b"\0")[:64]))
            old_to_new_idx[idx] = new_i
            idx_to_new_leaf[new_i] = (kind, PurePosixPath(target_zsd).name)
        else:
            new_i = len(new_resources)
            new_resources.append((kind, res_bytes))
            old_to_new_idx[idx] = new_i

    max_fr = max(0, target_frames - 1)
    by_frame: dict[int, list[bytes]] = {}
    scale_frames = (
        (low.startswith("run") or _state_role_for_action(low) != "combat")
        and stock_num_frames and stock_num_frames > 0 and target_frames > 0 and target_frames != stock_num_frames
    )
    played: set[tuple[int, bytes]] = set()
    muzzle_seen_frames: set[int] = set()
    for fr, evs in stock_events.frames:
        if fr < 0:
            dst_fr = -1
        elif scale_frames:
            dst_fr = model_audio_events.clamp_trigger_frame(round(fr * target_frames / stock_num_frames), target_frames)
        else:
            dst_fr = model_audio_events.clamp_trigger_frame(fr, target_frames) if fr >= max(1, target_frames - 1) else min(fr, max_fr)
        for ev in evs:
            if len(ev) != 172:
                by_frame.setdefault(dst_fr, []).append(ev)
                continue
            w0, w1 = struct.unpack_from("<ii", ev, 0)
            if strip_particles and w1 in (6, 8, 9, 10):
                continue
            if w1 in (8, 9, 10, 14) and w0 >= 0:
                if w0 not in old_to_new_idx:
                    continue
                new_w0 = old_to_new_idx[w0]
                buf = bytearray(ev)
                struct.pack_into("<i", buf, 0, new_w0)
                if dst_fr < 0 and w1 == 14 and new_w0 in idx_to_new_leaf and idx_to_new_leaf[new_w0][0] == SOUND_TYPE:
                    leaf = idx_to_new_leaf[new_w0][1].encode("utf-16-le").ljust(128, b"\0")[:128]
                    buf[44:172] = leaf
                ev = bytes(buf)
            elif w1 in (6, 11):
                w2f = struct.unpack_from("<f", ev, 8)[0]
                old_ridx = int(round(w2f)) if math.isfinite(w2f) else 0
                if old_ridx not in old_to_new_idx:
                    continue
                if w1 == 6 and allow_single_muzzle_only and binding and binding.get("range_type", 1) >= 2:
                    ev_nm = ev[44:172].decode("utf-16-le", "ignore").split("\0", 1)[0].strip().lower()
                    is_non_muzzle = any(
                        tok in ev_nm
                        for tok in (
                            "booster", "fboost", "null", "centeraxis", "bip", "t_node",
                            "eye", "boomerang", "dash", "smoke", "dust", "sword", "saber",
                        )
                    )
                    if not is_non_muzzle:
                        if dst_fr in muzzle_seen_frames:
                            continue
                        muzzle_seen_frames.add(dst_fr)
                buf = bytearray(ev)
                if w1 == 11 and dst_fr >= 0:
                    key = (dst_fr, new_resources[old_to_new_idx[old_ridx]][1])
                    if key in played:
                        continue
                    played.add(key)
                struct.pack_into("<f", buf, 8, float(old_to_new_idx[old_ridx]))
                ev = bytes(buf)
            by_frame.setdefault(dst_fr, []).append(ev)
    if not new_resources and not by_frame:
        return None
    return mod_format.FrameEvents(resources=new_resources, frames=sorted(by_frame.items()))


def _referenced_event_nodes(animations: list[mod_format.Animation], *, include_saber_nodes: bool = True) -> set[str]:
    names: set[str] = {"R13", "L13"}
    for a in animations:
        if a.events is None:
            continue
        for _fr, evs in a.events.frames:
            for ev in evs:
                if len(ev) == 172:
                    w1 = struct.unpack_from("<i", ev, 4)[0]
                    # Only cmd=6 PlayEffect targets scene nodes; cmd=8/9/10 hold effect-instance tag names.
                    if w1 == 6:
                        node_name = ev[44:172].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
                        nl = node_name.lower()
                        if not include_saber_nodes and ("sword" in nl or "saber" in nl or "sabre" in nl):
                            continue
                        if node_name:
                            names.add(node_name)
    return names


_BOOSTER_BACK_WORLD_ROT = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -0.81915204, 0.57357644],
    [0.0, -0.57357644, -0.81915204],
], dtype=np.float64)

_FOOT_DOWN_WORLD_ROT = np.array([
    [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
], dtype=np.float64)


def _ensure_event_dummy_nodes(model: mod_format.ModFile, required_names: set[str], *, melee_mesh_idx: int | None = None) -> None:
    existing_lower = {n.name.casefold(): i for i, n in enumerate(model.nodes)}
    # Measure authored body bounding box in bind-world space (exclude weapon s0/m0/r0/b0/d0 and _ol outline nodes)
    bmins, bmaxs = [], []
    torso_max_z_list: list[float] = []
    torso_bone_lowers = {
        "bone_booster", "bone_booster_l", "bone_booster_r", "dummy_booster_01", "dummy_booster_02",
        "bip001 spine", "bip001 spine1", "bip01 spine", "bip01 spine1", "bip02",
        "bone_backpack", "bone_wing_l", "bone_wing_r",
    }
    _equip_mesh_re = re.compile(r"^[smrdb]\d+(?:_ol\d*)?$", re.IGNORECASE)
    for n in model.nodes:
        if n.mesh is None or n.bbox_min == n.bbox_max:
            continue
        nl_n = n.name.lower()
        if nl_n.endswith(("_ol", "_ol0", "_ol1")) or _equip_mesh_re.match(nl_n):
            continue
        if n.mesh.bones:
            pts_w = np.asarray([n.bbox_min, n.bbox_max], dtype=np.float64)
        elif n.vertex_format == mod_format.VF_POS_NORMAL_UV and n.mesh.vertex_count > 0:
            arr_v = np.frombuffer(n.mesh.vertex_data, dtype=np.float32).reshape((-1, 8))[:, :3]
            if len(arr_v) <= 4 and float((arr_v.max(axis=0) - arr_v.min(axis=0)).max()) < 0.05:
                continue
            wtm = np.asarray(n.world_tm, dtype=np.float64).reshape(4, 4)
            pts_w = arr_v @ wtm[:3, :3] + wtm[3, :3]
        else:
            continue
        bmins.append(pts_w.min(axis=0))
        bmaxs.append(pts_w.max(axis=0))
        pnm = model.nodes[n.parent].name.lower() if 0 <= n.parent < len(model.nodes) else ""
        if pnm in torso_bone_lowers or "booster" in pnm or "backpack" in pnm:
            torso_max_z_list.append(float(pts_w[:, 2].max()))
    if not bmins:
        for n in model.nodes:
            if n.mesh is not None and n.bbox_min != n.bbox_max and not _equip_mesh_re.match(n.name):
                wtm = np.asarray(n.world_tm, dtype=np.float64).reshape(4, 4)
                c_pts = np.asarray([n.bbox_min, n.bbox_max], dtype=np.float64)
                if not n.mesh.bones:
                    c_pts = c_pts @ wtm[:3, :3] + wtm[3, :3]
                bmins.append(c_pts.min(axis=0))
                bmaxs.append(c_pts.max(axis=0))
    if bmins:
        bb_min = np.min(np.asarray(bmins, dtype=np.float64), axis=0)
        bb_max = np.max(np.asarray(bmaxs, dtype=np.float64), axis=0)
    else:
        bb_min = np.array([-4.0, 0.0, -3.0], dtype=np.float64)
        bb_max = np.array([4.0, 12.0, 3.0], dtype=np.float64)
    w = max(2.0, float(bb_max[0] - bb_min[0]))
    h = max(4.0, float(bb_max[1] - bb_min[1]))
    d = max(2.0, float(bb_max[2] - bb_min[2]))
    raw_cx = 0.5 * float(bb_min[0] + bb_max[0])
    # Clamp body centerline X near 0 so asymmetric shoulder gear never skews left/right thrusters off-torso
    cx = float(np.clip(raw_cx, -0.5, 0.5)) if (bb_min[0] < -1.0 and bb_max[0] > 1.0) else raw_cx
    cy, cz = 0.5 * float(bb_min[1] + bb_max[1]), 0.5 * float(bb_min[2] + bb_max[2])
    backpack_z = max(torso_max_z_list) if torso_max_z_list else float(bb_max[2] - 0.14 * d)

    def _find_node(*cands: str) -> int | None:
        for c in cands:
            idx = existing_lower.get(c.casefold())
            if idx is not None:
                return idx
        return None

    torso_idx = _find_node("Bip001 Spine1", "Bip01 Spine1", "Bip001 Spine", "Bip01 Spine", "Bip02", "Bipcore", "Bip01") or 0
    pelvis_idx = _find_node("Bip001 Pelvis", "Bip01 Pelvis", "Bip001", "Bipcore", "Bip03A", "Bip01") or torso_idx
    head_idx = _find_node("Bip001 Head", "Bip01 Head", "Bip001 Neck", "Bip01 Neck") or torso_idx
    l_calf_idx = _find_node("Bip001 L Calf", "Bip01 L Calf", "BipL12", "Bip001 L Foot", "BipL13") or pelvis_idx
    r_calf_idx = _find_node("Bip001 R Calf", "Bip01 R Calf", "BipR12", "Bip001 R Foot", "BipR13") or pelvis_idx
    l_foot_idx = _find_node("Bip001 L Foot", "Bip01 L Foot", "BipL13", "Bip001 L Calf") or pelvis_idx
    r_foot_idx = _find_node("Bip001 R Foot", "Bip01 R Foot", "BipR13", "Bip001 R Calf") or pelvis_idx
    r_hand_idx = _find_node("Dummy_Weapon_01", "Bip001 R Hand", "Bip01 R Hand", "BipR03") or torso_idx

    def _world_pos(idx: int) -> np.ndarray:
        return np.asarray(model.nodes[idx].world_tm, dtype=np.float64).reshape(4, 4)[3, :3].copy()

    def _set_or_add_dummy(nm: str, parent_idx: int, world_pos: np.ndarray, world_rot: np.ndarray) -> None:
        p_node = model.nodes[parent_idx]
        m_p = np.asarray(p_node.world_tm, dtype=np.float64).reshape(4, 4)
        m_w = np.eye(4, dtype=np.float64)
        m_w[:3, :3] = world_rot
        m_w[3, :3] = world_pos
        m_loc = m_w @ np.linalg.inv(m_p)
        u_m, _, vt_m = np.linalg.svd(m_loc[:3, :3])
        rot_loc = u_m @ vt_m
        if np.linalg.det(rot_loc) < 0:
            rot_loc[:, -1] *= -1.0
        m_loc[:3, :3] = rot_loc
        ex_idx = existing_lower.get(nm.casefold())
        if ex_idx is not None and ex_idx != parent_idx:
            nd_ex = model.nodes[ex_idx]
            if nd_ex.kind == mod_format.NODE_DUMMY and nd_ex.mesh is None and ex_idx != 0:
                # Re-seat existing dummy node (only if not parent of other nodes, or keep existing parent)
                has_children = any(other.parent == ex_idx for other in model.nodes)
                if not has_children and parent_idx < ex_idx:
                    nd_ex.parent = parent_idx
                else:
                    p_cur = nd_ex.parent
                    if 0 <= p_cur < len(model.nodes):
                        m_p_ex = np.asarray(model.nodes[p_cur].world_tm, dtype=np.float64).reshape(4, 4)
                        m_loc = m_w @ np.linalg.inv(m_p_ex)
                        u_e, _, vt_e = np.linalg.svd(m_loc[:3, :3])
                        rot_loc = u_e @ vt_e
                        if np.linalg.det(rot_loc) < 0:
                            rot_loc[:, -1] *= -1.0
                        m_loc[:3, :3] = rot_loc
                nd_ex.local_tm = tuple(float(x) for x in m_loc.ravel())
                nd_ex.rotation = _quat_from_row_matrix(rot_loc)
                nd_ex.position = tuple(float(x) for x in m_loc[3, :3])
                nd_ex.world_tm = tuple(float(x) for x in m_w.ravel())
                nd_ex.offset_tm = tuple(float(x) for x in np.linalg.inv(m_w).ravel())
            return
        idx = len(model.nodes)
        model.nodes.append(mod_format.Node(
            name=nm,
            kind=mod_format.NODE_DUMMY,
            index=idx,
            parent=parent_idx,
            local_tm=tuple(float(x) for x in m_loc.ravel()),
            rotation=_quat_from_row_matrix(rot_loc),
            position=tuple(float(x) for x in m_loc[3, :3]),
            world_tm=tuple(float(x) for x in m_w.ravel()),
            offset_tm=tuple(float(x) for x in np.linalg.inv(m_w).ravel()),
        ))
        existing_lower[nm.casefold()] = idx

    for nm in sorted(required_names):
        nl = nm.lower()
        if nl == "null":
            if existing_lower.get("null") == 0:
                continue
            w_pos = np.array([cx, float(bb_min[1]), cz], dtype=np.float64)
            _set_or_add_dummy(nm, 0, w_pos, np.eye(3, dtype=np.float64))
        elif nl in ("l13", "r13"):
            p_idx = r_foot_idx if "r" in nl else l_foot_idx
            fp = _world_pos(p_idx)
            w_pos = np.array([fp[0], max(float(bb_min[1]) + 0.04 * h, float(fp[1]) - 0.04 * h), fp[2]], dtype=np.float64)
            _set_or_add_dummy(nm, p_idx, w_pos, _FOOT_DOWN_WORLD_ROT)
        elif "booster" in nl or re.match(r"^f?boost", nl):
            m_idx = re.search(r"(\d+)$", nl)
            b_num = int(m_idx.group(1)) if m_idx else 1
            is_right = (b_num % 2 == 0) or ("_r" in nl)
            if b_num in (1, 2) or "back" in nl or "sp" in nl or b_num >= 5:
                p_idx = torso_idx
                tier = max(0, (b_num - 5) // 2) if b_num >= 5 else 0
                x_off = (0.13 if is_right else -0.13) * w * (1.0 + 0.22 * tier)
                y_off = float(bb_min[1]) + (0.64 if b_num <= 2 else max(0.50, 0.60 - 0.04 * tier)) * h
                rear_z = min(float(bb_max[2]) + 0.04 * d, max(backpack_z, cz + 0.24 * d))
                w_pos = np.array([cx + x_off, y_off, rear_z], dtype=np.float64)
                _set_or_add_dummy(nm, p_idx, w_pos, _BOOSTER_BACK_WORLD_ROT)
            else:
                p_idx = r_calf_idx if is_right else l_calf_idx
                cp = _world_pos(p_idx)
                w_pos = np.array([cp[0], max(float(bb_min[1]) + 0.24 * h, float(cp[1])), max(float(cp[2]) + 0.10 * d, cz + 0.12 * d)], dtype=np.float64)
                _set_or_add_dummy(nm, p_idx, w_pos, _BOOSTER_BACK_WORLD_ROT)
        elif nm.casefold() in existing_lower:
            continue
        elif "boomerang" in nl:
            is_right = "02" in nl or "_r" in nl
            w_pos = np.array([cx + (0.28 if is_right else -0.28) * w, float(bb_min[1]) + 0.68 * h, float(bb_min[2]) + 0.15 * d], dtype=np.float64)
            _set_or_add_dummy(nm, torso_idx, w_pos, np.eye(3, dtype=np.float64))
        elif "head machine gun" in nl or "vulcan" in nl:
            is_right = "02" in nl or "_r" in nl
            w_pos = np.array([cx + (0.11 if is_right else -0.11) * w, float(bb_max[1]) - 0.14 * h, float(bb_min[2]) + 0.22 * d], dtype=np.float64)
            _set_or_add_dummy(nm, head_idx, w_pos, np.eye(3, dtype=np.float64))
        elif nl == "eye":
            w_pos = np.array([cx, float(bb_max[1]) - 0.18 * h, float(bb_min[2]) + 0.18 * d], dtype=np.float64)
            _set_or_add_dummy(nm, head_idx, w_pos, np.eye(3, dtype=np.float64))
        elif "t_node" in nl:
            w_pos = np.array([cx, float(bb_min[1]) + 0.56 * h, float(bb_min[2]) - 0.08 * d], dtype=np.float64)
            _set_or_add_dummy(nm, pelvis_idx, w_pos, np.eye(3, dtype=np.float64))
        elif nl in ("centeraxis", "bipcore") or "body" in nl or "chest" in nl:
            w_pos = np.array([cx, cy, cz], dtype=np.float64)
            _set_or_add_dummy(nm, pelvis_idx, w_pos, np.eye(3, dtype=np.float64))
        elif "sword" in nl or "saber" in nl or "sabre" in nl or "blade" in nl or "toma" in nl or re.match(r"^beam0?\d+$", nl):
            p_sword = melee_mesh_idx if melee_mesh_idx is not None else r_hand_idx
            w_pos = _world_pos(p_sword)
            r_sb = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            _set_or_add_dummy(nm, p_sword, w_pos, r_sb)
        else:
            p_idx = r_hand_idx if ("rifle" in nl or "gun" in nl or "bazooka" in nl or "muzzle" in nl) else torso_idx
            _set_or_add_dummy(nm, p_idx, _world_pos(p_idx), np.eye(3, dtype=np.float64))


def _safe_resolve_materials(mesh, authored: dict, index: AssetIndex | None = None) -> list[dict]:
    """Populate authored entries for every material slot using exact, casefold, leaf, or embedded DDS matches."""
    by_low = {k.lower(): authored[k] for k in authored}
    by_leaf = {k.rsplit("/", 1)[-1].lower(): authored[k] for k in authored}
    missing = [n for n in mesh.material_names if n not in authored]
    for n in missing:
        low = n.lower()
        leaf = n.rsplit("/", 1)[-1].lower()
        if low in by_low:
            authored[n] = by_low[low]
        elif leaf in by_leaf:
            authored[n] = by_leaf[leaf]

    still_missing = [n for n in mesh.material_names if n not in authored]
    if still_missing:
        try:
            resolve_missing_materials(mesh, authored, {}, still_missing)
        except ValueError:
            pass
    for slot, n in enumerate(mesh.material_names):
        if n not in authored:
            cands = [p for p in mesh.materials[slot] if p.lower().endswith(".dds")]
            if not cands and index is not None:
                cands = ["plainwhite.dds"]
            authored[n] = (cands[0] if cands else "plainwhite.dds", (1.0, 1.0, 1.0, 1.0), (0.5, 0.5, 0.5, 1.0))

    # Guard against XML referencing an unindexed texture path
    if index is not None:
        for k, (lp, diff, amb) in list(authored.items()):
            if lp and lp.lower() != "plainwhite.dds" and index.resolve(lp) is None:
                authored[k] = ("plainwhite.dds", diff, amb)
    return []


def _scale_tracks(tracks: dict[str, ani_format.BoneTrack], ratio: float) -> dict[str, ani_format.BoneTrack]:
    """Scale keyframe timestamps uniformly so a long authored clip fits a 1st-gen state timeout."""
    scaled: dict[str, ani_format.BoneTrack] = {}
    for bname, tr in tracks.items():
        scaled[bname] = ani_format.BoneTrack(
            translation=[(t * ratio, v) for t, v in tr.translation] if tr.translation is not None else None,
            rotation=[(t * ratio, v) for t, v in tr.rotation] if tr.rotation is not None else None,
            scale=[(t * ratio, v) for t, v in tr.scale] if tr.scale is not None else None,
            interpolation=tr.interpolation,
        )
    return scaled


def _quat_from_row_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    """Extract (x, y, z, w) for D3D row-vector matrix r (ani_format.compose layout)."""
    m = r.T
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return ani_format.quat_normalize((float(x), float(y), float(z), float(w)))


def _octahedral_rotations() -> list[np.ndarray]:
    """Return all 24 proper (det == +1) axis-aligned 3x3 rotation matrices."""
    mats: list[np.ndarray] = []
    for p0 in range(3):
        for p1 in range(3):
            if p1 == p0:
                continue
            p2 = 3 - p0 - p1
            for s0 in (-1.0, 1.0):
                for s1 in (-1.0, 1.0):
                    for s2 in (-1.0, 1.0):
                        mat = np.zeros((3, 3), dtype=np.float64)
                        mat[0, p0] = s0
                        mat[1, p1] = s1
                        mat[2, p2] = s2
                        if np.linalg.det(mat) > 0.5:
                            mats.append(mat)
    return mats


_OCT_ROTATIONS = _octahedral_rotations()


def _evaluate_pose_worlds(model_obj: mod_format.ModFile, ani_obj: ani_format.AniFile | None, frame: int) -> list[np.ndarray]:
    """Compute posed world matrices for all nodes at one animation frame."""
    ani_by_name = {b.name: b for b in ani_obj.bones} if ani_obj is not None else {}
    worlds: list[np.ndarray] = []
    for node in model_obj.nodes:
        ab = ani_by_name.get(node.name)
        loc = np.asarray(ani_format.evaluate_local(ab, frame)).reshape(4, 4) if ab is not None else np.asarray(node.local_tm).reshape(4, 4)
        worlds.append(loc if node.parent < 0 else loc @ worlds[node.parent])
    return worlds


def _pick_best_forward_ranged_clip(clips: dict[str, tuple], skeleton, scale: float) -> str | None:
    """When RangeAtk_00_Front is absent, pick the attack/skill clip that points the right arm/gun furthest forward (-Z)."""
    by_name = {b.name.lower(): (i, b) for i, b in enumerate(skeleton.bones)}
    ua_pair = by_name.get("bip001 r upperarm") or by_name.get("bip01 r upperarm") or by_name.get("bipr01")
    hand_pair = by_name.get("dummy_weapon_01") or by_name.get("bip001 r hand") or by_name.get("bip01 r hand") or by_name.get("bipr03")
    if hand_pair is None:
        return None
    ua_idx = ua_pair[0] if ua_pair is not None else None
    hand_idx = hand_pair[0]
    binds = rest_to_native(skeleton, scale)

    best_score = 1e9
    best_name: str | None = None
    for cname, (clip, clip_skel) in clips.items():
        clow = cname.lower()
        if not any(tok in clow for tok in ("rangeatk", "summons_atk", "skill_", "atk_charge", "atk_0")):
            continue
        if any(bad in clow for bad in ("wait", "start", "dead", "down", "damage")):
            continue
        try:
            tracks, _ = _collect_tracks(clip, clip_skel, skeleton, scale)
        except Exception:
            continue
        last_t = max((r[-1][0] for tr in tracks.values() for r in (tr.translation, tr.rotation, tr.scale) if r), default=0.0)
        nf = max(1, int(math.ceil(last_t * ani_format.FPS - 1e-6)))
        ani_obj = ani_format.build_ani(binds, tracks, num_frames=nf)
        ab_by_name = {b.name: b for b in ani_obj.bones}
        min_z = 1.0
        for fr in sorted({min(nf - 1, max(0, int(nf * r))) for r in (0.15, 0.25, 0.35, 0.5)}):
            worlds: list[np.ndarray] = []
            for bi, ub in enumerate(skeleton.bones):
                ab = ab_by_name.get(ub.name)
                loc = np.asarray(ani_format.evaluate_local(ab, fr)).reshape(4, 4) if ab is not None else np.asarray(ani_format.compose(binds[bi].scale, binds[bi].rotation, binds[bi].translation)).reshape(4, 4)
                p = -1 if ub.parent is None else ub.parent
                worlds.append(loc if p < 0 else loc @ worlds[p])
            if ua_idx is not None:
                v = worlds[hand_idx][3, :3] - worlds[ua_idx][3, :3]
            else:
                v = ((np.array([0.0, 0.0, -10.0, 1.0]) @ worlds[hand_idx])[:3] - worlds[hand_idx][3, :3])
            v /= max(float(np.linalg.norm(v)), 1e-6)
            if v[2] < min_z:
                min_z = float(v[2])
        bonus = -0.25 if any(k in clow for k in ("rangeatk", "summons", "skill")) else 0.0
        score = min_z + bonus
        if score < best_score:
            best_score = score
            best_name = cname
    return best_name


def _ancestor_names(model_obj: mod_format.ModFile, node_idx: int) -> list[str]:
    names: list[str] = []
    cur = node_idx
    seen: set[int] = set()
    while 0 <= cur < len(model_obj.nodes) and cur not in seen:
        seen.add(cur)
        names.append(model_obj.nodes[cur].name.lower())
        cur = model_obj.nodes[cur].parent
    return names


def _is_right_arm_chain(chain: list[str]) -> bool:
    return any(tok in nm for nm in chain for tok in RIGHT_ARM_ANCESTORS)


def _is_left_arm_chain(chain: list[str]) -> bool:
    return any(tok in nm for nm in chain for tok in LEFT_ARM_ANCESTORS)


def _is_stowage_chain(chain: list[str]) -> bool:
    if chain and chain[0] in STOWAGE_SOCKETS:
        return True
    return any(tok in nm for nm in chain for tok in STOWAGE_ANCESTORS)


def _weapon_barrel_vector(wmod: mod_format.ModFile) -> np.ndarray:
    """Return unit barrel direction vector in weapon-model space (grip at origin)."""
    for nd in wmod.nodes:
        if nd.name.lower() in ("dummy_point_01", "dummy_ponit_01", "dummy001"):
            p_muz = np.asarray(nd.world_tm, dtype=np.float64).reshape(4, 4)[3, :3]
            nrm = float(np.linalg.norm(p_muz))
            if nrm > 0.3:
                return p_muz / nrm
    pts: list[np.ndarray] = []
    for nd in wmod.nodes:
        if nd.mesh is None or nd.vertex_format != mod_format.VF_POS_NORMAL_UV:
            continue
        wtm = np.asarray(nd.world_tm, dtype=np.float64).reshape(4, 4)
        for v in struct.iter_unpack("<8f", nd.mesh.vertex_data):
            pts.append((np.array([v[0], v[1], v[2], 1.0], dtype=np.float64) @ wtm)[:3])
    if len(pts) >= 6:
        arr = np.vstack(pts)
        cov = np.cov(arr.T)
        vals, vecs = np.linalg.eigh(cov)
        prin = vecs[:, int(np.argmax(vals))]
        prin /= max(float(np.linalg.norm(prin)), 1e-6)
        proj = arr @ prin
        neg_pts = arr[proj <= np.quantile(proj, 0.10)]
        pos_pts = arr[proj >= np.quantile(proj, 0.90)]
        neg_rad = float(np.std(neg_pts - np.outer(neg_pts @ prin, prin), axis=0).sum())
        pos_rad = float(np.std(pos_pts - np.outer(pos_pts @ prin, prin), axis=0).sum())
        if pos_rad < neg_rad - 1e-4:
            return prin
        if neg_rad < pos_rad - 1e-4:
            return -prin
        return prin if float(proj.mean()) >= 0.0 else -prin
    return np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _correct_weapon_root_rotation(
    model_obj: mod_format.ModFile,
    wmod: mod_format.ModFile,
    w_start_idx: int,
    sock_idx: int,
    resources: dict[str, bytes],
    baseline: Baseline | None,
    *,
    baked_from_body_space: bool = False,
) -> None:
    """Align a ranged weapon using firing (-Z aim) AND wait_01 standing pose (torso/head non-clipping)."""
    def _load_ani(anim: mod_format.Animation) -> ani_format.AniFile | None:
        if not anim.anim_file:
            return None
        vp = anim.anim_file.replace("\\", "/").lower()
        raw_ani = resources.get(vp)
        if raw_ani is None and baseline is not None:
            try:
                raw_ani = baseline.read(vp)
            except Exception:
                raw_ani = None
        return ani_format.parse_ani(raw_ani) if raw_ani is not None else None

    stay_anims = [a for a in model_obj.animations if a.anim_file and a.name.lower().startswith(("atk02_stay", "atk03_stay"))]
    if not stay_anims:
        stay_anims = [a for a in model_obj.animations if a.anim_file and a.name.lower().startswith(("atk02", "atk03"))]
    stay_ani = next((ao for a in stay_anims if (ao := _load_ani(a)) is not None), None)
    if stay_ani is None:
        return

    frs = sorted(set(range(0, stay_ani.num_frames, max(1, stay_ani.num_frames // 12)))) or [0]
    sock_worlds = [_evaluate_pose_worlds(model_obj, stay_ani, fr)[sock_idx] for fr in frs]

    wait_anim = next((a for a in model_obj.animations if a.anim_file and a.name.lower() == "wait_01"), None)
    if wait_anim is None:
        wait_anim = next((a for a in model_obj.animations if a.anim_file and a.name.lower().startswith("wait")), None)
    wait_ani = _load_ani(wait_anim) if wait_anim is not None else None
    wait_sock_world = (
        _evaluate_pose_worlds(model_obj, wait_ani, 0)[sock_idx]
        if wait_ani is not None
        else np.asarray(model_obj.nodes[sock_idx].world_tm, dtype=np.float64).reshape(4, 4)
    )

    # Measure MS body height before w_start_idx to scale the torso/head non-penetration core box
    body_ys: list[float] = []
    for nd in model_obj.nodes[:w_start_idx]:
        if nd.mesh is not None and nd.bbox_min != nd.bbox_max:
            body_ys.extend([float(nd.bbox_min[1]), float(nd.bbox_max[1])])
    ms_h = max(12.0, (max(body_ys) - min(body_ys)) if body_ys else 16.5)

    # Sample weapon mesh vertices in weapon-root local space
    w_pts_list: list[np.ndarray] = []
    for wn in wmod.nodes:
        if wn.mesh is None or wn.vertex_format != mod_format.VF_POS_NORMAL_UV:
            continue
        wtm = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)
        for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
            w_pts_list.append((np.array([v[0], v[1], v[2], 1.0], dtype=np.float64) @ wtm)[:3])
    if w_pts_list:
        all_w = np.vstack(w_pts_list)
        step = max(1, len(all_w) // 64)
        v_weap = all_w[::step]
    else:
        v_weap = np.zeros((1, 3), dtype=np.float64)

    v_barrel_weap = _weapon_barrel_vector(wmod)
    up_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def _eval_rot(rot3: np.ndarray) -> tuple[float, float, float]:
        best_z = 1.0
        best_up = -1.0
        v_rot = v_barrel_weap @ rot3
        u_rot = up_local @ rot3
        for sw in sock_worlds:
            fwd = v_rot @ sw[:3, :3]
            fwd /= max(float(np.linalg.norm(fwd)), 1e-6)
            upv = u_rot @ sw[:3, :3]
            upv /= max(float(np.linalg.norm(upv)), 1e-6)
            if fwd[2] < best_z or (abs(fwd[2] - best_z) < 0.05 and upv[1] > best_up):
                best_z = float(fwd[2])
                best_up = float(upv[1])
        # Count fraction of sampled weapon vertices intersecting the torso/head core box in wait_01
        v_wait = (v_weap @ rot3) @ wait_sock_world[:3, :3] + wait_sock_world[3, :3]
        inside = (
            (np.abs(v_wait[:, 0]) < 0.18 * ms_h)
            & (v_wait[:, 1] > 0.24 * ms_h)
            & (v_wait[:, 1] < 0.90 * ms_h)
            & (np.abs(v_wait[:, 2]) < 0.17 * ms_h)
        )
        pen = float(np.mean(inside))
        return best_z, best_up, pen

    cur_z, cur_up, cur_pen = _eval_rot(np.eye(3, dtype=np.float64))
    if baked_from_body_space and cur_pen == 0.0 and cur_z <= -0.35:
        return
    if cur_z <= -0.60 and cur_pen == 0.0:
        return

    # Score forward-aiming orientations minimizing wait_01 torso penetration first, then forward -Z and +Y up
    best_r = None
    best_key = (cur_pen if cur_z <= -0.60 else 2.0, cur_z, -cur_up)
    for rc in _OCT_ROTATIONS:
        bz, bu, bp = _eval_rot(rc)
        if bz > -0.60:
            continue
        cand_key = (bp, bz, -bu)
        if cand_key < best_key:
            best_key = cand_key
            best_r = rc
    if best_r is None:
        return

    m4 = np.eye(4, dtype=np.float64)
    m4[:3, :3] = best_r
    for ni in range(w_start_idx, len(model_obj.nodes)):
        nd = model_obj.nodes[ni]
        if nd.parent == sock_idx:
            orig_local = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
            new_local = orig_local @ m4
            nd.local_tm = tuple(float(x) for x in new_local.ravel())
            nd.rotation = _quat_from_row_matrix(new_local[:3, :3])
            nd.position = tuple(float(x) for x in new_local[3, :3])
    for ni in range(w_start_idx, len(model_obj.nodes)):
        nd = model_obj.nodes[ni]
        p_world = np.asarray(model_obj.nodes[nd.parent].world_tm, dtype=np.float64).reshape(4, 4)
        loc = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
        ww = loc @ p_world
        nd.world_tm = tuple(float(x) for x in ww.ravel())
        nd.offset_tm = tuple(float(x) for x in np.linalg.inv(ww).ravel())


_PHYSICAL_ONLY_MELEE = ("heathawk", "heat_hawk", "carbon_blade", "heatrod", "defenserod", "defencerod", "heat_sabel", "heat_saber", "heatsaber", "heat_sword", "heatsword")
_SOLID_MELEE_CN_TOKENS = ("热能斧", "热能鞭", "热能剑", "实体", "格斗", "拳", "脚", "撞击", "钻", "流星锤", "大剑", "斩舰刀")
_BEAM_MELEE_CN_TOKENS = ("光束军刀", "光束剑", "光束长刀", "光束战斧", "光束薙刀", "光束镰刀", "光束矛", "光束标枪", "等离子", "高频", "高周波", "gn剑")
_DUAL_FIRE_CN_TOKENS = ("双", "二连", "2连", "4连", "5联", "导弹", "飞弹", "火神炮", "机关加农", "加农炮", "腕部飞弹", "喷射飞弹")
_DUAL_MUZZLE_FAMILIES = frozenset({"sd2_guncannon", "sd2_guntank", "sd2_guntank_mp", "sd2_ball_k", "sd2_destroy_gundam"})
_TRANSFORM_MA_FAMILIES = frozenset({
    "sd2_wing_gundam_ew", "sd2_aegis_gundam", "sd2_gundam_kyrios",
    "sd2_over_flag_graham2", "sd2_union_flag", "sd2_union_flag_custom", "sd2_over_flag",
    "sd2_aeu_enact", "sd2_aeu_enact_custom", "sd2_aeu_enact_demo",
    "sd2_union_realdo", "sd2_union_realdo_taribia", "sd2_aeu_hellion",
})


def _is_explicit_physical_melee(hw: dict | None, wb1: dict | None) -> bool:
    if hw:
        mp_l = (hw.get("model_path") or "").lower()
        lb_l = (hw.get("label") or "").lower()
        if any(tok in mp_l or tok in lb_l for tok in _PHYSICAL_ONLY_MELEE):
            return True
    wname = (wb1 or {}).get("weapon_name", "").lower()
    if any(tok in wname for tok in _SOLID_MELEE_CN_TOKENS):
        return True
    return False


def _slot_is_beam_saber(hw: dict | None, wb1: dict | None) -> bool:
    if hw:
        mp_l = (hw.get("model_path") or "").lower()
        lb_l = (hw.get("label") or "").lower()
        if any(tok in mp_l or tok in lb_l for tok in _PHYSICAL_ONLY_MELEE):
            return False
    wname = (wb1 or {}).get("weapon_name", "").lower()
    s288 = ((wb1 or {}).get("s288") or "").lower()
    if any(tok in wname for tok in _SOLID_MELEE_CN_TOKENS):
        return False
    if any(tok in wname for tok in _BEAM_MELEE_CN_TOKENS) or s288 == "sdrs/sd2s_h_sb.zsd":
        return True
    if not hw:
        return False
    return any(tok in mp_l or tok in lb_l for tok in (
        "saber", "sabre", "sabel", "bemsaber", "beamsaber", "beam_sword", "beamsword",
        "beam_scythe", "beamscythe", "beamaxe", "naginata", "javelin", "plasma", "sonic", "gn_sword",
        "사벨", "세이버", "자벨린", "토마호크",
    ))


def _slot_is_dual_muzzle(family_key: str, wb: dict | None) -> bool:
    fk = family_key.lower()
    if fk in _DUAL_MUZZLE_FAMILIES:
        return True
    wname = (wb or {}).get("weapon_name", "")
    return any(tok in wname for tok in _DUAL_FIRE_CN_TOKENS)


def _strip_duplicate_baked_body_meshes(
    model_obj: mod_format.ModFile,
    mat_names: list[str],
    form: dict,
    node_prefix: str = "sd2_mesh_",
) -> tuple[bool, bool]:
    """Hide baked weapon meshes duplicated by held_weapons; detect baked shields."""
    held = form.get("held_weapons", [])
    has_ext_melee = any(hw.get("role") == "melee" for hw in held)
    has_ext_ranged = any(hw.get("role") == "ranged" for hw in held)
    has_ext_weapon = has_ext_melee or has_ext_ranged

    baked_shield = False
    _BAKED_WEAP_MAT_TOKENS = (
        "beamscythe", "schwert gewehr", "unicorn_gundam_beam_saber",
        "astray_redframe_gerbera", "gn_sword/", "astraeaf_gn_sword", "astraea_gn_sword",
    )
    _BAKED_WEAP_BONES = (
        "dummy_weapon", "dummy_rifle", "dummy_saber", "bone_weapon", "dummy_smoothbore_gun",
    )
    _BAKED_SHIELD_BONES = ("bone_shield", "dummy_shield", "bone_jesta_shield", "bone_shield_04_l")

    for nd in model_obj.nodes:
        if nd.mesh is None or not nd.name.lower().startswith(node_prefix):
            continue
        pnm = model_obj.nodes[nd.parent].name.lower() if 0 <= nd.parent < len(model_obj.nodes) else ""
        used_mats = [mat_names[g.material].lower() for g in nd.mesh.groups if g.face_count > 0 and g.material < len(mat_names)]
        if any(b in pnm for b in _BAKED_SHIELD_BONES) or any("/shield" in mn or "_shield" in mn for mn in used_mats):
            baked_shield = True
        if not has_ext_weapon:
            continue
        on_weap_bone = any(b in pnm for b in _BAKED_WEAP_BONES)
        is_weap_mat = any(tok in mn for mn in used_mats for tok in _BAKED_WEAP_MAT_TOKENS)
        if on_weap_bone or is_weap_mat:
            nd.kind = mod_format.NODE_DUMMY
            nd.vertex_format = mod_format.VF_NONE
            nd.mesh = None
            nd.bbox_min, nd.bbox_max = mod_format.EMPTY_BBOX
            nd.flags = 0
    return baked_shield, has_ext_weapon


def _normalize_weapon_scale(
    role_tag: str,
    mp: str,
    pts_raw: np.ndarray,
    unit_scale: float,
    body_h: float,
    is_beam_saber: bool,
) -> float:
    """Keep held weapons & shields within believable MS-to-weapon proportions regardless of NPC donor scale."""
    raw_ext = max(0.25, float(np.ptp(pts_raw, axis=0).max()) * unit_scale)
    ref_h = max(14.5, min(18.5, body_h))
    ml = mp.lower()
    if role_tag == "shield":
        lo, hi = 0.42 * ref_h, 0.78 * ref_h
    elif role_tag in ("melee", "melee_dual"):
        if is_beam_saber and raw_ext < 0.36 * ref_h:
            lo, hi = 0.16 * ref_h, 0.30 * ref_h
        else:
            lo, hi = 0.44 * ref_h, 0.90 * ref_h
    else:
        is_heavy = any(k in ml for k in ("bazooka", "cannon", "launcher", "sniper", "mega", "gatling", "smoothbore", "buster", "sub_"))
        lo, hi = (0.48 * ref_h, 0.76 * ref_h) if is_heavy else (0.36 * ref_h, 0.62 * ref_h)
    if lo <= raw_ext <= hi:
        return unit_scale
    target_ext = lo if raw_ext < lo else hi
    return float(unit_scale * np.clip(target_ext / raw_ext, 0.45, 1.85))


def _correct_melee_root_rotation(
    model_obj: mod_format.ModFile,
    wmod: mod_format.ModFile,
    w_start_idx: int,
    sock_idx: int,
) -> tuple[int, np.ndarray]:
    """Ensure melee weapon blade points along +X of grip socket and return (emitter_node_idx, blade_dir_in_sock)."""
    # Measure blade tip / Dummy_Point_01 in weapon-root (socket) local coordinates
    emitter_rel_idx = None
    tip_vec = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for oi, wn in enumerate(wmod.nodes):
        if wn.name.lower() in ("dummy_point_01", "dummy_ponit_01", "dummy001"):
            emitter_rel_idx = oi
            pos = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)[3, :3]
            if float(np.linalg.norm(pos)) > 0.05:
                tip_vec = pos
            break
    if emitter_rel_idx is None:
        pts: list[np.ndarray] = []
        for wn in wmod.nodes:
            if wn.mesh is None or wn.vertex_format != mod_format.VF_POS_NORMAL_UV:
                continue
            wtm = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)
            for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
                pts.append((np.array([v[0], v[1], v[2], 1.0], dtype=np.float64) @ wtm)[:3])
        if pts:
            arr = np.vstack(pts)
            abs_q = np.max(np.abs(arr), axis=0)
            ax = int(np.argmax(abs_q))
            pos_ext = float(arr[:, ax].max())
            neg_ext = float(-arr[:, ax].min())
            sgn = 1.0 if pos_ext >= neg_ext else -1.0
            tip_vec = np.zeros(3, dtype=np.float64)
            tip_vec[ax] = sgn * max(pos_ext, neg_ext)

    # Rotate blade onto +X on standard sockets, or +Y on 1st-gen BipR03 stock_rig sockets (+Y = -Z forward)
    sock_w = np.asarray(model_obj.nodes[sock_idx].world_tm, dtype=np.float64).reshape(4, 4)
    is_stock_bipr03 = (sock_w[0, 1] < -0.75 and sock_w[1, 2] < -0.75)
    if is_stock_bipr03:
        ax_m = int(np.argmax(np.abs(tip_vec)))
        m4 = None
        if ax_m == 0:
            sgn = 1.0 if tip_vec[0] >= 0.0 else -1.0
            m4 = np.array([
                [0.0, sgn, 0.0, 0.0],
                [-sgn, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
        elif ax_m == 1 and tip_vec[1] < 0.0:
            m4 = np.diag([1.0, -1.0, -1.0, 1.0])
        if m4 is not None:
            for ni in range(w_start_idx, len(model_obj.nodes)):
                nd = model_obj.nodes[ni]
                if nd.parent == sock_idx:
                    orig_local = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
                    new_local = orig_local @ m4
                    nd.local_tm = tuple(float(x) for x in new_local.ravel())
                    nd.rotation = _quat_from_row_matrix(new_local[:3, :3])
                    nd.position = tuple(float(x) for x in new_local[3, :3])
            for ni in range(w_start_idx, len(model_obj.nodes)):
                nd = model_obj.nodes[ni]
                p_world = np.asarray(model_obj.nodes[nd.parent].world_tm, dtype=np.float64).reshape(4, 4)
                loc = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
                ww = loc @ p_world
                nd.world_tm = tuple(float(x) for x in ww.ravel())
                nd.offset_tm = tuple(float(x) for x in np.linalg.inv(ww).ravel())
            tip_vec = tip_vec @ m4[:3, :3]
    elif tip_vec[0] < -abs(tip_vec[1]) and tip_vec[0] < -abs(tip_vec[2]):
        m4 = np.diag([-1.0, 1.0, -1.0, 1.0])
        for ni in range(w_start_idx, len(model_obj.nodes)):
            nd = model_obj.nodes[ni]
            if nd.parent == sock_idx:
                orig_local = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
                new_local = orig_local @ m4
                nd.local_tm = tuple(float(x) for x in new_local.ravel())
                nd.rotation = _quat_from_row_matrix(new_local[:3, :3])
                nd.position = tuple(float(x) for x in new_local[3, :3])
        for ni in range(w_start_idx, len(model_obj.nodes)):
            nd = model_obj.nodes[ni]
            p_world = np.asarray(model_obj.nodes[nd.parent].world_tm, dtype=np.float64).reshape(4, 4)
            loc = np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
            ww = loc @ p_world
            nd.world_tm = tuple(float(x) for x in ww.ravel())
            nd.offset_tm = tuple(float(x) for x in np.linalg.inv(ww).ravel())
        tip_vec = tip_vec * np.array([-1.0, 1.0, -1.0], dtype=np.float64)

    nrm = float(np.linalg.norm(tip_vec))
    blade_dir = (tip_vec / nrm) if nrm > 1e-4 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    emitter_node_idx = (w_start_idx + emitter_rel_idx) if emitter_rel_idx is not None else sock_idx
    return emitter_node_idx, blade_dir


def _attach_beam_sword_dummy(
    model_obj: mod_format.ModFile,
    dummy_name: str,
    emitter_node_idx: int,
    sock_idx: int,
    blade_dir_sock: np.ndarray,
    *,
    parent_idx: int | None = None,
    tip_offset_sock: np.ndarray | None = None,
) -> bool:
    """Create a blade-axis aligned dummy (+Y == blade_dir_sock) parented to parent_idx (e.g. m0 NODE_MESH)."""
    # Rename any stale inherited dummy with the same name so only the m0-parented dummy uses this name
    for ni, nd in enumerate(model_obj.nodes):
        if nd.name.casefold() == dummy_name.casefold():
            nd.name = f"_stale_{nd.name}_{ni}"
    r1 = blade_dir_sock / max(float(np.linalg.norm(blade_dir_sock)), 1e-6)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(r1[2]) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    r0 = np.cross(r1, ref)
    r0 /= max(float(np.linalg.norm(r0)), 1e-6)
    r2 = np.cross(r0, r1)
    r_rel = np.vstack([r0, r1, r2])

    m_sock = np.asarray(model_obj.nodes[sock_idx].world_tm, dtype=np.float64).reshape(4, 4)
    m_emit = np.asarray(model_obj.nodes[emitter_node_idx].world_tm, dtype=np.float64).reshape(4, 4)
    blade_world = r1 @ m_sock[:3, :3]
    blade_world /= max(float(np.linalg.norm(blade_world)), 1e-6)
    if emitter_node_idx != sock_idx:
        raw_d = float((m_emit[3, :3] - m_sock[3, :3]) @ blade_world)
    elif tip_offset_sock is not None:
        raw_d = float(np.linalg.norm(tip_offset_sock))
    else:
        raw_d = 1.5
    collar_d = float(np.clip(raw_d if raw_d > 0.2 else 1.5, 1.0, 2.1))
    m_world = np.eye(4, dtype=np.float64)
    m_world[:3, :3] = r_rel @ m_sock[:3, :3]
    m_world[3, :3] = m_sock[3, :3] + blade_world * collar_d

    target_parent = parent_idx if parent_idx is not None else emitter_node_idx
    m_parent = np.asarray(model_obj.nodes[target_parent].world_tm, dtype=np.float64).reshape(4, 4)
    m_loc = m_world @ np.linalg.inv(m_parent)
    u_l, _, vt_l = np.linalg.svd(m_loc[:3, :3])
    r_loc = u_l @ vt_l
    if np.linalg.det(r_loc) < 0:
        r_loc[:, -1] *= -1.0
    m_loc[:3, :3] = r_loc

    idx = len(model_obj.nodes)
    model_obj.nodes.append(mod_format.Node(
        name=dummy_name,
        kind=mod_format.NODE_DUMMY,
        index=idx,
        parent=target_parent,
        local_tm=tuple(float(x) for x in m_loc.ravel()),
        rotation=_quat_from_row_matrix(r_loc),
        position=tuple(float(x) for x in m_loc[3, :3]),
        world_tm=tuple(float(x) for x in m_world.ravel()),
        offset_tm=tuple(float(x) for x in np.linalg.inv(m_world).ravel()),
    ))
    return True


def _extract_stock_gs_melee_emitters(stock_mod: mod_format.ModFile | None) -> list[tuple[str, str, tuple[float, float, float]]]:
    """Extract non-booster Global_Script beam/blade emitters `(dummy_name, zfx_vpath, (sx, sy, sz))` from stock_mod."""
    if stock_mod is None:
        return []
    gs = next((a for a in stock_mod.animations if a.name.lower() == "global_script"), None)
    if gs is None or gs.events is None or not gs.events.frames:
        return []
    res = [rb.decode("utf-16-le", "ignore").split("\0", 1)[0].replace("\\", "/").lower() for _, rb in gs.events.resources]
    scales: dict[int, tuple[float, float, float]] = {}
    out: list[tuple[str, str, tuple[float, float, float]]] = []
    for _fr, evs in gs.events.frames:
        for ev in evs:
            if len(ev) != 172:
                continue
            w0, cmd = struct.unpack_from("<ii", ev, 0)
            if cmd == 10:
                sx, sy, sz = struct.unpack_from("<fff", ev, 8)
                scales[w0] = (max(0.004, float(sx)), max(0.004, float(sy)), max(0.004, float(sz)))
            elif cmd == 6:
                ridx = int(round(struct.unpack_from("<f", ev, 8)[0]))
                dname = ev[44:172].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
                dl = dname.lower()
                if not dname or any(b in dl for b in ("boost", "fboost", "wing", "steam", "smoke", "aura", "body", "boomerang")):
                    continue
                if 0 <= ridx < len(res) and res[ridx].endswith(".zfx"):
                    base_sc = scales.get(ridx, (0.12, 0.12, 0.12))
                    donor_nd = next((n for n in stock_mod.nodes if n.name.casefold() == dname.casefold()), None)
                    if donor_nd is not None:
                        wt = np.asarray(donor_nd.world_tm, dtype=np.float64).reshape(4, 4)
                        nsc = tuple(max(0.05, float(np.linalg.norm(wt[ax, :3]))) for ax in range(3))
                        eff_sc = (
                            max(0.004, float(base_sc[0] * nsc[0])),
                            max(0.004, float(base_sc[1] * nsc[1])),
                            max(0.004, float(base_sc[2] * nsc[2])),
                        )
                    else:
                        eff_sc = base_sc
                    out.append((dname, res[ridx], eff_sc))
    return out


def _attach_unit_equipment(
    model_obj: mod_format.ModFile,
    form: dict,
    index: AssetIndex,
    resources: dict[str, bytes],
    scale: float,
    weapon_bindings: dict[int, dict],
    *,
    baseline: Baseline | None = None,
    stock_raw: bytes | None = None,
    stock_mod: mod_format.ModFile | None = None,
    theme_color: str = "pink",
    overlay: dict[str, bytes] | None = None,
    target_body_h: float = 16.0,
    has_baked_shield: bool = False,
    family_key: str = "",
) -> dict:
    """Attach shield, melee weapon(s), ranged weapon(s), and weapon dummies for single-weapon slot switching."""
    node_by_low = {n.name.lower(): (i, n.name) for i, n in enumerate(model_obj.nodes)}
    prefix = form["short_prefix"]
    existing_mesh_names = {n.name for n in model_obj.nodes}
    is_transformed_ma = (not form.get("is_root", True)) and (family_key.lower() in _TRANSFORM_MA_FAMILIES)
    wb1 = weapon_bindings.get(1)
    wb2 = weapon_bindings.get(2)
    wb3 = weapon_bindings.get(3)

    def _pick_arm_socket(candidates: list[str], *, want: str) -> str | None:
        for c in candidates:
            if not c or c.lower() not in node_by_low:
                continue
            idx, nm = node_by_low[c.lower()]
            chain = _ancestor_names(model_obj, idx)
            if _is_stowage_chain(chain):
                continue
            if want == "right" and _is_right_arm_chain(chain):
                return nm
            if want == "left" and _is_left_arm_chain(chain):
                return nm
            if want == "shield" and (_is_left_arm_chain(chain) or _is_right_arm_chain(chain)):
                return nm
        return None

    shields: list[tuple[dict, str]] = []
    melee_right: list[dict] = []
    melee_left: list[dict] = []
    ranged_right: list[dict] = []
    ranged_left: list[dict] = []
    seen_hw_paths: dict[str, set[str]] = defaultdict(set)

    for hw in ([] if is_transformed_ma else form.get("held_weapons", [])):
        mp = hw.get("model_path")
        if not mp or not index.resolve(mp):
            continue
        if sha256(index.read(mp)).hexdigest() == DUMMY_CUBE_SHA256:
            continue
        mp_l = mp.replace("/", "\\").lower()
        role = hw.get("role") or "melee"
        sp_sock = hw.get("spawn_socket") or hw.get("socket") or ""
        hd_sock = hw.get("hand_socket") or ""
        if role == "shield":
            if has_baked_shield or mp_l in seen_hw_paths["shield"]:
                continue
            sock_cands = ([sp_sock] if sp_sock.lower() not in RIGHT_HAND_SOCKETS else []) + list(SHIELD_FALLBACK_SOCKETS)
            target_sock = _pick_arm_socket(sock_cands, want="shield")
            if target_sock:
                shields.append((hw, target_sock))
                seen_hw_paths["shield"].add(mp_l)
        elif role == "accessory":
            # Skip non-held belts/grenades/pouches that would float near joints without bone animations.
            continue
        elif role == "melee":
            stem_l = Path(mp).stem.lower()
            if any(non_w in stem_l for non_w in ("tail_unit", "tank_l", "tank_r", "propellant")):
                continue
            # Prefer right-hand arm socket for primary melee even when SD2 labels hand_socket as stowed Dummy_Saber_*
            right_cands = [
                s for s in (sp_sock, hd_sock)
                if s and s.lower() in RIGHT_HAND_SOCKETS
            ] + list(RIGHT_HAND_FALLBACK_SOCKETS)
            target_sock = _pick_arm_socket(right_cands, want="right")
            if target_sock is None:
                target_sock = _pick_arm_socket(list(LEFT_HAND_FALLBACK_SOCKETS), want="left")
            if target_sock and mp_l not in seen_hw_paths["melee_right"]:
                melee_right.append({**hw, "_target_sock": target_sock})
                seen_hw_paths["melee_right"].add(mp_l)
        else:
            # Skip Rock / sub-prop models that do not match actual held rifle/bazooka slots
            if Path(mp).stem.lower() == "rock":
                continue
            eff_sp = sp_sock.lower()
            eff_hd = hd_sock.lower()
            if eff_sp in LEFT_HAND_SOCKETS or eff_hd in LEFT_HAND_SOCKETS:
                left_cands = [s for s in (sp_sock, hd_sock) if s.lower() in LEFT_HAND_SOCKETS] + list(LEFT_HAND_FALLBACK_SOCKETS)
                target_sock = _pick_arm_socket(left_cands, want="left")
                if target_sock and mp_l not in seen_hw_paths["ranged_left"]:
                    ranged_left.append({**hw, "_target_sock": target_sock})
                    seen_hw_paths["ranged_left"].add(mp_l)
                continue
            right_cands = [s for s in (sp_sock, hd_sock) if s and s.lower() not in LEFT_HAND_SOCKETS] + list(RIGHT_HAND_FALLBACK_SOCKETS)
            target_sock = _pick_arm_socket(right_cands, want="right")
            if target_sock and mp_l not in seen_hw_paths["ranged_right"]:
                ranged_right.append({**hw, "_target_sock": target_sock})
                seen_hw_paths["ranged_right"].add(mp_l)

    if melee_right and _slot_is_beam_saber(None, wb1):
        melee_right.sort(key=lambda hw: (
            0 if any(t in (hw.get("model_path") or "").lower() for t in ("saber", "sabre", "sabel")) else 1,
            1 if Path(hw.get("model_path") or "").stem.lower().endswith(("_l", "saber_l", "sabel_l")) else 0,
        ))
    # Synthesize a GM saber hilt when a beam-saber MS lacks an external melee model in held_weapons
    if not is_transformed_ma and not melee_right and not melee_left and _slot_is_beam_saber(None, wb1):
        for hilt_fallback in (r"Models\Character\PC\GM\Weapon\Saber.model", r"Models\Character\PC\RX-78-2\Weapon\Saber_01.model"):
            if index.resolve(hilt_fallback):
                ts = _pick_arm_socket(list(RIGHT_HAND_FALLBACK_SOCKETS), want="right")
                if ts:
                    melee_right.append({"model_path": hilt_fallback, "role": "melee", "label": "beam_saber", "_target_sock": ts})
                    break

    selected_jobs: list[tuple[str, dict, str]] = []
    if shields:
        left_sh = [(hw, s) for hw, s in shields if _is_left_arm_chain(_ancestor_names(model_obj, node_by_low[s.lower()][0]))]
        sh_hw, sh_sock = left_sh[0] if left_sh else shields[0]
        selected_jobs.append(("shield", sh_hw, sh_sock))

    primary_melee_hw: dict | None = melee_right[0] if melee_right else (melee_left[0] if melee_left else None)
    if melee_right:
        selected_jobs.append(("melee", melee_right[0], melee_right[0]["_target_sock"]))
    elif melee_left:
        selected_jobs.append(("melee", melee_left[0], melee_left[0]["_target_sock"]))

    s_disp = [
        stock_raw[0x326 + s * 300: 0x326 + (s + 1) * 300].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
        for s in range(4)
    ] if stock_raw is not None else ["", "", "", ""]
    use_ranged2 = (
        wb3 is not None
        and wb3.get("range_type", 1) >= 2
        and bool(s_disp[2])
        and s_disp[2] != s_disp[1]
        and s_disp[2] != s_disp[0]
    )
    if ranged_right:
        selected_jobs.append(("ranged", ranged_right[0], ranged_right[0]["_target_sock"]))
        if len(ranged_right) >= 2 and use_ranged2:
            selected_jobs.append(("ranged2", ranged_right[1], ranged_right[1]["_target_sock"]))
    elif ranged_left:
        selected_jobs.append(("ranged", ranged_left[0], ranged_left[0]["_target_sock"]))

    group_short_tag = {"shield": "s", "melee": "m", "melee_dual": "d", "ranged": "r", "ranged2": "b"}
    equip_meshes: dict[str, list[str]] = {k: [] for k in group_short_tag}
    ranged_muzzle_nodes: list[str] = []
    saber_dummy: str | None = None
    stock_gs_melee = _extract_stock_gs_melee_emitters(stock_mod)
    has_beam_saber = (
        (not is_transformed_ma)
        and (not _is_explicit_physical_melee(primary_melee_hw, wb1))
        and (_slot_is_beam_saber(primary_melee_hw, wb1) or bool(stock_gs_melee))
    )
    role_counter: Counter[str] = Counter()
    primary_melee_mesh_idx: int | None = None
    primary_melee_emitter_idx: int | None = None
    primary_melee_sock_idx: int | None = None
    primary_melee_blade_dir: np.ndarray | None = None
    primary_melee_tip_offset: np.ndarray | None = None
    primary_melee_has_3d_blade = False

    def _transform_wmod_meshes(wm: mod_format.ModFile, xform_world_or_shift: np.ndarray, *, is_shift: bool = False) -> None:
        for wn in wm.nodes:
            if wn.mesh is None or wn.vertex_format != mod_format.VF_POS_NORMAL_UV or wn.mesh.bones:
                continue
            wtm = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)
            if is_shift:
                w_inv3 = np.linalg.inv(wtm[:3, :3])
                local_shift = xform_world_or_shift @ w_inv3
                pts_l: list[tuple[float, float, float]] = []
                verts_b = bytearray()
                for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
                    px, py, pz = float(v[0] + local_shift[0]), float(v[1] + local_shift[1]), float(v[2] + local_shift[2])
                    pts_l.append((px, py, pz))
                    verts_b.extend(struct.pack("<8f", px, py, pz, v[3], v[4], v[5], v[6], v[7]))
                arr_l = np.asarray(pts_l, dtype=np.float32)
                wn.mesh = replace(wn.mesh, vertex_data=bytes(verts_b))
                wn.bbox_min = tuple(float(x) for x in arr_l.min(axis=0))
                wn.bbox_max = tuple(float(x) for x in arr_l.max(axis=0))
            else:
                rel = wtm @ xform_world_or_shift
                rev = np.linalg.det(rel[:3, :3]) < 0
                pts_l = []
                verts_b = bytearray()
                for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
                    pos = _point_row(v[:3], rel)
                    nrm = _direction_row(v[3:6], rel)
                    pts_l.append((float(pos[0]), float(pos[1]), float(pos[2])))
                    verts_b.extend(struct.pack("<8f", pos[0], pos[1], pos[2], nrm[0], nrm[1], nrm[2], v[6], v[7]))
                idx_b = wn.mesh.index_data
                if rev:
                    rev_b = bytearray()
                    for a, b, c in struct.iter_unpack("<3H", idx_b):
                        rev_b.extend(struct.pack("<3H", a, c, b))
                    idx_b = bytes(rev_b)
                arr_l = np.asarray(pts_l, dtype=np.float32)
                wn.mesh = replace(wn.mesh, vertex_data=bytes(verts_b), index_data=idx_b)
                wn.bbox_min = tuple(float(x) for x in arr_l.min(axis=0))
                wn.bbox_max = tuple(float(x) for x in arr_l.max(axis=0))
                wn.local_tm = mod_format.IDENTITY
                wn.world_tm = mod_format.IDENTITY
                wn.offset_tm = mod_format.IDENTITY
                wn.rotation = (0.0, 0.0, 0.0, 1.0)
                wn.position = (0.0, 0.0, 0.0)
        new_worlds: list[np.ndarray] = []
        for wi_n, wn in enumerate(wm.nodes):
            p_world = np.eye(4, dtype=np.float64) if wn.parent < 0 else new_worlds[wn.parent]
            if wn.mesh is not None and not is_shift:
                ww = p_world.copy()
                wn.local_tm = mod_format.IDENTITY
                wn.rotation = (0.0, 0.0, 0.0, 1.0)
                wn.position = (0.0, 0.0, 0.0)
            else:
                wtm = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)
                pos_n = float(np.linalg.norm(wtm[3, :3]))
                if is_shift:
                    ww = wtm.copy()
                    if pos_n > 2.5:
                        ww[3, :3] = ww[3, :3] + xform_world_or_shift
                else:
                    ww = (wtm @ xform_world_or_shift) if pos_n > 2.5 else wtm.copy()
                loc = ww if wn.parent < 0 else (ww @ np.linalg.inv(p_world))
                u_l, _, vt_l = np.linalg.svd(loc[:3, :3])
                r_l = u_l @ vt_l
                if np.linalg.det(r_l) < 0:
                    r_l[:, -1] *= -1.0
                loc[:3, :3] = r_l
                wn.local_tm = tuple(float(x) for x in loc.ravel())
                wn.rotation = _quat_from_row_matrix(r_l)
                wn.position = tuple(float(x) for x in loc[3, :3])
            wn.world_tm = tuple(float(x) for x in ww.ravel())
            wn.offset_tm = tuple(float(x) for x in np.linalg.inv(ww).ravel())
            new_worlds.append(ww)

    for wi, (role_tag, hw, target_sock) in enumerate(selected_jobs):
        mp = hw["model_path"]
        try:
            raw_wm = index.read(mp)
            parsed_wmesh = parse_mesh(raw_wm)
            pts_raw = np.asarray(parsed_wmesh.positions) @ AXIS
            is_unweighted = (parse_model_skeleton(raw_wm) is None or parsed_wmesh.weights is None)
            w_scale = _normalize_weapon_scale(role_tag, mp, pts_raw, scale, target_body_h, has_beam_saber)
            wmanifest, wres = compile_weapon_model(
                index, mp, f"{prefix}w{wi}", w_scale,
                native_material_colours=True, allow_mesh_diffuse=True, toon_enhance=True, role_tag=role_tag,
            )
            wmod = mod_format.parse(wres[wmanifest["native_model"]])
            for k, v in wres.items():
                if k.endswith(".txr"):
                    resources[k] = v
            _apply_uniform_armor_specular(wmod, 0)

            if role_tag == "melee":
                ext_scaled = float(np.ptp(pts_raw, axis=0).max()) * w_scale
                if ext_scaled > 0.44 * max(target_body_h, 14.5) and any(
                    "blade" in mn.lower() and "hold" not in mn.lower()
                    for mn in (parsed_wmesh.material_names or [])
                ):
                    primary_melee_has_3d_blade = True

            baked_from_body_space = False
            if is_unweighted:
                w_pts: list[np.ndarray] = []
                for wn in wmod.nodes:
                    if wn.mesh is None or wn.vertex_format != mod_format.VF_POS_NORMAL_UV:
                        continue
                    wtm = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4)
                    for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
                        w_pts.append((np.array([v[0], v[1], v[2], 1.0], dtype=np.float64) @ wtm)[:3])
                if w_pts:
                    arr_w = np.vstack(w_pts)
                    bmin_w, bmax_w = arr_w.min(axis=0), arr_w.max(axis=0)
                    dist_to_origin = float(np.linalg.norm(np.maximum(0.0, np.maximum(bmin_w, -bmax_w))))
                    if dist_to_origin > 2.5:
                        if role_tag == "shield":
                            cand_socks = [
                                target_sock, *SHIELD_FALLBACK_SOCKETS,
                                "Dummy_Shield_01", "Dummy_Shield_02",
                                "Bip001 L Forearm", "Bip001 R UpperArm", "Bip001 R Clavicle",
                                "Bip001 L Hand", "BipL02", "BipR01",
                            ]
                        else:
                            cand_socks = [target_sock, *RIGHT_HAND_FALLBACK_SOCKETS, *LEFT_HAND_FALLBACK_SOCKETS]
                        seen_cs: set[str] = set()
                        best_sock_nm: str | None = None
                        best_d_box = 1e9
                        for cs in cand_socks:
                            if not cs or cs.lower() not in node_by_low or cs.lower() in seen_cs:
                                continue
                            seen_cs.add(cs.lower())
                            cidx, cnm = node_by_low[cs.lower()]
                            spos = np.asarray(model_obj.nodes[cidx].world_tm, dtype=np.float64).reshape(4, 4)[3, :3] * (w_scale / max(scale, 1e-6))
                            d_box = float(np.linalg.norm(np.maximum(0.0, np.maximum(bmin_w - spos, spos - bmax_w))))
                            if d_box < best_d_box - 1e-4:
                                best_d_box = d_box
                                best_sock_nm = cnm
                        if best_sock_nm is not None and best_d_box <= 4.5:
                            target_sock = best_sock_nm
                            s_idx = node_by_low[target_sock.lower()][0]
                            sock_world = np.asarray(model_obj.nodes[s_idx].world_tm, dtype=np.float64).reshape(4, 4).copy()
                            sock_world[3, :3] *= (w_scale / max(scale, 1e-6))
                            sock_inv = np.linalg.inv(sock_world)
                            _transform_wmod_meshes(wmod, sock_inv, is_shift=False)
                            baked_from_body_space = True
                        else:
                            shift_vec = -0.5 * (bmin_w + bmax_w)
                            _transform_wmod_meshes(wmod, shift_vec, is_shift=True)

            w_start_idx = len(model_obj.nodes)
            attach_authored_weapon(model_obj, wmod, target_sock, f"{prefix}w{wi}_")
            sock_idx = node_by_low[target_sock.lower()][0]
            melee_rot_info: tuple[int, np.ndarray] | None = None
            if role_tag in ("ranged", "ranged2"):
                _correct_weapon_root_rotation(
                    model_obj, wmod, w_start_idx, sock_idx, resources, baseline,
                    baked_from_body_space=baked_from_body_space,
                )
                for suf in ("Dummy_Point_01", "Dummy_Ponit_01", "Dummy001"):
                    cand_muzzle = f"{prefix}w{wi}__{suf}"
                    cand_match = next(
                        (n.name for n in model_obj.nodes[w_start_idx:] if n.name.lower() == cand_muzzle.lower()),
                        None,
                    )
                    if cand_match is not None and cand_match not in ranged_muzzle_nodes:
                        ranged_muzzle_nodes.append(cand_match)
                        break
            elif role_tag == "melee":
                melee_rot_info = _correct_melee_root_rotation(model_obj, wmod, w_start_idx, sock_idx)
                # Compute hilt tip offset in socket space when Dummy_Point_01 is missing so beam emits at top of hilt
                b_dir = melee_rot_info[1]
                s_inv = np.linalg.inv(np.asarray(model_obj.nodes[sock_idx].world_tm, dtype=np.float64).reshape(4, 4))
                max_proj = 0.0
                for wn in model_obj.nodes[w_start_idx:]:
                    if wn.mesh is None or wn.vertex_format != mod_format.VF_POS_NORMAL_UV:
                        continue
                    rel = np.asarray(wn.world_tm, dtype=np.float64).reshape(4, 4) @ s_inv
                    for v in struct.iter_unpack("<8f", wn.mesh.vertex_data):
                        pt_s = _point_row(v[:3], rel)
                        max_proj = max(max_proj, float(np.dot(pt_s, b_dir)))
                if max_proj > 0.25:
                    primary_melee_tip_offset = b_dir * (max_proj * 0.88)

            # Merge ALL multi-part rigid weapon/shield meshes into ONE node (s0/m0/r0/b0/d0) so @0x326 never overflows 2 tokens
            if role_tag in group_short_tag:
                spfx = group_short_tag[role_tag]
                mesh_nodes = [
                    nd for nd in model_obj.nodes[w_start_idx:]
                    if nd.mesh is not None and nd.vertex_format == mod_format.VF_POS_NORMAL_UV and not nd.mesh.bones
                ]
                if len(mesh_nodes) > 1 and sum(nd.mesh.vertex_count for nd in mesh_nodes) <= 65535:
                    anchor_idx = next(
                        (
                            nd.index for nd in model_obj.nodes[w_start_idx:]
                            if nd.parent == sock_idx and re.match(r"^sd2[a-z0-9]+w\d+__", nd.name)
                        ),
                        sock_idx,
                    )
                    anchor_node = model_obj.nodes[anchor_idx]
                    anchor_inv = np.linalg.inv(np.asarray(anchor_node.world_tm, dtype=np.float64).reshape(4, 4))
                    m_pts: list[tuple[float, float, float]] = []
                    m_verts = bytearray()
                    m_indices = bytearray()
                    m_groups: list[mod_format.MaterialGroup] = []
                    for nd in mesh_nodes:
                        rel = np.asarray(nd.world_tm, dtype=np.float64).reshape(4, 4) @ anchor_inv
                        rev = np.linalg.det(rel[:3, :3]) < 0
                        base = len(m_pts)
                        for v in struct.iter_unpack("<8f", nd.mesh.vertex_data):
                            pos = _point_row(v[:3], rel)
                            nrm = _direction_row(v[3:6], rel)
                            m_pts.append((float(pos[0]), float(pos[1]), float(pos[2])))
                            m_verts.extend(struct.pack("<8f", pos[0], pos[1], pos[2], nrm[0], nrm[1], nrm[2], v[6], v[7]))
                        for grp in nd.mesh.groups:
                            m_groups.append(mod_format.MaterialGroup(len(m_indices) // 2 + grp.start_index, grp.face_count, grp.material))
                        for a, b, c in struct.iter_unpack("<3H", nd.mesh.index_data):
                            if rev:
                                b, c = c, b
                            m_indices.extend(struct.pack("<3H", base + a, base + b, base + c))
                        nd.kind = mod_format.NODE_DUMMY
                        nd.vertex_format = mod_format.VF_NONE
                        nd.mesh = None
                        nd.bbox_min, nd.bbox_max = mod_format.EMPTY_BBOX
                    while True:
                        cand_nm = f"{spfx}{role_counter[role_tag]}"
                        role_counter[role_tag] += 1
                        if cand_nm not in existing_mesh_names:
                            break
                    existing_mesh_names.add(cand_nm)
                    arr_pts = np.asarray(m_pts, dtype=np.float32)
                    merged_idx = len(model_obj.nodes)
                    model_obj.nodes.append(mod_format.Node(
                        name=cand_nm,
                        kind=mod_format.NODE_MESH,
                        vertex_format=mod_format.VF_POS_NORMAL_UV,
                        flags=0,
                        cubemap_color=mod_format.DEFAULT_CUBEMAP_COLOR,
                        local_tm=mod_format.IDENTITY,
                        rotation=(0.0, 0.0, 0.0, 1.0),
                        position=(0.0, 0.0, 0.0),
                        world_tm=anchor_node.world_tm,
                        offset_tm=anchor_node.offset_tm,
                        index=merged_idx,
                        parent=anchor_idx,
                        bbox_min=tuple(float(x) for x in arr_pts.min(axis=0)),
                        bbox_max=tuple(float(x) for x in arr_pts.max(axis=0)),
                        mesh=mod_format.Mesh(
                            vertex_count=len(m_pts),
                            vertex_data=bytes(m_verts),
                            index_data=bytes(m_indices),
                            groups=m_groups,
                        ),
                    ))
                    model_obj.mesh_count = None
                    equip_meshes[role_tag].append(cand_nm)
                    if role_tag == "melee" and primary_melee_mesh_idx is None:
                        primary_melee_mesh_idx = merged_idx

            spfx = group_short_tag[role_tag]
            for ni in range(w_start_idx, len(model_obj.nodes)):
                nd = model_obj.nodes[ni]
                if nd.mesh is not None and nd.name not in equip_meshes[role_tag]:
                    while True:
                        cand_nm = f"{spfx}{role_counter[role_tag]}"
                        role_counter[role_tag] += 1
                        if cand_nm not in existing_mesh_names:
                            break
                    existing_mesh_names.add(cand_nm)
                    nd.name = cand_nm
                    equip_meshes[role_tag].append(cand_nm)
                    if role_tag == "melee" and primary_melee_mesh_idx is None:
                        primary_melee_mesh_idx = ni
            if role_tag == "melee" and melee_rot_info is not None and primary_melee_emitter_idx is None:
                primary_melee_emitter_idx, primary_melee_blade_dir = melee_rot_info
                primary_melee_sock_idx = sock_idx
        except Exception as exc:
            raise ValueError(f"Cannot attach {role_tag} at {target_sock}: {mp}") from exc

    melee_att_dummy: str | None = None
    if primary_melee_mesh_idx is not None and primary_melee_emitter_idx is not None and primary_melee_sock_idx is not None and primary_melee_blade_dir is not None:
        if has_beam_saber:
            _attach_beam_sword_dummy(
                model_obj, "beam sword", primary_melee_emitter_idx, primary_melee_sock_idx, primary_melee_blade_dir,
                parent_idx=primary_melee_mesh_idx, tip_offset_sock=primary_melee_tip_offset,
            )
            saber_dummy = "beam sword"
            melee_att_dummy = "beam sword"
        else:
            _attach_beam_sword_dummy(
                model_obj, "melee_tip", primary_melee_emitter_idx, primary_melee_sock_idx, primary_melee_blade_dir,
                parent_idx=primary_melee_mesh_idx, tip_offset_sock=primary_melee_tip_offset,
            )
            melee_att_dummy = "melee_tip"
    elif has_beam_saber:
        melee_att_dummy = "beam sword"

    # Trim ultra-long ranged rifles cleanly toward grip if they pierce the floor y=0 in relaxed wait_01 hang pose
    wait_anim_ref = next((a for a in model_obj.animations if a.name.lower() == "wait_01" and a.anim_file), None)
    if wait_anim_ref is not None and (equip_meshes["ranged"] or equip_meshes["ranged2"]):
        vp_w = wait_anim_ref.anim_file.replace("\\", "/").lower()
        raw_wa = resources.get(vp_w)
        if raw_wa is None and baseline is not None and vp_w in baseline.entries:
            raw_wa = baseline.read(vp_w)
        if raw_wa is not None:
            ws_w0 = _evaluate_pose_worlds(model_obj, ani_format.parse_ani(raw_wa), 0)
            for rname in equip_meshes["ranged"] + equip_meshes["ranged2"]:
                rnd = next((n for n in model_obj.nodes if n.name == rname and n.mesh is not None and n.vertex_format == mod_format.VF_POS_NORMAL_UV), None)
                if rnd is None:
                    continue
                cur = rnd.parent
                w_prefix = None
                while 0 <= cur < len(model_obj.nodes) and re.match(r"^sd2[a-z0-9]+w\d+__", model_obj.nodes[cur].name):
                    w_prefix = model_obj.nodes[cur].name.split("__", 1)[0] + "__"
                    cur = model_obj.nodes[cur].parent
                if not (0 <= cur < len(model_obj.nodes)):
                    continue
                s_idx = cur
                arr_r = np.frombuffer(rnd.mesh.vertex_data, dtype=np.float32).reshape((-1, 8))
                pts_w = arr_r[:, :3] @ ws_w0[rnd.index][:3, :3] + ws_w0[rnd.index][3, :3]
                min_wy = float(pts_w[:, 1].min())
                hand_y = float(ws_w0[s_idx][3, 1])
                if min_wy < -0.05 and hand_y > 1.0:
                    alpha = float(np.clip((hand_y - 0.15) / (hand_y - min_wy), 0.45, 0.99))
                    s_w = np.asarray(model_obj.nodes[s_idx].world_tm, dtype=np.float64).reshape(4, 4)
                    s_w_inv = np.linalg.inv(s_w)
                    r_w = np.asarray(rnd.world_tm, dtype=np.float64).reshape(4, 4)
                    r_to_s = r_w @ s_w_inv
                    s_to_r = np.linalg.inv(r_to_s)
                    new_v = bytearray()
                    new_pts = []
                    for row in arr_r:
                        ps = _point_row(row[:3], r_to_s) * alpha
                        pr = _point_row(ps, s_to_r)
                        new_pts.append((float(pr[0]), float(pr[1]), float(pr[2])))
                        new_v.extend(struct.pack("<8f", pr[0], pr[1], pr[2], float(row[3]), float(row[4]), float(row[5]), float(row[6]), float(row[7])))
                    arr_np = np.asarray(new_pts, dtype=np.float32)
                    rnd.mesh = replace(rnd.mesh, vertex_data=bytes(new_v))
                    rnd.bbox_min = tuple(float(x) for x in arr_np.min(axis=0))
                    rnd.bbox_max = tuple(float(x) for x in arr_np.max(axis=0))
                    if w_prefix:
                        upd_worlds = {s_idx: s_w}
                        for dn in model_obj.nodes:
                            if dn.name.startswith(w_prefix) and dn.index != rnd.index:
                                orig_dw = np.asarray(dn.world_tm, dtype=np.float64).reshape(4, 4)
                                rel_s = orig_dw @ s_w_inv
                                rel_s[3, :3] *= alpha
                                new_dw = rel_s @ s_w
                                p_w = upd_worlds.get(dn.parent, np.asarray(model_obj.nodes[dn.parent].world_tm, dtype=np.float64).reshape(4, 4))
                                new_loc = new_dw @ np.linalg.inv(p_w)
                                dn.local_tm = tuple(float(x) for x in new_loc.ravel())
                                dn.rotation = _quat_from_row_matrix(new_loc[:3, :3])
                                dn.position = tuple(float(x) for x in new_loc[3, :3])
                                dn.world_tm = tuple(float(x) for x in new_dw.ravel())
                                dn.offset_tm = tuple(float(x) for x in np.linalg.inv(new_dw).ravel())
                                upd_worlds[dn.index] = new_dw

    # Alias single ranged muzzle onto stock weaponAttachment & animation cmd=6 muzzles
    ranged_primary_muzzle = ranged_muzzle_nodes[0] if ranged_muzzle_nodes else None
    stock_att_names: list[str] = []
    if stock_raw is not None:
        for slot in range(4):
            att = stock_raw[0x902 + slot * 200: 0x902 + (slot + 1) * 200].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
            for tok in att.split(";"):
                tok = tok.strip()
                if tok:
                    stock_att_names.append(tok)

    def _is_ranged_muzzle_event_name(name: str) -> bool:
        tl = name.strip().lower()
        if not tl:
            return False
        if any(
            bad in tl
            for bad in (
                "head", "booster", "boost", "sword", "saber", "sabre", "blade",
                "sld", "shield", "steam", "wing", "fing", "bip", "bone",
                "dummy", "centeraxis", "eye", "t_node", "hit", "knife", "boomerang",
            )
        ):
            return False
        return any(
            good in tl
            for good in (
                "rifle", "riple", "lifle", "gun", "bazooca", "bazooka",
                "cannon", "launcher", "launchert", "gatling", "sniper",
                "mega", "missile", "dom beam", "muzzle",
            )
        )

    if ranged_primary_muzzle is not None:
        existing_low = {n.name.casefold() for n in model_obj.nodes}
        source_aliases = {}
        if stock_raw and len(ranged_muzzle_nodes) > 1:
            for slot, node in ((1, ranged_muzzle_nodes[0]), (2, ranged_muzzle_nodes[1])):
                offset = 0x902 + 200 * slot
                for alias in mod_format.decode_wstr(stock_raw[offset:offset+200])[0].split(";"):
                    if alias.strip():
                        source_aliases.setdefault(alias.strip().casefold(), node)
        for anim in model_obj.animations:
            alow = anim.name.lower()
            if not alow.startswith("atk") or anim.events is None:
                continue
            for fr, evs in anim.events.frames:
                if fr < 0:
                    continue
                for ev in evs:
                    if len(ev) == 172 and struct.unpack_from("<i", ev, 4)[0] == 6:
                        nm = ev[44:172].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
                        if _is_ranged_muzzle_event_name(nm) and nm.casefold() not in existing_low:
                            bind_native_muzzle(model_obj, nm, source_aliases.get(nm.casefold(), ranged_primary_muzzle))
                            existing_low.add(nm.casefold())
        for tok in stock_att_names:
            if tok.casefold() not in existing_low and _is_ranged_muzzle_event_name(tok):
                bind_native_muzzle(model_obj, tok, source_aliases.get(tok.casefold(), ranged_primary_muzzle))
                existing_low.add(tok.casefold())

    # Provide a valid forward-oriented fallback muzzle dummy when a unit has no external r0 rifle mesh
    fallback_ranged_muzzle = ranged_primary_muzzle
    if fallback_ranged_muzzle is None:
        fb_sock_name = _pick_arm_socket(list(RIGHT_HAND_FALLBACK_SOCKETS), want="right") or _pick_arm_socket(list(LEFT_HAND_FALLBACK_SOCKETS), want="left")
        fb_idx = node_by_low[fb_sock_name.lower()][0] if fb_sock_name else next(
            (i for i, n in enumerate(model_obj.nodes) if n.name.casefold() in ("bip001 spine1", "bip01 spine1", "bip02")),
            0,
        )
        fb_name = "sd2_muzzle_fb"
        if fb_name.casefold() not in {n.name.casefold() for n in model_obj.nodes}:
            m_p = np.asarray(model_obj.nodes[fb_idx].world_tm, dtype=np.float64).reshape(4, 4)
            m_w = np.eye(4, dtype=np.float64)
            m_w[3, :3] = m_p[3, :3] + np.array([0.0, 0.2, -1.2], dtype=np.float64)
            m_loc = m_w @ np.linalg.inv(m_p)
            u_m, _, vt_m = np.linalg.svd(m_loc[:3, :3])
            r_loc = u_m @ vt_m
            if np.linalg.det(r_loc) < 0:
                r_loc[:, -1] *= -1.0
            m_loc[:3, :3] = r_loc
            nidx = len(model_obj.nodes)
            model_obj.nodes.append(mod_format.Node(
                name=fb_name,
                kind=mod_format.NODE_DUMMY,
                index=nidx,
                parent=fb_idx,
                local_tm=tuple(float(x) for x in m_loc.ravel()),
                rotation=_quat_from_row_matrix(r_loc),
                position=tuple(float(x) for x in m_loc[3, :3]),
                world_tm=tuple(float(x) for x in m_w.ravel()),
                offset_tm=tuple(float(x) for x in np.linalg.inv(m_w).ravel()),
            ))
        fallback_ranged_muzzle = fb_name
        if melee_att_dummy is None:
            melee_att_dummy = fb_name

    # Emit clean Global_Script (only beam saber/blade script when has_beam_saber; zero stray particle leaks)
    gs_idx = next((i for i, a in enumerate(model_obj.animations) if a.name.lower() == "global_script"), None)
    if has_beam_saber and saber_dummy is not None:
        donor_gs_zfx = stock_gs_melee[0][1] if stock_gs_melee else "fxrs/0020.zfx"
        gs_sx, gs_sy, gs_sz = stock_gs_melee[0][2] if stock_gs_melee else (0.14, 0.14, 0.14)
        if baseline is not None:
            try:
                if texture_carriers(baseline.read(donor_gs_zfx))["models"]:
                    donor_gs_zfx = "fxrs/0020.zfx"
                    gs_sx, gs_sy, gs_sz = (0.12, 0.12, 0.12)
            except Exception:
                pass
        sb_zfx = (
            remap_stock_event_zfx(donor_gs_zfx, theme_color, "Global_Script", baseline, index, overlay)
            if (baseline is not None and overlay is not None)
            else f"fxrs/sd2ev_0020_{theme_color[0]}.zfx"
        )
        res_list = [(ZFX_TYPE, sb_zfx.replace("/", "\\").encode("utf-16-le").ljust(64, b"\0")[:64])]
        ev_preload = bytearray(172)
        struct.pack_into("<11i", ev_preload, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        ev_preload[44:172] = "01C5B8EC8AECE220seraph".encode("utf-16-le").ljust(128, b"\0")[:128]
        ev_scale = bytearray(172)
        struct.pack_into("<ii3f6i", ev_scale, 0, 0, 10, float(gs_sx), float(gs_sy), float(gs_sz), 0, 0, 0, 0, 0, 0)
        ev_scale[44:172] = "beamsabre".encode("utf-16-le").ljust(128, b"\0")[:128]
        ev_spawn = bytearray(172)
        struct.pack_into("<iif8i", ev_spawn, 0, -1, 6, 0.0, 0, 0, 0, 0, 0, 0, 0, 0)
        ev_spawn[44:172] = "beam sword".encode("utf-16-le").ljust(128, b"\0")[:128]
        gs_events = mod_format.FrameEvents(resources=res_list, frames=[(-1, [bytes(ev_preload), bytes(ev_scale), bytes(ev_spawn)])])
        if gs_idx is None:
            model_obj.animations.append(mod_format.Animation(
                name="Global_Script", anim_file=None, events=gs_events, events_flag=1,
            ))
        else:
            model_obj.animations[gs_idx] = replace(model_obj.animations[gs_idx], events=gs_events, events_flag=1, end_offset=None)
    elif gs_idx is not None:
        model_obj.animations[gs_idx] = replace(model_obj.animations[gs_idx], events=None, events_flag=0, end_offset=None)

    return {
        "shield_meshes": equip_meshes["shield"],
        "melee_meshes": equip_meshes["melee"],
        "melee_dual_meshes": equip_meshes["melee_dual"],
        "ranged_meshes": equip_meshes["ranged"],
        "ranged2_meshes": equip_meshes["ranged2"],
        "stowed_saber_meshes": [],
        "has_beam_saber": has_beam_saber,
        "saber_dummy": saber_dummy,
        "melee_att_dummy": melee_att_dummy,
        "fallback_ranged_muzzle": fallback_ranged_muzzle,
        "ranged_muzzle_nodes": ranged_muzzle_nodes,
        "primary_melee_mesh_idx": primary_melee_mesh_idx,
    }


def _motion_sources(form: dict, index: AssetIndex, skeleton):
    unit_anims = [a for a in form["source_anims"] if "common_pc_01" not in a.lower()]
    # A common NPC library may precede the form's own library in the roster.
    own_stem = form["source_model_path"].rsplit(".", 1)[0].lower()
    unit_anims.sort(key=lambda path: path.rsplit(".", 1)[0].lower() != own_stem)
    common_anims = [a for a in form["source_anims"] if "common_pc_01" in a.lower()]
    if SHARED_COMMON_ANIM not in [a.lower() for a in common_anims] and index.resolve(SHARED_COMMON_ANIM) is not None:
        common_anims.append(SHARED_COMMON_ANIM)

    clips: dict[str, tuple] = {}
    clip_sources: dict[str, str] = {}
    seen_clips: set[str] = set()
    for ap in unit_anims + common_anims:
        motion = parse_motion(index.read(ap))
        for clip in motion.animations:
            cand = (clip, motion.skeletons[clip.skeleton_index])
            if clip.name.lower() not in seen_clips and _pick_fallback_bone_clip(cand, skeleton) is not None:
                clips[clip.name] = cand
                clip_sources[clip.name] = ap
                seen_clips.add(clip.name.lower())
    if not clips:
        raise ValueError(f"No compatible clips in {form['source_anims'][:1]}")

    clip_sound_map = extract_unit_clip_sounds(
        index, form["source_model_path"], unit_anims + common_anims, clip_sources=clip_sources,
    )
    state_clips = _pick_state_clips_for_unit(clips)
    return clips, state_clips, clip_sound_map


def _compile_rigged_form(
    form: dict,
    index: AssetIndex,
    stock_bytes: bytes,
    stock_mod: mod_format.ModFile,
    scale: float,
    weapon_bindings: dict[int, dict],
    *,
    baseline: Baseline | None = None,
    overlay: dict[str, bytes] | None = None,
    theme_color: str = "pink",
    stock_raw: bytes | None = None,
    family_key: str = "",
    target_body_h: float = 16.0,
) -> tuple[bytes, dict[str, bytes], str, bool, dict]:
    raw_model = index.read(form["source_model_path"])
    mesh = parse_mesh(raw_model)
    skeleton = parse_model_skeleton(raw_model)
    if skeleton is None:
        raise ValueError("Model has no skeleton")

    clips, state_clips, clip_sound_map = _motion_sources(form, index, skeleton)
    used_states = dict(state_clips)
    attack_clips = {}
    is_tread, is_hover, is_gn = _detect_audio_traits(family_key, form.get("source_sounds"))

    xml_path = form["source_model_path"] + "_data\\materials.xml"
    authored = _xml_materials(index, xml_path, use_authored_ambient=True) if index.resolve(xml_path) else {}
    _safe_resolve_materials(mesh, authored, index)
    resources: dict[str, bytes] = {}
    prefix = form["short_prefix"]
    paths, colours = _material_paths(
        mesh, index, resources, prefix, authored, bake_tint=False,
        toon_enhance=True, material_xml=xml_path if index.resolve(xml_path) else None,
    )
    binds = rest_to_native(skeleton, scale)
    clips_low = {k.lower() for k in clips}
    has_ranged_slot = any(b.get("range_type", 1) >= 2 for b in weapon_bindings.values())
    forward_ranged_clip = (
        _pick_best_forward_ranged_clip(clips, skeleton, scale)
        if (has_ranged_slot and "rangeatk_00_front" not in clips_low and "rangeatk_01_front" not in clips_low)
        else None
    )
    idle_name = state_clips["wait"]
    raw_tracks_cache: dict[str, tuple[dict[str, ani_format.BoneTrack], int]] = {}
    floor_shift_y = 0.0

    def _apply_root_floor_shift(rt_d: dict[str, ani_format.BoneTrack], dy: float) -> dict[str, ani_format.BoneTrack]:
        if dy == 0.0 or not binds:
            return rt_d
        rname = binds[next((i for i, b in enumerate(binds) if b.parent < 0), 0)].name
        if rname not in rt_d or not rt_d[rname].translation:
            return rt_d
        return {
            **rt_d,
            rname: ani_format.BoneTrack(
                translation=[(t, (x, y + dy, z)) for t, (x, y, z) in rt_d[rname].translation],
                rotation=rt_d[rname].rotation,
                scale=rt_d[rname].scale,
                interpolation=rt_d[rname].interpolation,
            ),
        }

    def _get_raw_tracks(cname: str) -> tuple[dict[str, ani_format.BoneTrack], int]:
        if cname not in raw_tracks_cache:
            c_obj, c_skel = clips[cname]
            rt, _ = _collect_tracks(c_obj, c_skel, skeleton, scale)
            rt = _apply_root_floor_shift(rt, floor_shift_y)
            last_t = max(
                (r[-1][0] for tr in rt.values() for r in (tr.translation, tr.rotation, tr.scale) if r),
                default=0.0,
            )
            nf = max(1, int(math.ceil(last_t * ani_format.FPS - 1e-6)))
            raw_tracks_cache[cname] = (rt, nf)
        return raw_tracks_cache[cname]

    wait_tracks, _ = _get_raw_tracks(idle_name)

    # Build base native carrier & strip baked duplicate weapons BEFORE measuring posed floor height, never mutating binds!
    basis = np.eye(4)
    basis[:3, :3] = AXIS * scale
    model_obj = emit_rigid_model(mesh, binds, basis, paths, [], material_colours=colours).carrier
    try:
        slots = authored_slots(model_obj, index, [(raw_model, xml_path)])
        apply_emission(model_obj, index, slots)
    except (ValueError, KeyError, FileNotFoundError):
        pass
    has_baked_shield, _ = _strip_duplicate_baked_body_meshes(model_obj, mesh.material_names, form, node_prefix="sd2_mesh_")
    _apply_uniform_armor_specular(model_obj, 0)

    is_transformed_ma = (not form.get("is_root", True)) and (family_key.lower() in _TRANSFORM_MA_FAMILIES)
    eff_scale = scale
    if binds:
        def _measure_wait0(mobj: mod_format.ModFile) -> tuple[float | None, float | None]:
            w_ani = ani_format.build_ani(binds, wait_tracks, num_frames=1)
            ws_0 = _evaluate_pose_worlds(mobj, w_ani, 0)
            b_min_list, b_max_list = [], []
            for nd in mobj.nodes:
                if nd.mesh is None or nd.vertex_format != mod_format.VF_POS_NORMAL_UV:
                    continue
                arr_v = np.frombuffer(nd.mesh.vertex_data, dtype=np.float32).reshape((-1, 8))[:, :3]
                if len(arr_v) <= 4 and float((arr_v.max(axis=0) - arr_v.min(axis=0)).max()) < 0.01:
                    continue
                w_m = ws_0[nd.index]
                wy = (arr_v @ w_m[:3, :3] + w_m[3, :3])[:, 1]
                b_min_list.append(float(wy.min()))
                b_max_list.append(float(wy.max()))
            return (min(b_min_list), max(b_max_list)) if b_min_list else (None, None)

        w0_min, w0_max = _measure_wait0(model_obj)
        band = _desired_wait0_height_band(family_key, form)
        if band is not None and w0_min is not None and w0_max is not None:
            actual_h = w0_max - w0_min
            if actual_h > 1.0 and not (band[0] <= actual_h <= band[1]):
                aim_h = (band[0] + 0.25) if actual_h < band[0] else (band[1] - 0.15)
                corr = float(np.clip(aim_h / actual_h, 0.55, 1.35))
                eff_scale = scale * corr
                scale = eff_scale
                target_body_h = aim_h
                binds = rest_to_native(skeleton, eff_scale)
                raw_tracks_cache.clear()
                wait_tracks, _ = _get_raw_tracks(idle_name)
                basis = np.eye(4)
                basis[:3, :3] = AXIS * eff_scale
                model_obj = emit_rigid_model(mesh, binds, basis, paths, [], material_colours=colours).carrier
                try:
                    slots = authored_slots(model_obj, index, [(raw_model, xml_path)])
                    apply_emission(model_obj, index, slots)
                except (ValueError, KeyError, FileNotFoundError):
                    pass
                has_baked_shield, _ = _strip_duplicate_baked_body_meshes(model_obj, mesh.material_names, form, node_prefix="sd2_mesh_")
                _apply_uniform_armor_specular(model_obj, 0)
                w0_min, w0_max = _measure_wait0(model_obj)

        if not is_transformed_ma and w0_min is not None and abs(w0_min) > 0.05:
            floor_shift_y = -w0_min
            for ck, (rt_d, nf_d) in list(raw_tracks_cache.items()):
                raw_tracks_cache[ck] = (_apply_root_floor_shift(rt_d, floor_shift_y), nf_d)
            wait_tracks = raw_tracks_cache[idle_name][0]

    def _apply_directional_move_tilt(tracks: dict[str, ani_format.BoneTrack], action_l: str) -> dict[str, ani_format.BoneTrack]:
        pitch_deg = -6.0 if "forward" in action_l else (6.0 if "back" in action_l else 0.0)
        roll_deg = -11.0 if "left" in action_l else (11.0 if "right" in action_l else 0.0)
        if not pitch_deg and not roll_deg:
            return tracks
        rname_l = binds[next((i for i, b in enumerate(binds) if b.parent < 0), 0)].name
        if rname_l not in tracks or not tracks[rname_l].rotation:
            return tracks
        rx, ry = math.radians(pitch_deg), math.radians(roll_deg)
        q_delta = np.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(rx), -math.sin(rx)],
            [0.0, math.sin(rx), math.cos(rx)],
        ]) @ np.array([
            [math.cos(ry), -math.sin(ry), 0.0],
            [math.sin(ry), math.cos(ry), 0.0],
            [0.0, 0.0, 1.0],
        ])
        new_rots = []
        for t, q in tracks[rname_l].rotation:
            qm = np.asarray(ani_format.compose((1.0, 1.0, 1.0), q, (0.0, 0.0, 0.0)), dtype=np.float64).reshape(4, 4)[:3, :3]
            new_rots.append((t, _quat_from_row_matrix(q_delta @ qm)))
        return {
            **tracks,
            rname_l: ani_format.BoneTrack(
                translation=tracks[rname_l].translation,
                rotation=new_rots,
                scale=tracks[rname_l].scale,
                interpolation=tracks[rname_l].interpolation,
            ),
        }

    use_1stgen_retarget = baseline is not None and _can_retarget(binds, family_key, is_tread)
    retarget_cache: dict[tuple[str, int], tuple[dict[str, ani_format.BoneTrack], int]] = {}

    def _get_retargeted(ref_m: mod_format.ModFile, stock_a: ani_format.AniFile, label_key: str) -> tuple[dict[str, ani_format.BoneTrack], int]:
        ck = (label_key, id(stock_a))
        if ck not in retarget_cache:
            tr_r = retarget_stock_ani_to_sd2(ref_m, stock_a, binds, wait_tracks=wait_tracks)
            retarget_cache[ck] = (tr_r, max(1, stock_a.num_frames))
        return retarget_cache[ck]

    clip_ani_blobs: dict[tuple[str, str, int | None, str], tuple[bytes, int]] = {}
    shared_plain_ani_paths: dict[tuple[str, str, int | None, str], str] = {}
    emitted_ani_keys: list[tuple[str, tuple[str, str, int | None, str]]] = []
    ani_counter = 0
    animations: list[mod_format.Animation] = []
    used_action_names: set[str] = set()
    for sa in stock_mod.animations:
        if sa.name in used_action_names:
            continue
        used_action_names.add(sa.name)
        sa_low = sa.name.lower()
        if sa.anim_file is None:
            if sa_low == "global_script":
                animations.append(replace(sa, events=None, events_flag=0, end_offset=None))
            else:
                animations.append(replace(sa, events=_retarget_events(
                    sa.events, sa.name, 1, weapon_bindings,
                    baseline=baseline, index=index, overlay=overlay, theme_color=theme_color,
                    is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
                ), end_offset=None))
            continue

        state_role = _state_role_for_action(sa_low)
        allow_single_muzzle = not _slot_is_dual_muzzle(family_key, _attack_binding(sa_low, weapon_bindings))

        direct_1stgen, src_clip_name = _action_source(
            sa.name, clips, state_clips, weapon_bindings, stock_mod,
            baseline, use_1stgen_retarget, forward_ranged_clip,
        )
        is_moving_fire = use_1stgen_retarget and sa_low.startswith(("atk02_run_", "atk03_run_", "atk04_run_"))

        stock_nf: int | None = None
        if baseline is not None:
            try:
                stock_nf = ani_format.parse_ani(baseline.read(sa.anim_file.replace("\\", "/").lower())).num_frames
            except (ValueError, KeyError, FileNotFoundError):
                if state_role != "combat":
                    raise
                stock_nf = None

        src_events_for_action = sa.events
        src_nf_for_events = stock_nf

        if direct_1stgen is not None:
            ref_m, st_a = direct_1stgen
            if state_role != "combat":
                used_states[state_role] = f"stock:{sa_low}"
            src_clip_name = f"1stgen:{sa_low}:{st_a.num_frames}"
            mode_tag = "1stgen"
            target_nf = max(1, st_a.num_frames)
            cache_key = (src_clip_name, mode_tag, target_nf, state_role)
            time_scale = 1.0
            if cache_key not in clip_ani_blobs:
                rt_1st, nf_1st = _get_retargeted(ref_m, st_a, sa_low)
                if state_role != "combat":
                    rt_1st = _clamp_pedestal_tracks(rt_1st, wait_tracks)
                if state_role == "choice":
                    rt_1st = _fit_ready_grip(form, ref_m, st_a, stock_raw, model_obj, binds, rt_1st)
                ani_obj = ani_format.build_ani(binds, rt_1st, num_frames=nf_1st)
                clip_ani_blobs[cache_key] = (ani_format.serialize_ani(ani_obj), ani_obj.num_frames)
            # If falling back from exotic stock_mod (e.g. wing boosters 13..20) onto 0209.mod boost/jump, use 0209's clean events
            if sa_low.startswith(("boost", "jump")) and ref_m is not stock_mod:
                ref_anim = next((ra for ra in ref_m.animations if ra.name.lower() == sa_low), None)
                if ref_anim is not None and ref_anim.events is not None:
                    src_events_for_action = ref_anim.events
                    src_nf_for_events = target_nf
        elif is_moving_fire:
            raw_tracks, _ = _get_raw_tracks(src_clip_name)
            dir_action = "run_left" if "left" in sa_low else ("run_right" if "right" in sa_low else ("run_backward" if "back" in sa_low else "run_forward"))
            walk_pick = pick_stock_motion_for_action(dir_action, stock_mod, baseline)
            if walk_pick is not None:
                ref_w, st_w = walk_pick
                leg_tr, leg_nf = _get_retargeted(ref_w, st_w, dir_action)
                mode_tag = f"splice:{dir_action}"
                target_nf = leg_nf
                cache_key = (src_clip_name, mode_tag, target_nf, state_role)
                upper_duration = max(
                    (keys[-1][0] for tr in raw_tracks.values() for keys in (tr.translation, tr.rotation) if keys),
                    default=0.0,
                )
                time_scale = (leg_nf - 1) / (ani_format.FPS * upper_duration) if leg_nf > 1 and upper_duration > 1e-5 else 1.0
                if cache_key not in clip_ani_blobs:
                    sp_tracks, sp_nf = splice_moving_fire_legs(raw_tracks, leg_tr, leg_nf, binds)
                    ani_obj = ani_format.build_ani(binds, sp_tracks, num_frames=sp_nf)
                    clip_ani_blobs[cache_key] = (ani_format.serialize_ani(ani_obj), ani_obj.num_frames)
            else:
                mode_tag = "raw"
                target_nf = None
                cache_key = (src_clip_name, mode_tag, target_nf, state_role)
                time_scale = 1.0
                if cache_key not in clip_ani_blobs:
                    ani_obj = ani_format.build_ani(binds, raw_tracks, num_frames=None)
                    clip_ani_blobs[cache_key] = (ani_format.serialize_ani(ani_obj), ani_obj.num_frames)
        else:
            raw_tracks, natural_nf = _get_raw_tracks(src_clip_name)
            mode_tag = "raw"
            target_nf = None
            # Special rigs have no upright counterpart. Keep the original room
            # timeline for their neutral pose and its mechanical sound cues.
            if stock_nf and (state_role == "choice" or (
                state_role == "win" and not src_clip_name.lower().startswith(("win", "victory"))
            )):
                mode_tag = "scale" if natural_nf != stock_nf else "raw"
                target_nf = stock_nf
            elif stock_nf is not None and sa_low.startswith(("change", "swap", "atk", "boost", "down", "groggy", "damage", "hit", "jump")):
                if src_clip_name == idle_name and natural_nf > stock_nf:
                    mode_tag = "slice"
                    target_nf = max(1, stock_nf)
                elif sa_low.startswith("swap") and natural_nf > 12:
                    mode_tag = "slice"
                    target_nf = max(1, min(stock_nf, 12))
                elif sa_low.startswith(("change", "swap")) and natural_nf > max(stock_nf, 30):
                    mode_tag = "scale"
                    target_nf = max(1, stock_nf)
                elif sa_low.startswith(("atk", "boost", "down", "groggy", "damage", "hit", "jump")) and natural_nf > max(stock_nf * 2, 45):
                    mode_tag = "scale"
                    target_nf = max(stock_nf, 30)

            tilt_dir = sa_low if (not use_1stgen_retarget and sa_low.startswith("run_")) else None
            if tilt_dir is not None:
                mode_tag = f"{mode_tag}:{tilt_dir}"
            cache_key = (src_clip_name, mode_tag, target_nf, state_role)
            time_scale = 1.0
            if mode_tag.startswith("scale") and target_nf is not None and natural_nf > 0:
                time_scale = target_nf / natural_nf
            if cache_key not in clip_ani_blobs:
                tracks_to_build = raw_tracks
                if state_role != "combat":
                    tracks_to_build = _clamp_pedestal_tracks(tracks_to_build, wait_tracks)
                if tilt_dir is not None:
                    tracks_to_build = _apply_directional_move_tilt(tracks_to_build, tilt_dir)
                if mode_tag.startswith("scale") and target_nf is not None and natural_nf > 0:
                    tracks_to_build = _scale_tracks(tracks_to_build, time_scale)
                ani_obj = ani_format.build_ani(binds, tracks_to_build, num_frames=target_nf)
                clip_ani_blobs[cache_key] = (ani_format.serialize_ani(ani_obj), ani_obj.num_frames)

        ani_bytes, num_frames = clip_ani_blobs[cache_key]
        if sa_low.startswith("atk"):
            attack_clips[sa.name] = src_clip_name
        events = _retarget_events(
            src_events_for_action, sa.name, num_frames, weapon_bindings,
            stock_num_frames=src_nf_for_events, baseline=baseline, index=index, overlay=overlay, theme_color=theme_color,
            is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
            allow_single_muzzle_only=allow_single_muzzle,
        )
        events = _ensure_sd2_action_audio(
            events, sa.name, num_frames, weapon_bindings,
            src_clip_name=(None if direct_1stgen is not None else src_clip_name),
            clip_sound_map=clip_sound_map, time_scale=time_scale,
            is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
            index=index, baseline=baseline, overlay=overlay,
        )
        # zoa_graphics.dll caches FrameEvents per virtual .ani path, so attacks, events, and non-combat states never alias.
        if events is not None or sa_low.startswith("atk") or state_role != "combat":
            ani_path = f"anrs/{prefix}{ani_counter:02d}.ani"
            ani_counter += 1
            resources[ani_path] = ani_bytes
            emitted_ani_keys.append((ani_path, cache_key))
        elif cache_key not in shared_plain_ani_paths:
            ani_path = f"anrs/{prefix}{ani_counter:02d}.ani"
            ani_counter += 1
            shared_plain_ani_paths[cache_key] = ani_path
            resources[ani_path] = ani_bytes
            emitted_ani_keys.append((ani_path, cache_key))
        else:
            ani_path = shared_plain_ani_paths[cache_key]
        animations.append(mod_format.Animation(
            name=sa.name,
            anim_file=ani_path.replace("/", "\\"),
            events=events,
            events_flag=int(events is not None),
        ))

    model_obj.animations = list(animations)
    mod_bytes = mod_format.serialize(model_obj)

    # Bind 1st-gen upper/lower split motion blend roots when canonical hierarchy exists
    has_blend_roots = False
    parsed = mod_format.parse(mod_bytes)
    nnames = {n.name: i for i, n in enumerate(parsed.nodes)}
    if (
        {PELVIS, SPINE, *THIGHS} <= nnames.keys()
        and not ({LOWER_ROOT, "Bipcore", "Bip03A"} & nnames.keys())
        and all(parsed.nodes[nnames[nm]].parent == nnames[PELVIS] for nm in (SPINE, *THIGHS))
    ):
        try:
            mod_bytes, role_map = bind_roots(mod_bytes)
            bound_by_key: dict[tuple[str, str, int | None, str], bytes] = {}
            for ap, ck in emitted_ani_keys:
                if ck not in bound_by_key:
                    bound_by_key[ck] = bind_ani(resources[ap], role_map)
                resources[ap] = bound_by_key[ck]
            has_blend_roots = True
        except ValueError:
            pass
    elif {"Bipcore", "Bip03A", "Bip03"} <= nnames.keys():
        has_blend_roots = True

    model_obj = mod_format.parse(mod_bytes)
    equip_layout = _attach_unit_equipment(
        model_obj, form, index, resources, scale, weapon_bindings,
        baseline=baseline, stock_raw=stock_raw, stock_mod=stock_mod, theme_color=theme_color, overlay=overlay,
        target_body_h=target_body_h, has_baked_shield=has_baked_shield, family_key=family_key,
    )
    has_bs = bool(equip_layout.get("has_beam_saber"))
    req_nodes = _referenced_event_nodes(model_obj.animations, include_saber_nodes=has_bs)
    if stock_raw is not None:
        for slot in range(4):
            att = stock_raw[0x902 + slot * 200: 0x902 + (slot + 1) * 200].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
            for tok in att.split(";"):
                ts = tok.strip()
                tl = ts.lower()
                if not has_bs and ("sword" in tl or "saber" in tl or "sabre" in tl):
                    continue
                if ts:
                    req_nodes.add(ts)
    _ensure_event_dummy_nodes(model_obj, req_nodes, melee_mesh_idx=equip_layout.get("primary_melee_mesh_idx"))
    _apply_cel_armor_lighting(model_obj, 0)
    _add_cartoon_outline_hull(model_obj, prefix, resources)
    final_mod = _finalize_mod_bytes(model_obj)
    equip_layout["effective_scale"] = eff_scale
    equip_layout["state_clips"] = used_states
    equip_layout["attack_clips"] = attack_clips
    equip_layout["unresolved_sound_cues"] = {
        clip: [path for t, path in cues if t is None]
        for clip, cues in clip_sound_map.items() if any(t is None for t, _ in cues)
    }
    equip_layout["audio_event_actions"] = model_audio_events.inspect_mod_sound_events(mod_format.parse(final_mod))
    return final_mod, resources, "rigged", has_blend_roots, equip_layout


def _connected_triangle_islands(tris: list[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
    """Partition triangles into vertex-connected islands so moving limbs never stretch triangles."""
    if not tris:
        return []
    vert_to_tris: dict[int, list[int]] = defaultdict(list)
    for ti, (a, b, c) in enumerate(tris):
        vert_to_tris[a].append(ti)
        vert_to_tris[b].append(ti)
        vert_to_tris[c].append(ti)
    seen = [False] * len(tris)
    islands: list[list[tuple[int, int, int]]] = []
    for start in range(len(tris)):
        if seen[start]:
            continue
        q = deque([start])
        seen[start] = True
        comp: list[tuple[int, int, int]] = []
        while q:
            cur = q.popleft()
            tri = tris[cur]
            comp.append(tri)
            for v in tri:
                for nxt in vert_to_tris[v]:
                    if not seen[nxt]:
                        seen[nxt] = True
                        q.append(nxt)
        islands.append(comp)
    return islands


def _classify_anatomical_bone(mat_name: str, island_xs: np.ndarray, carrier_names: dict[str, int]) -> int:
    """Map an unrigged MS material/island onto its 1st-gen stock bipedal bone (left = X > 0, right = X < 0)."""
    mlow = mat_name.rsplit("/", 1)[-1].lower()
    cx = float(island_xs.mean())
    spans_center = float(island_xs.min()) < -0.5 and float(island_xs.max()) > 0.5
    is_left = cx >= 0.0

    def pick(*names: str) -> int | None:
        for nm in names:
            idx = carrier_names.get(nm.casefold())
            if idx is not None:
                return idx
        return None

    if any(k in mlow for k in ("head", "face", "eye", "antenna")):
        b = pick("Bip01 Head", "Bip01 Neck", "Bip02")
    elif "shoulder" in mlow and not spans_center:
        b = pick("BipL01", "BipL00") if is_left else pick("BipR01", "BipR00")
    elif any(k in mlow for k in ("arm", "wrist", "hand")) and not spans_center:
        b = pick("BipL02", "BipL03", "BipL01") if is_left else pick("BipR02", "BipR03", "BipR01")
    elif any(k in mlow for k in ("leg", "knee", "foot")) and not spans_center:
        b = pick("BipL12" if "foot" in mlow or "knee" in mlow else "BipL11", "BipL12", "Bip03") if is_left else pick("BipR12" if "foot" in mlow or "knee" in mlow else "BipR11", "BipR12", "Bip03")
    elif any(k in mlow for k in ("skirt", "waist")):
        b = pick("Bipcore", "Bip03", "Bip03A")
    else:
        b = pick("Bip02", "Bip03A", "Bipcore")
    return b if b is not None else 0


def _compile_static_stock_rig_form(
    form: dict,
    index: AssetIndex,
    stock_bytes: bytes,
    stock_mod: mod_format.ModFile,
    scale: float,
    weapon_bindings: dict[int, dict],
    *,
    baseline: Baseline | None = None,
    overlay: dict[str, bytes] | None = None,
    theme_color: str = "pink",
    stock_raw: bytes | None = None,
    family_key: str = "",
    body_min_y: float | None = None,
    target_body_h: float = 16.0,
) -> tuple[bytes, dict[str, bytes], str, bool, dict]:
    """Place an unrigged SD2 mesh onto its matched 1st-gen stock carrier with anatomical limb binding."""
    raw_model = index.read(form["source_model_path"])
    mesh = parse_mesh(raw_model)
    carrier = mod_format.parse(stock_bytes)
    if len(carrier.materials) != len(carrier.kudiz_materials):
        raise ValueError("Stock model has unpaired material tables")

    for node in carrier.nodes:
        if node.mesh is not None:
            node.kind = mod_format.NODE_DUMMY
            node.vertex_format = mod_format.VF_NONE
            node.mesh = None
            node.bbox_min, node.bbox_max = mod_format.EMPTY_BBOX
    carrier.mesh_count = None

    xml_path = form["source_model_path"] + "_data\\materials.xml"
    authored = _xml_materials(index, xml_path, use_authored_ambient=True) if index.resolve(xml_path) else {}
    _safe_resolve_materials(mesh, authored, index)
    resources: dict[str, bytes] = {}
    prefix = form["short_prefix"]
    textures, colours = _material_paths(
        mesh, index, resources, prefix, authored, bake_tint=False,
        toon_enhance=True, material_xml=xml_path if index.resolve(xml_path) else None,
    )
    defaults = mod_format.Material()
    if not colours:
        colours = [(defaults.diffuse, defaults.ambient)] * len(textures)

    mat_start = len(carrier.materials)
    for tex_path, (diff, amb) in zip(textures, colours, strict=True):
        wtex = tex_path.replace("/", "\\")
        carrier.materials.append(mod_format.Material(texture=wtex, diffuse=diff, ambient=amb))
        carrier.kudiz_materials.append(mod_format.KudizMaterial(textures=[wtex, "", "", ""], diffuse=diff, ambient=amb))
    _apply_uniform_armor_specular(carrier, mat_start)

    carrier_names = {n.name.casefold(): i for i, n in enumerate(carrier.nodes)}
    is_bipedal_carrier = {"bip01 head", "bipl02", "bipr02", "bipl11", "bipr11"} <= carrier_names.keys()
    default_idx = next((carrier_names[c.casefold()] for c in ("Bipcore", "Bip02", "Bip03A", "Bip01") if c.casefold() in carrier_names), 0)

    orig_node_len = len(carrier.nodes)
    stock_bb = mod_format.model_bounds(mod_format.parse(stock_bytes))
    base_floor_y = body_min_y if body_min_y is not None else stock_bb[0][1]
    nbasis = np.eye(4)
    nbasis[:3, :3] = AXIS
    normals = np.asarray([_direction_row(n, nbasis) for n in mesh.normals])

    def _populate_sd2rig_nodes(cur_scale: float, target_floor_y: float) -> bool:
        carrier.nodes = carrier.nodes[:orig_node_len]
        carrier.mesh_count = None
        basis_s = np.eye(4)
        basis_s[:3, :3] = AXIS * cur_scale
        positions = np.asarray([_point_row(p, basis_s) for p in mesh.positions])
        cur_min = positions.min(axis=0)
        cur_max = positions.max(axis=0)
        shift = np.array([
            -((cur_min[0] + cur_max[0]) * 0.5),
            target_floor_y - cur_min[1],
            -((cur_min[2] + cur_max[2]) * 0.5),
        ])
        positions = positions + shift

        by_mat = defaultdict(list)
        for part in triangle_ranges(mesh):
            for s in range(part.first_index, part.first_index + part.index_count, 3):
                tri = mesh.indices[s:s + 3]
                by_mat[part.material].append((tri[0], tri[2], tri[1]))

        by_bone_mat: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
        for mat_idx, tris in sorted(by_mat.items()):
            mat_name = mesh.material_names[mat_idx] if mat_idx < len(mesh.material_names) else ""
            if is_bipedal_carrier:
                for island in _connected_triangle_islands(tris):
                    verts = np.fromiter({vi for tri in island for vi in tri}, dtype=np.int32)
                    bone_idx = _classify_anatomical_bone(mat_name, positions[verts, 0], carrier_names)
                    by_bone_mat[(bone_idx, mat_idx)].extend(island)
            else:
                by_bone_mat[(default_idx, mat_idx)].extend(tris)

        for (target_idx, mat_idx), tris in sorted(by_bone_mat.items()):
            world = np.asarray(carrier.nodes[target_idx].world_tm).reshape((4, 4))
            for start in range(0, len(tris), 20000):
                offset = len(carrier.nodes)
                node = _new_mesh(
                    f"sd2rig{offset}", target_idx, mat_start + mat_idx, world,
                    tris[start:start + 20000], positions, normals, mesh.uvs,
                )
                node.index = offset
                carrier.nodes.append(node)
        hbs, _ = _strip_duplicate_baked_body_meshes(carrier, mesh.material_names, form, node_prefix="sd2rig")
        return hbs

    has_baked_shield = _populate_sd2rig_nodes(scale, base_floor_y)

    # Preserve the native presentation timeline and isolate per-action frame events.
    is_tread, is_hover, is_gn = _detect_audio_traits(family_key, form.get("source_sounds"))
    seen_event_or_atk_anis: set[str] = set()
    stock_ani_clone_idx = 0
    for i, sa in enumerate(carrier.animations):
        sa_low = sa.name.lower()
        state_role = _state_role_for_action(sa_low)
        if sa.anim_file is None and sa_low == "global_script":
            carrier.animations[i] = replace(sa, events=None, events_flag=0, end_offset=None)
            continue
        stock_nf = 1 if sa.anim_file is None else 999
        if sa.anim_file is not None and baseline is not None:
            try:
                stock_nf = ani_format.parse_ani(baseline.read(sa.anim_file.replace("\\", "/").lower())).num_frames
            except (ValueError, KeyError, FileNotFoundError):
                if state_role != "combat":
                    raise
                stock_nf = 60
        allow_single_muzzle = not _slot_is_dual_muzzle(family_key, _attack_binding(sa_low, weapon_bindings))
        new_events = (
            _retarget_events(
                sa.events, sa.name, stock_nf, weapon_bindings,
                baseline=baseline, index=index, overlay=overlay, theme_color=theme_color,
                is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
                allow_single_muzzle_only=allow_single_muzzle,
            )
            if sa.events is not None
            else None
        )
        if sa.anim_file is not None:
            new_events = _ensure_sd2_action_audio(
                new_events, sa.name, stock_nf, weapon_bindings,
                is_hover=is_hover, is_tread=is_tread, is_gn=is_gn,
                index=index, baseline=baseline, overlay=overlay,
            )
        new_anim_file = sa.anim_file
        if sa.anim_file is not None and (new_events is not None or sa_low.startswith("atk") or state_role != "combat"):
            af_low = sa.anim_file.replace("\\", "/").lower()
            if af_low in seen_event_or_atk_anis and baseline is not None:
                clone_vp = f"anrs/{prefix}s{stock_ani_clone_idx:02d}.ani"
                stock_ani_clone_idx += 1
                resources[clone_vp] = baseline.read(af_low)
                new_anim_file = clone_vp.replace("/", "\\")
            else:
                seen_event_or_atk_anis.add(af_low)
        if new_events is not sa.events or new_anim_file != sa.anim_file:
            carrier.animations[i] = replace(
                sa,
                anim_file=new_anim_file,
                events=new_events,
                events_flag=int(new_events is not None),
                end_offset=None if new_events is not sa.events else sa.end_offset,
            )

    # Normalize stock_rig wait_01 height band and floor contact (without moving stock skeleton bones)
    eff_scale = scale
    is_transformed_ma = (not form.get("is_root", True)) and (family_key.lower() in _TRANSFORM_MA_FAMILIES)
    wait_sa = next((a for a in carrier.animations if a.name.lower() == "wait_01" and a.anim_file), None)
    wait_ani_obj = None
    if wait_sa is not None:
        vp_ws = wait_sa.anim_file.replace("\\", "/").lower()
        raw_ws = resources.get(vp_ws)
        if raw_ws is None and baseline is not None and vp_ws in baseline.entries:
            raw_ws = baseline.read(vp_ws)
        if raw_ws is not None:
            wait_ani_obj = ani_format.parse_ani(raw_ws)
    if wait_ani_obj is not None:
        def _measure_sr_wait0() -> tuple[float | None, float | None]:
            ws_0 = _evaluate_pose_worlds(carrier, wait_ani_obj, 0)
            mins_y, maxs_y = [], []
            for nd in carrier.nodes[orig_node_len:]:
                if nd.mesh is None or nd.vertex_format != mod_format.VF_POS_NORMAL_UV:
                    continue
                arr_v = np.frombuffer(nd.mesh.vertex_data, dtype=np.float32).reshape((-1, 8))[:, :3]
                if len(arr_v) <= 4 and float((arr_v.max(axis=0) - arr_v.min(axis=0)).max()) < 0.01:
                    continue
                w_m = ws_0[nd.index]
                wy = (arr_v @ w_m[:3, :3] + w_m[3, :3])[:, 1]
                mins_y.append(float(wy.min()))
                maxs_y.append(float(wy.max()))
            return (min(mins_y), max(maxs_y)) if mins_y else (None, None)

        sr_min, sr_max = _measure_sr_wait0()
        band = _desired_wait0_height_band(family_key, form)
        cur_fy = base_floor_y
        if band is not None and sr_min is not None and sr_max is not None:
            actual_h = sr_max - sr_min
            if actual_h > 1.0 and not (band[0] <= actual_h <= band[1]):
                aim_h = (band[0] + 0.25) if actual_h < band[0] else (band[1] - 0.15)
                corr = float(np.clip(aim_h / actual_h, 0.55, 1.35))
                eff_scale = scale * corr
                target_body_h = aim_h
                cur_fy = base_floor_y * corr
                has_baked_shield = _populate_sd2rig_nodes(eff_scale, cur_fy)
                sr_min, sr_max = _measure_sr_wait0()
        if not is_transformed_ma and sr_min is not None and abs(sr_min) > 0.06:
            cur_fy = cur_fy - sr_min
            has_baked_shield = _populate_sd2rig_nodes(eff_scale, cur_fy)

    equip_layout = _attach_unit_equipment(
        carrier, form, index, resources, eff_scale, weapon_bindings,
        baseline=baseline, stock_raw=stock_raw, stock_mod=stock_mod, theme_color=theme_color, overlay=overlay,
        target_body_h=target_body_h, has_baked_shield=has_baked_shield, family_key=family_key,
    )
    has_bs = bool(equip_layout.get("has_beam_saber"))
    req_nodes = _referenced_event_nodes(carrier.animations, include_saber_nodes=has_bs)
    if stock_raw is not None:
        for slot in range(4):
            att = stock_raw[0x902 + slot * 200: 0x902 + (slot + 1) * 200].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
            for tok in att.split(";"):
                ts = tok.strip()
                tl = ts.lower()
                if not has_bs and ("sword" in tl or "saber" in tl or "sabre" in tl):
                    continue
                if ts:
                    req_nodes.add(ts)
    _ensure_event_dummy_nodes(carrier, req_nodes, melee_mesh_idx=equip_layout.get("primary_melee_mesh_idx"))
    _apply_cel_armor_lighting(carrier, mat_start)
    _add_cartoon_outline_hull(carrier, prefix, resources)
    final_mod = _finalize_mod_bytes(carrier)
    has_split = {"bipcore", "bip03a", "bip03"} <= carrier_names.keys()
    equip_layout["effective_scale"] = eff_scale
    equip_layout["state_clips"] = {"wait": "stock", "choice": "stock", "win": "stock", "lose": "stock"}
    equip_layout["audio_event_actions"] = model_audio_events.inspect_mod_sound_events(mod_format.parse(final_mod))
    return final_mod, resources, "stock_rig", has_split, equip_layout


def _wchar(buf: bytearray, offset: int, capacity_bytes: int, text: str) -> None:
    enc = text.encode("utf-16-le")
    if len(enc) >= capacity_bytes:
        raise ValueError(f"Text {text!r} exceeds {capacity_bytes} bytes @{offset}")
    buf[offset:offset + capacity_bytes] = enc.ljust(capacity_bytes, b"\0")


def _check_presentation(stock, model, resources, baseline, states):
    """Check the final serialized model after all equipment/event rewrites."""
    reference = {anim.name.lower(): anim for anim in stock.animations}
    current = {anim.name.lower(): anim for anim in model.animations}
    stock_sounds = model_audio_events.inspect_mod_sound_events(stock)
    played = model_audio_events.inspect_mod_sound_events(model)
    for key in ("choice_01", "win"):
        if key not in reference:
            continue
        if key not in current or not current[key].anim_file:
            raise ValueError(f"Missing presentation action: {key}")
        if key == "choice_01":
            ref, actual = reference[key], current[key]
            if stock_sounds.get(ref.name, []) != played.get(actual.name, []):
                raise ValueError("Room ready sound cues differ from the reference timeline")
            original = ref.anim_file.replace("\\", "/").lower()
            candidate = actual.anim_file.replace("\\", "/").lower()
            raw = resources.get(candidate)
            if raw is None:
                raw = baseline.read(candidate)
            n = ani_format.parse_ani(raw).num_frames
            if n != ani_format.parse_ani(baseline.read(original)).num_frames:
                raise ValueError("Room ready action duration changed")
    for name, hits in played.items():
        if name.lower().startswith(("choice", "win", "atk")) and len(set(hits)) != len(hits):
            raise ValueError(f"Duplicate sound on one frame in {name}")
    return {
        "states": states,
        "room_audio": played.get(current["choice_01"].name, []) if "choice_01" in current else [],
        "win_audio": played.get(current["win"].name, []) if "win" in current else [],
        "attacks_without_model_audio": [
            a.name for a in model.animations if a.name.lower().startswith("atk") and not played.get(a.name)
        ],
    }


def _collect_event_resource_closure(
    model_obj: mod_format.ModFile,
    form_resources: dict[str, str],
    overlay_blobs: dict[str, str],
    blob_store: dict[str, bytes],
) -> None:
    """Pull every 0x20003 ZFX / 0x30000 ZSD referenced in .mod animations + transitive TXR/MOD into form_resources."""
    for anim in model_obj.animations:
        if anim.events is None:
            continue
        for kind, rbytes in anim.events.resources:
            rp = rbytes.decode("utf-16-le", "ignore").split("\0", 1)[0].replace("\\", "/").lower()
            if not rp:
                continue
            if kind in (ZFX_TYPE, SOUND_TYPE) and rp in overlay_blobs:
                form_resources[rp] = overlay_blobs[rp]


def compile_full_roster(
    *,
    sd2_client: Path,
    baseline_client: Path,
    build_dir: Path,
    catalog_path: Path = DEFAULT_ROSTER,
    server_ini: Path | None = None,
    profile_path: Path | None = DEFAULT_PROFILE,
    limit_families: int | None = None,
    only_families: set[str] | None = None,
) -> dict:
    t0 = time.time()
    catalog = json.loads(catalog_path.read_text("utf-8"))
    index = VerifiedAssetIndex(sd2_client, profile_path=profile_path)
    baseline = Baseline(baseline_client)
    baseline._loose_roots = []
    if server_ini is not None:
        from owner.units.repository import Repository
        rcat = Repository(server_ini=server_ini).catalog
    else:
        rcat = None

    build_dir.mkdir(parents=True, exist_ok=True)
    blobs_dir = build_dir / "blobs"
    blobs_dir.mkdir(exist_ok=True)

    overlay_blobs: dict[str, str] = {}
    blob_store: dict[str, bytes] = {}
    only_low = {f.strip().lower() for f in only_families if f.strip()} if only_families else None
    prev_by_key: dict[str, dict] = {}
    report_path = build_dir / "compile-report.json"
    if only_low and report_path.is_file():
        prev_rep = json.loads(report_path.read_text("utf-8"))
        overlay_blobs.update(prev_rep.get("overlay_blobs", {}))
        for _vp, _dig in overlay_blobs.items():
            if _vp.endswith((".zfx", ".mod")) and _dig not in blob_store:
                bf = blobs_dir / f"{_dig}.bin"
                if bf.is_file():
                    blob_store[_dig] = bf.read_bytes()
        for pf in prev_rep.get("families", []):
            prev_by_key[pf["family_key"].lower()] = pf

    def put_blob(vpath: str, raw: bytes) -> str:
        digest = sha256(raw).hexdigest()
        overlay_blobs[vpath] = digest
        if digest not in blob_store:
            blob_store[digest] = raw
            (blobs_dir / f"{digest}.bin").write_bytes(raw)
        return digest

    # 1. Port all SD2 particles (lossless PNG .txr + .zfx + 3D projectiles @348 + 22 PCM16 .zsd)
    all_vpfx = sorted({vp for fam in catalog["families"] for fm in fam["forms"] for vp in fm.get("source_vpfx", [])})
    fx_overlay, fx_report = build_particle_and_audio_bank(index, baseline, unit_vpfx_paths=all_vpfx)

    # 2. Build anchor skill record + sprite for skill-atlases.bin (batch mode with server_ini only)
    anchor_skill_section = None
    anchor_skill_bytes = None
    if rcat is not None:
        anchor_skill_id = catalog["anchor_skill_id"]
        from owner.units.profiles.skill_target_1132 import recover_source_record
        anchor_skill_src = None
        anchor_tmpl_id = None
        for sid in sorted(rcat["skills"]):
            try:
                r = baseline.record("skill", sid)
            except (KeyError, ValueError, FileNotFoundError):
                continue
            if r[4] != 0 or r[1131] > 3:
                continue
            try:
                recover_source_record(r)
                anchor_skill_src = r
                anchor_tmpl_id = sid
                break
            except Exception:
                continue
        if anchor_skill_src is None or anchor_tmpl_id is None:
            raise RuntimeError("No valid stock 1132-byte skill template found")
        anchor_skill_bin = bytearray(anchor_skill_src)
        struct.pack_into("<I", anchor_skill_bin, 0, anchor_skill_id)
        _wchar(anchor_skill_bin, 5, 100, "SD2样式协同激励")
        struct.pack_into("<H", anchor_skill_bin, 426, 0)
        anchor_skill_bytes = bytes(anchor_skill_bin)
        anchor_skill_server = dict(rcat["skills"][anchor_tmpl_id])
        anchor_skill_server["SkillID"] = anchor_skill_id
        anchor_skill_server["SkillName"] = "SD2_SYNERGY_BUFF"

        from owner.units.blueprint_resources import sprite_frames
        from owner.units.assets import sprite_binary, _image_to_png
        from PIL import Image
        import io
        frames_0594 = sprite_frames(baseline.read("sprs/0594.spr"))["frames"]
        fr0 = frames_0594[struct.unpack_from("<H", anchor_skill_src, 426)[0]]
        sk_png = _image_to_png(baseline.read(fr0["texture"]), require_png=False, crop=tuple(fr0["uv"]))
        with Image.open(io.BytesIO(sk_png)) as skim:
            sk_w, sk_h = skim.size
        put_blob(f"txrs/sd2sk{anchor_skill_id}.txr", sk_png)
        put_blob(f"sprs/sd2sk{anchor_skill_id}.spr", sprite_binary(f"txrs/sd2sk{anchor_skill_id}.txr", sk_w, sk_h))
        anchor_skill_section = {
            "skill_id": anchor_skill_id,
            "client_sha256": sha256(anchor_skill_bytes).hexdigest(),
            "sprite_vpath": f"sprs/sd2sk{anchor_skill_id}.spr",
            "texture_vpath": f"txrs/sd2sk{anchor_skill_id}.txr",
            "server_row": anchor_skill_server,
        }

    # 3. Compile all families & forms (populate fx_overlay dynamically with any remapped event ZFXs first, then commit blobs)
    selected_families = catalog["families"][:limit_families] if limit_families else catalog["families"]
    compiled_families: list[dict] = []
    errors: list[dict] = []

    root_scale_by_family: dict[str, float] = {}
    for fam_i, fam in enumerate(selected_families, start=1):
        if only_low is not None and fam["family_key"].lower() not in only_low:
            prev_fam = prev_by_key.get(fam["family_key"].lower())
            if prev_fam is not None:
                compiled_families.append(prev_fam)
                for pfm in prev_fam["forms"]:
                    for _ovp, _odig in pfm.get("owned_resources", {}).items():
                        if _ovp not in overlay_blobs:
                            overlay_blobs[_ovp] = _odig
            continue
        fam_out = {
            "family_key": fam["family_key"],
            "name_cn": fam["name_cn"],
            "name_en": fam["name_en"],
            "root_unit_id": fam["root_unit_id"],
            "category_id": fam["category_id"],
            "item_template_id": fam["item_template_id"],
            "behavior_profile": fam["behavior_profile"],
            "forms": [],
        }
        ordered_forms = sorted(fam["forms"], key=lambda x: (0 if x.get("is_root", True) else 1, x["unit_id"]))
        for fm in ordered_forms:
            stock_uid = fm["stock_unit_id"]
            stock_raw = baseline.record("unit", stock_uid)
            stock_sql = rcat["units"][stock_uid] if rcat is not None else None
            stock_mod_bytes = baseline.read(fm["stock_model_path"])
            stock_mod = mod_format.parse(stock_mod_bytes)

            raw_src_model = index.read(fm["source_model_path"])
            scale, target_body_h = _compute_canonical_unit_scale(fm, fam["family_key"], raw_src_model, root_scale_by_family)
            if fm.get("is_root", True) and fam["family_key"].lower() not in root_scale_by_family:
                root_scale_by_family[fam["family_key"].lower()] = scale

            # Build ported weapon bindings & clone 1871-byte + server rows
            weapon_bindings: dict[int, dict] = {}
            compiled_weapons: list[dict] = []
            slot_to_new_wid: dict[int, int] = {}
            for cw in fm["cloned_weapons"]:
                swid = cw["stock_weapon_id"]
                nwid = cw["weapon_id"]
                sw_raw = baseline.record("weapon", swid)
                bindings = weapon_patch_targets(
                    fam["family_key"], fm["source_vpfx"], sw_raw, fm.get("source_sounds"),
                    index=index, baseline=baseline, overlay=fx_overlay,
                )
                wbin = patch_weapon_effects(sw_raw, nwid, bindings)
                wdigest = sha256(wbin).hexdigest()
                blob_store[wdigest] = wbin
                (blobs_dir / f"{wdigest}.bin").write_bytes(wbin)

                sw_sql = dict(rcat["weapons"][swid]) if rcat is not None else None
                if sw_sql is not None:
                    sw_sql["WeaponNo"] = nwid
                    sw_sql["WeaponName"] = f"SD2_{nwid}_{cw['slot']}"[:48]
                    w_row = {col: sw_sql[col] for col in WEAPON_COLUMNS}
                else:
                    w_dec = codec.decode_weapon(wbin)["client"]
                    w_row = {col: w_dec[col] for col in WEAPON_COLUMNS if col != "WeaponName"}
                    w_row["WeaponNo"] = nwid
                    w_row["WeaponName"] = f"SD2_{nwid}_{cw['slot']}"[:48]
                weapon_bindings[cw["slot"]] = bindings
                slot_to_new_wid[cw["slot"]] = nwid
                compiled_weapons.append({
                    "slot": cw["slot"],
                    "weapon_id": nwid,
                    "stock_weapon_id": swid,
                    "record_sha256": wdigest,
                    "bindings": bindings,
                    "server_row": w_row,
                })

            theme_color = next(iter(weapon_bindings.values()), {}).get("color", "pink")
            weapon_bindings = _bind_attack_variants(stock_mod, stock_raw, weapon_bindings)

            mode_used = ""
            has_blend_roots = False
            equip_layout: dict = {}
            try:
                if parse_model_skeleton(index.read(fm["source_model_path"])) is not None and fm["source_anims"]:
                    mod_bytes, res_map, mode_used, has_blend_roots, equip_layout = _compile_rigged_form(
                        fm, index, stock_mod_bytes, stock_mod, scale, weapon_bindings,
                        baseline=baseline, overlay=fx_overlay, theme_color=theme_color, stock_raw=stock_raw,
                        family_key=fam["family_key"], target_body_h=target_body_h,
                    )
                else:
                    mod_bytes, res_map, mode_used, has_blend_roots, equip_layout = _compile_static_stock_rig_form(
                        fm, index, stock_mod_bytes, stock_mod, scale, weapon_bindings,
                        baseline=baseline, overlay=fx_overlay, theme_color=theme_color, stock_raw=stock_raw,
                        family_key=fam["family_key"], body_min_y=0.0, target_body_h=target_body_h,
                    )
            except Exception as exc:
                errors.append({"family": fam["family_key"], "unit_id": fm["unit_id"], "error": str(exc)})
                continue

            scale = float(equip_layout.get("effective_scale", scale))
            if fm.get("is_root", True):
                root_scale_by_family[fam["family_key"].lower()] = scale

            # Flush any newly created event ZFX/TXR/MOD into overlay_blobs before collecting form closure
            for vp, raw in fx_overlay.items():
                if vp not in overlay_blobs:
                    put_blob(vp, raw)

            mod_vpath = f"mdrs/{fm['short_prefix']}.mod"
            put_blob(mod_vpath, mod_bytes)
            form_resources = {mod_vpath: overlay_blobs[mod_vpath]}
            for rpath, rbytes in res_map.items():
                d = put_blob(rpath, rbytes)
                form_resources[rpath] = d

            # Build portraits
            p_assets, p_sprites = build_unit_portraits(fm["short_prefix"], mod_bytes, res_map)
            for rpath, rbytes in p_assets.items():
                d = put_blob(rpath, rbytes)
                form_resources[rpath] = d

            # Collect all ZFX, 3D projectile MOD (@348), & ZSD paths referenced by this form's weapons & .mod events
            for cw in compiled_weapons:
                for bk in ("z164", "z224", "s288", "m348", "s1465", "muzzle_fx", "fire_sfx"):
                    vp = cw["bindings"].get(bk)
                    if vp and vp in overlay_blobs:
                        form_resources[vp] = overlay_blobs[vp]
                        if vp.endswith(".mod"):
                            pm_obj = mod_format.parse(blob_store[overlay_blobs[vp]])
                            for bmat in pm_obj.materials:
                                if bmat.texture:
                                    tv = bmat.texture.replace("\\", "/").lower()
                                    if tv in overlay_blobs:
                                        form_resources[tv] = overlay_blobs[tv]

            trail = "hawk" if _heat_axe(fm) else theme_color
            sword_tex_vpath = f"txrs/sd2swd_{trail}.txr"
            if sword_tex_vpath in overlay_blobs:
                form_resources[sword_tex_vpath] = overlay_blobs[sword_tex_vpath]

            parsed_final = mod_format.parse(mod_bytes)
            presentation = _check_presentation(
                stock_mod, parsed_final, res_map, baseline, equip_layout.get("state_clips", {}),
            )
            presentation["unresolved_sound_cues"] = equip_layout.get("unresolved_sound_cues", {})
            _collect_event_resource_closure(parsed_final, form_resources, overlay_blobs, blob_store)

            for zp in [p for p in list(form_resources) if p.endswith(".zfx")]:
                zbytes = blob_store[form_resources[zp]]
                tc = texture_carriers(zbytes)
                for row in tc["textures"]:
                    if row["texture"] and row["texture"] in overlay_blobs:
                        form_resources[row["texture"]] = overlay_blobs[row["texture"]]
                for row in tc["models"]:
                    if row["literal"]:
                        mv = "mdrs/" + row["literal"].lower()
                        if mv in overlay_blobs:
                            form_resources[mv] = overlay_blobs[mv]
                            bm_obj = mod_format.parse(blob_store[overlay_blobs[mv]])
                            for bmat in bm_obj.materials:
                                if bmat.texture:
                                    tv = bmat.texture.replace("\\", "/").lower()
                                    if tv in overlay_blobs:
                                        form_resources[tv] = overlay_blobs[tv]

            # Patch 4976-byte unit record: weapon visibility groups (including *_ol), attachments, sword trail, feet, & 0xFC1
            ubuf = bytearray(stock_raw)
            struct.pack_into("<I", ubuf, 0, fm["unit_id"])
            struct.pack_into("<I", ubuf, 316, fm["transform_target"])
            _wchar(ubuf, 5, 100, fm["name_cn"])
            _wchar(ubuf, 105, 100, fm["name_cn"])
            _wchar(ubuf, 205, 100, fm["name_cn"])
            for sl_idx, off in ((1, 585), (2, 589), (3, 593)):
                if sl_idx in slot_to_new_wid:
                    struct.pack_into("<I", ubuf, off, slot_to_new_wid[sl_idx])
            _wchar(ubuf, 612, 60, mod_vpath.replace("/", "\\"))
            ubuf[738:798] = b"\0" * 60
            _wchar(ubuf, 4654, 100, p_sprites["shop"].replace("/", "\\"))
            _wchar(ubuf, 4754, 100, p_sprites["capsule"].replace("/", "\\"))
            _wchar(ubuf, 4854, 100, p_sprites["detail"].replace("/", "\\"))

            final_names = {n.name for n in parsed_final.nodes}

            def _with_outlines(names: list[str]) -> list[str]:
                out: list[str] = []
                for nm in names:
                    if nm in final_names and nm not in out:
                        out.append(nm)
                    for suf in ("_ol", "_ol0", "_ol1"):
                        ol_nm = f"{nm}{suf}"
                        if ol_nm in final_names and ol_nm not in out:
                            out.append(ol_nm)
                return out

            def _join_fit(items: list[str], cap_bytes: int) -> str:
                kept: list[str] = []
                for item in items:
                    cand = ";".join([*kept, item])
                    if len(cand.encode("utf-16-le")) < cap_bytes:
                        kept.append(item)
                return ";".join(kept)

            shield_grp = _with_outlines(equip_layout.get("shield_meshes", []))
            _wchar(ubuf, 339, 40, _join_fit(shield_grp, 40))

            melee_grp = _with_outlines(
                equip_layout.get("melee_meshes", []) + equip_layout.get("melee_dual_meshes", [])
            )
            ranged_grp = _with_outlines(equip_layout.get("ranged_meshes", []))
            ranged2_base = equip_layout.get("ranged2_meshes", []) or equip_layout.get("ranged_meshes", [])
            ranged2_grp = _with_outlines(ranged2_base)

            stock_disp = [
                stock_raw[0x326 + s * 300: 0x326 + (s + 1) * 300].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
                for s in range(4)
            ]
            slot_strs: list[str] = []
            for s in range(4):
                wb = weapon_bindings.get(s + 1)
                if s == 0:
                    is_r = (wb.get("range_type", 1) >= 2) if wb is not None else False
                    chosen = (ranged_grp or melee_grp) if is_r else (melee_grp or ranged_grp)
                elif s == 1:
                    is_r = (wb.get("range_type", 1) >= 2) if wb is not None else True
                    chosen = (ranged_grp or melee_grp) if is_r else (melee_grp or ranged_grp)
                elif s == 2:
                    is_r = (wb.get("range_type", 1) >= 2) if wb is not None else True
                    if is_r and equip_layout.get("ranged2_meshes") and bool(stock_disp[2]) and stock_disp[2] != stock_disp[1] and stock_disp[2] != stock_disp[0]:
                        chosen = ranged2_grp
                    else:
                        chosen = (ranged_grp or melee_grp) if is_r else (melee_grp or ranged_grp)
                else:
                    chosen = melee_grp or ranged_grp
                dstr = _join_fit(chosen, 300)
                slot_strs.append(dstr)
                _wchar(ubuf, 0x326 + s * 300, 300, dstr)

            # Respect stock defaultWeaponIndexRaw (0x248) so normal/Hangar display shows its authentic default weapon (with beam blade) and never two weapons at once.
            def_slot = max(0, min(3, int(stock_raw[0x248]) - 1))
            hangar_str = slot_strs[def_slot] or slot_strs[0] or slot_strs[1] or slot_strs[2]
            _wchar(ubuf, 0x7D6, 300, hangar_str)
            ubuf[0xE7A:0xF42] = b"\0" * (0xF42 - 0xE7A)

            final_low = {n.casefold(): n for n in final_names}
            ranged_muzzles = equip_layout.get("ranged_muzzle_nodes", [])
            melee_att_dummy = equip_layout.get("melee_att_dummy") or equip_layout.get("saber_dummy")
            fb_ranged = equip_layout.get("fallback_ranged_muzzle")
            for s in range(4):
                raw_att = ubuf[0x902 + s * 200: 0x902 + (s + 1) * 200].decode("utf-16-le", "ignore").split("\0", 1)[0].strip()
                toks = [final_low[t.strip().casefold()] for t in raw_att.split(";") if t.strip() and t.strip().casefold() in final_low]
                wb_s = weapon_bindings.get(s + 1)
                is_melee_slot = (s in (0, 3)) or (wb_s is not None and wb_s.get("range_type", 1) == 1)
                if is_melee_slot:
                    if melee_att_dummy and melee_att_dummy.casefold() in final_low:
                        toks = [final_low[melee_att_dummy.casefold()]]
                    elif not toks and fb_ranged and fb_ranged.casefold() in final_low:
                        toks = [final_low[fb_ranged.casefold()]]
                elif s in (1, 2):
                    is_dual_m = _slot_is_dual_muzzle(fam["family_key"], wb_s)
                    if not is_dual_m:
                        if s == 2 and len(ranged_muzzles) >= 2 and equip_layout.get("ranged2_meshes"):
                            toks = [ranged_muzzles[1]]
                        elif ranged_muzzles:
                            toks = [ranged_muzzles[0]]
                        elif toks:
                            toks = [toks[0]]
                    elif not toks and ranged_muzzles:
                        toks = [ranged_muzzles[0]]
                    if not toks and fb_ranged and fb_ranged.casefold() in final_low:
                        toks = [final_low[fb_ranged.casefold()]]
                _wchar(ubuf, 0x902 + s * 200, 200, _join_fit(toks, 200))

            if struct.unpack_from("<H", ubuf, 0xF42)[0] == 0:
                struct.pack_into("<H", ubuf, 0xF42, 90)
            if struct.unpack_from("<I", ubuf, 0xF48)[0] == 0:
                struct.pack_into("<II", ubuf, 0xF44, 0x00AD5AE1, 0x7FFFFFFF)
            _wchar(ubuf, 0xF4C, 100, sword_tex_vpath.replace("/", "\\"))
            _wchar(ubuf, 0x1162, 100, "R13;L13")

            if mode_used == "rigged":
                ubuf[0xFC1:0xFC3] = b"\x01\x00" if has_blend_roots else b"\x00\x00"
            unit_raw = bytes(ubuf)
            codec.decode_unit(unit_raw)
            udigest = sha256(unit_raw).hexdigest()
            blob_store[udigest] = unit_raw
            (blobs_dir / f"{udigest}.bin").write_bytes(unit_raw)

            su_row = None
            if stock_sql is not None:
                su_sql = dict(stock_sql)
                su_sql["UnitNumber"] = fm["unit_id"]
                su_sql["UnitModelName"] = fm["name_en"][:48]
                su_sql["UnitNumber_Transform"] = fm["transform_target"]
                su_sql["SallyReady"] = 1 if fm["is_root"] else 0
                for sl_idx, col in ((1, "WeaponNumber_1"), (2, "WeaponNumber_2"), (3, "WeaponNumber_3")):
                    if sl_idx in slot_to_new_wid:
                        su_sql[col] = slot_to_new_wid[sl_idx]
                su_row = {col: su_sql[col] for col in UNIT_COLUMNS}
            elif fm.get("server_defaults"):
                u_dec = codec.decode_unit(unit_raw)["client"]
                merged_u = {
                    **fm["server_defaults"],
                    **{col: u_dec[col] for col in UNIT_COLUMNS if col in u_dec},
                    "UnitNumber": fm["unit_id"],
                    "UnitModelName": fm["name_en"][:48],
                    "UnitNumber_Transform": fm["transform_target"],
                    "SallyReady": 1 if fm["is_root"] else 0,
                }
                for sl_idx, col in ((1, "WeaponNumber_1"), (2, "WeaponNumber_2"), (3, "WeaponNumber_3")):
                    if sl_idx in slot_to_new_wid:
                        merged_u[col] = slot_to_new_wid[sl_idx]
                su_row = {col: merged_u[col] for col in UNIT_COLUMNS}

            fam_out["forms"].append({
                "unit_id": fm["unit_id"],
                "is_root": fm["is_root"],
                "transform_target": fm["transform_target"],
                "name_cn": fm["name_cn"],
                "name_en": fm["name_en"],
                "short_prefix": fm["short_prefix"],
                "compile_mode": mode_used,
                "has_blend_roots": has_blend_roots,
                "scale": round(scale, 6),
                "model_vpath": mod_vpath,
                "sprites": p_sprites,
                "state_clips": equip_layout.get("state_clips", {}),
                "presentation": presentation,
                "attack_clips": equip_layout.get("attack_clips", {}),
                "audio_event_actions": equip_layout.get("audio_event_actions", {}),
                "record_sha256": udigest,
                "server_row": su_row,
                "weapons": compiled_weapons,
                "owned_resources": form_resources,
            })

        if len(fam_out["forms"]) == len(fam["forms"]):
            compiled_families.append(fam_out)

        if fam_i % 10 == 0 or fam_i == len(selected_families):
            print(f"[{fam_i}/{len(selected_families)}] compiled={len(compiled_families)} errors={len(errors)} elapsed={time.time() - t0:.1f}s", flush=True)

    # Refresh fx_report with any lazy event remaps generated during compile
    fx_report = {
        "zfx_count": sum(1 for p in overlay_blobs if p.endswith(".zfx")),
        "txr_count": sum(1 for p in fx_overlay if p.endswith(".txr")),
        "mod_count": sum(1 for p in fx_overlay if p.endswith(".mod")),
        "zsd_count": sum(1 for p in fx_overlay if p.endswith(".zsd")),
        "total_bytes": sum(len(v) for v in fx_overlay.values()),
    }

    manifest = {
        "schema": "sdgo.sdne-compiled-roster/1",
        "elapsed_seconds": round(time.time() - t0, 2),
        "fx_report": fx_report,
        "anchor_skill": anchor_skill_section,
        "counts": {
            "families": len(compiled_families),
            "forms": sum(len(f["forms"]) for f in compiled_families),
            "rigged": sum(1 for f in compiled_families for fm in f["forms"] if fm["compile_mode"] == "rigged"),
            "stock_rig": sum(1 for f in compiled_families for fm in f["forms"] if fm["compile_mode"] == "stock_rig"),
            "weapons": sum(len(fm["weapons"]) for f in compiled_families for fm in f["forms"]),
            "overlay_entries": len(overlay_blobs),
            "errors": len(errors),
        },
        "errors": errors,
        "overlay_blobs": overlay_blobs,
        "families": compiled_families,
    }
    if anchor_skill_section is not None and anchor_skill_bytes is not None:
        sk_sha = anchor_skill_section["client_sha256"]
        (blobs_dir / f"{sk_sha}.bin").write_bytes(anchor_skill_bytes)

    (build_dir / "compile-report.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if errors:
        raise RuntimeError(f"Compilation failed for {len(errors)} forms: {errors[:5]}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-client", required=True, type=Path)
    parser.add_argument("--target-client", required=True, type=Path)
    parser.add_argument("--build-dir", required=True, type=Path)
    parser.add_argument("--server-ini", type=Path, default=None)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only-family", action="append", default=None)
    args = parser.parse_args()
    only = set(args.only_family) if args.only_family else None
    res = compile_full_roster(
        sd2_client=args.source_client,
        baseline_client=args.target_client,
        build_dir=args.build_dir,
        server_ini=args.server_ini,
        profile_path=args.profile,
        limit_families=args.limit,
        only_families=only,
    )
    print("DONE:", json.dumps(res["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
