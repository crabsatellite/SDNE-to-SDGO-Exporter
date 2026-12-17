"""Compile a private first-generation appearance/animation test candidate."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
import io
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from owner.maps import ani_format, mod_format, txr_format
from PIL import Image

from .geometry_readback import compare_mesh
from .model import AXIS, parse_mesh
from .motion import Animation, Skeleton, parse_model_skeleton, parse_motion
from .native_model import emit_rigid_model
from .retarget import map_shared_rig
from .roster import AssetIndex


SUPPORTED_TEXTURE_REFERENCE = re.compile(r"_(?:nor|spec)(?:_[^.]+)?[.]dds$", re.I)


def position_to_native(value, scale: float) -> tuple[float, float, float]:
    return (value[0] * scale, value[2] * scale, value[1] * scale)


def rotation_to_native(value) -> tuple[float, float, float, float]:
    return (-value[0], -value[2], -value[1], value[3])


def rest_to_native(skeleton: Skeleton, scale: float) -> list[ani_format.SkeletonBone]:
    return [
        ani_format.SkeletonBone(
            name=bone.name,
            parent=-1 if bone.parent is None else bone.parent,
            rotation=rotation_to_native(bone.local.rotation),
            translation=position_to_native(bone.local.position, scale),
        )
        for bone in skeleton.bones
    ]


def _collect_tracks(
    clip: Animation, source_skeleton: Skeleton, model_skeleton: Skeleton, scale: float
) -> tuple[dict[str, ani_format.BoneTrack], list[str]]:
    bindings, rejected = map_shared_rig(source_skeleton, model_skeleton)
    tracks = {bone.name: ani_format.BoneTrack() for bone in model_skeleton.bones}
    same_rig = source_skeleton == model_skeleton
    for channel, conversion in (
        ("position", lambda value: position_to_native(value, scale)),
        ("rotation", rotation_to_native),
        ("scale", lambda value: (value[0], value[2], value[1])),
    ):
        track = getattr(clip, channel)
        if track is None:
            continue
        output = [[] for _ in bindings]
        for index in range(track.frame_count):
            key = track.rotation_frame(index) if channel == "rotation" else track.frame(index)
            for slot, binding in enumerate(bindings):
                value = key.values[binding.source_index]
                if not same_rig and channel == "position":
                    value = binding.apply_position(value)
                if not same_rig and channel == "rotation":
                    value = binding.apply_rotation(value)
                if channel == "scale" and binding.target.name.lower().startswith(("dummy_", "bone_shield", "weapon")):
                    output[slot].append((key.time, (1.0, 1.0, 1.0)))
                else:
                    output[slot].append((key.time, conversion(value)))
        for binding, keys in zip(bindings, output):
            setattr(tracks[binding.target.name], "translation" if channel == "position" else channel, keys)
    return tracks, rejected


def _xml_materials(index: AssetIndex, logical: str, *, use_authored_ambient: bool = False) -> dict:
    try:
        raw = index.read(logical)
    except FileNotFoundError:
        raise ValueError(f"Missing authored material description {logical}") from None
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        raise ValueError("External material XML entities are unsupported")
    entries = {}
    for material in ET.fromstring(raw).findall("./Materials/Material"):
        name = material.attrib["name"]
        shader = material.find("Shader")
        params = (shader.get("paramstring", "") if shader is not None else "")
        shader_fields = dict(pair.split("=", 1) for pair in params.split(";") if "=" in pair)
        rgba = tuple(float(x) for x in shader_fields.get("MaterialDiffuse", "1,1,1,1").split(","))
        if len(rgba) != 4 or any(not 0 <= x <= 1 for x in rgba):
            raise ValueError(f"Invalid authored material color in {name}")
        ambient = tuple(float(x) * 0.5 for x in rgba[:3]) + (rgba[3],)
        if use_authored_ambient and "MaterialAmbient" in shader_fields:
            rgb = tuple(float(x) for x in shader_fields["MaterialAmbient"].split(","))
            if len(rgb) != 3 or any(not 0 <= x <= 1 for x in rgb):
                raise ValueError(f"Invalid authored ambient color in {name}")
            ambient = rgb + (rgba[3],)
        diffuse_path = material.attrib.get("diffuse", "").replace(chr(92), "/").lstrip("./")
        entries[name] = (diffuse_path, rgba, ambient)
    if not entries:
        raise ValueError("Material XML contains no authored material records")
    return entries


def _embedded_diffuse(material) -> list[str]:
    return [path for path in material if not SUPPORTED_TEXTURE_REFERENCE.search(path)]


def resolve_missing_materials(mesh, authored: dict, aliases: dict[str, str], embedded: list[str]) -> list[dict]:
    """Bind reviewed XML renames or recover a diffuse map embedded in the source mesh."""
    missing = set(mesh.material_names) - authored.keys()
    if (aliases.keys() & set(embedded) or len(embedded) != len(set(embedded))
            or len(set(aliases.values())) != len(aliases)
            or (aliases.keys() | set(embedded)) - missing):
        raise ValueError("Material recovery entries must name distinct slots missing from the authored XML")
    receipts = []
    embedded_names = set(embedded)
    for name, maps in zip(mesh.material_names, mesh.materials, strict=True):
        if name not in aliases and name not in embedded_names:
            continue
        diffuse_paths = _embedded_diffuse(maps)
        if len(diffuse_paths) != 1:
            raise ValueError(f"No unique embedded diffuse texture for {name!r}")
        diffuse = diffuse_paths[0]
        if name in aliases:
            target = aliases[name]
            binding = authored.get(target)
            if (binding is None or target in mesh.material_names
                    or diffuse.replace("\\", "/").casefold() != binding[0].casefold()):
                raise ValueError(f"The authored alias {target!r} does not share the embedded diffuse texture for {name!r}")
            authored[name] = binding
            receipts.append({"material": name, "xml_material": target, "diffuse": diffuse})
        else:
            authored[name] = (diffuse, (1.0, 1.0, 1.0, 1.0), (0.5, 0.5, 0.5, 1.0))
            receipts.append({"material": name, "diffuse": diffuse, "xml_material": None})
    return receipts


def _xml_material_maps(index: AssetIndex, logical: str) -> dict[str, tuple[str, str, float]]:
    """Return optional (normalmap, specularmap, diffuse_alpha) metadata for SD2 toon material baking."""
    try:
        raw = index.read(logical)
    except FileNotFoundError:
        return {}
    if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
        return {}
    out: dict[str, tuple[str, str, float]] = {}
    for material in ET.fromstring(raw).findall("./Materials/Material"):
        name = material.attrib["name"]
        shader = material.find("Shader")
        params = (shader.get("paramstring", "") if shader is not None else "")
        shader_fields = dict(pair.split("=", 1) for pair in params.split(";") if "=" in pair)
        normal_path = material.attrib.get("normalmap", "").replace(chr(92), "/").lstrip("./")
        spec_path = material.attrib.get("specularmap", "").replace(chr(92), "/").lstrip("./")
        try:
            diff_alpha = float(shader_fields.get("DiffuseAlpha", "0.4"))
        except ValueError:
            diff_alpha = 0.4
        out[name] = (normal_path, spec_path, diff_alpha)
    return out


@lru_cache(maxsize=4)
def _reflection_level(index) -> float:
    """Project the verified environment's mean radiance into the specular mask."""
    from .reflection import cubemap_mean
    name = "cubemap_Character_Default_Render.dds"
    if not index.resolve(name):
        return 0.0
    return float(np.mean(cubemap_mean(index.read(name))))


def _enhance_sd2_toon_albedo(
    raw_dds: bytes,
    normal_dds: bytes | None = None,
    spec_dds: bytes | None = None,
    diffuse_alpha: float = 0.4,
    environment: float = 0.0,
) -> Image.Image:
    """Preserve base colour and approximate normal relief and masked reflection in the native material."""
    with Image.open(io.BytesIO(raw_dds)) as im:
        rgba_arr = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba_arr[..., :3].copy()
    alpha = rgba_arr[..., 3:4]
    h, w = rgb.shape[:2]

    # Do not normalize the exposure independently per weapon and body part.
    # Use the same light response for all pieces sharing the environment.
    # The legacy renderer multiplies LDR albedo by its ambient lighting.
    # Lift midtones with one smooth curve, leaving black and white fixed.
    rgb *= 1.0 + 0.55 * (1.0 - rgb)
    if normal_dds is not None:
        try:
            with Image.open(io.BytesIO(normal_dds)) as nim:
                n_im = nim.convert("RGB")
                if n_im.size != (w, h):
                    n_im = n_im.resize((w, h), Image.Resampling.BILINEAR)
                n_arr = (np.asarray(n_im, dtype=np.float32) / 255.0) * 2.0 - 1.0
            n_len = np.maximum(np.linalg.norm(n_arr, axis=-1, keepdims=True), 1e-6)
            n = n_arr / n_len
            relief = (np.clip(n[..., 2], 0.38, 1.0) ** 0.72) * (
                1.0 + 0.13 * np.clip(0.35 * n[..., 0] - 0.55 * n[..., 1], -0.7, 0.7)
            )
            rgb *= relief[..., None]
        except Exception:
            pass

    if spec_dds is not None and diffuse_alpha > 0.0:
        try:
            with Image.open(io.BytesIO(spec_dds)) as sim:
                s_im = sim.convert("RGB")
                if s_im.size != (w, h):
                    s_im = s_im.resize((w, h), Image.Resampling.BILINEAR)
                s_arr = np.asarray(s_im, dtype=np.float32) / 255.0
            spec_luma = 0.299 * s_arr[..., 0] + 0.587 * s_arr[..., 1] + 0.114 * s_arr[..., 2]
            rgb = np.clip(rgb + spec_luma[..., None] * diffuse_alpha * environment, 0.0, 1.0)
        except Exception:
            pass

    out_rgb = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    out_a = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(np.concatenate((out_rgb, out_a), axis=-1), mode="RGBA")


def _material_paths(
    mesh, index: AssetIndex, resources: dict[str, bytes], prefix: str, authored: dict, *,
    bake_tint: bool = True, toon_enhance: bool = False, material_xml: str | None = None,
) -> tuple[list[str], list]:
    from .inventory import unpack_tripack

    xml_maps = _xml_material_maps(index, material_xml) if (toon_enhance and material_xml) else {}
    xml_maps_low = {k.lower(): v for k, v in xml_maps.items()}
    xml_maps_leaf = {k.rsplit("/", 1)[-1].lower(): v for k, v in xml_maps.items()}

    def _lookup_maps(mat_name: str, slot_idx: int) -> tuple[str, str, float]:
        if mat_name in xml_maps:
            return xml_maps[mat_name]
        if mat_name.lower() in xml_maps_low:
            return xml_maps_low[mat_name.lower()]
        leaf = mat_name.rsplit("/", 1)[-1].lower()
        if leaf in xml_maps_leaf:
            return xml_maps_leaf[leaf]
        if slot_idx < len(mesh.materials):
            cands = mesh.materials[slot_idx]
            nor = next((c for c in cands if "_nor" in c.lower()), "")
            spec = next((c for c in cands if "_spec" in c.lower()), "")
            return (nor, spec, 0.4)
        return ("", "", 0.4)

    texture_names: dict[tuple, str] = {}
    result = []
    colours = []
    for slot, material in enumerate(mesh.materials):
        if authored:
            logical, rgba, ambient = authored[mesh.material_names[slot]]
            diffuse = [logical] if logical else []
            colours.append((rgba, ambient))
        else:
            diffuse = _embedded_diffuse(material)
        if len(diffuse) != 1:
            raise ValueError(f"Diffuse texture selection for material {slot} is ambiguous: {diffuse}")
        logical = diffuse[0]
        nor_lp, spec_lp, diff_alpha = _lookup_maps(
            mesh.material_names[slot] if slot < len(mesh.material_names) else "", slot,
        ) if toon_enhance else ("", "", 0.0)
        color_key = (
            logical,
            rgba if authored and bake_tint else None,
            nor_lp if toon_enhance else None,
            spec_lp if toon_enhance else None,
            round(diff_alpha, 3) if toon_enhance else None,
        )
        if color_key not in texture_names:
            path = index.resolve(logical)
            if path is None and logical.casefold() == "plainwhite.dds":
                path = index.root / "Data/Vision/Base/plainwhite.dds"
            if path is None or not path.is_file():
                raise ValueError(f"Missing source diffuse texture: {logical}")
            raw = (unpack_tripack(path.read_bytes()) if logical.casefold() == "plainwhite.dds" and path.parent.name == "Base"
                   else index.read(logical))
            if problems := txr_format.validate(txr_format.parse(raw)):
                raise ValueError(f"Unsupported source DDS {logical}: {problems}")
            name = f"txrs/{prefix}{len(texture_names):02d}.txr"
            if toon_enhance:
                nor_bytes = None
                if nor_lp:
                    np_p = index.resolve(nor_lp)
                    if np_p is not None and np_p.is_file():
                        nor_bytes = index.read(nor_lp)
                spec_bytes = None
                if spec_lp:
                    sp_p = index.resolve(spec_lp)
                    if sp_p is not None and sp_p.is_file():
                        spec_bytes = index.read(spec_lp)
                pixels = _enhance_sd2_toon_albedo(raw, nor_bytes, spec_bytes, diff_alpha, _reflection_level(index))
                resources[name] = txr_format.build_png_txr(pixels.width, pixels.height, pixels.tobytes())
            else:
                with Image.open(io.BytesIO(raw)) as image:
                    pixels = image.convert("RGBA")
                    if authored and bake_tint and not (rgba[0] == rgba[1] == rgba[2]):
                        magnitude = max(max(rgba[:3]), 1e-6)
                        channels = pixels.split()
                        factors = [value / magnitude for value in rgba[:3]]
                        tinted = [channel.point([round(value * factor) for value in range(256)])
                                  for channel, factor in zip(channels[:3], factors)]
                        pixels = Image.merge("RGBA", (*tinted, channels[3]))
                    resources[name] = txr_format.build_png_txr(pixels.width, pixels.height, pixels.tobytes())
            texture_names[color_key] = name
        result.append(texture_names[color_key])
    return result, colours


def compile_candidate(
    root: Path, model_path: Path, motion_path: Path, plan: dict, native_template=None, *,
    source_index: AssetIndex | None = None,
) -> tuple[dict, dict[str, bytes]]:
    raw_model = model_path.read_bytes()
    raw_motion = motion_path.read_bytes()
    model = parse_mesh(raw_model)
    skeleton = parse_model_skeleton(raw_model)
    motion = parse_motion(raw_motion)
    if skeleton is None:
        raise ValueError("Candidate lacks a source model rig")
    scale = float(plan["scale"])
    if not 0.001 <= scale <= 10:
        raise ValueError("Scale is outside the supported range")
    prefix = plan["prefix"]
    if not re.fullmatch(r"[a-z0-9]{3,18}", prefix):
        raise ValueError("Use a private short native resource base name")
    resources: dict[str, bytes] = {}
    index = source_index if source_index is not None else AssetIndex(root)
    if index.root != root.resolve():
        raise ValueError("The asset index belongs to a different source client")
    native_material_colours = plan.get("native_material_colours", False)
    authored = (_xml_materials(index, plan["material_xml"], use_authored_ambient=native_material_colours)
                if plan.get("material_xml") else {})
    recoveries = resolve_missing_materials(model, authored, plan.get("material_name_aliases", {}),
                                           plan.get("embedded_diffuse_materials", []))
    paths, colours = _material_paths(model, index, resources, prefix, authored, bake_tint=not native_material_colours)
    binds = rest_to_native(skeleton, scale)
    clips = {clip.name: (clip, motion.skeletons[clip.skeleton_index], motion_path) for clip in motion.animations}
    for supplement in plan.get("shared_motions", []):
        supplemental_path = (root / supplement).resolve()
        if not supplemental_path.is_relative_to(root):
            raise ValueError("Shared motion path escapes the extracted client")
        supplemental_motion = parse_motion(supplemental_path.read_bytes())
        for clip in supplemental_motion.animations:
            clips.setdefault(clip.name, (clip, supplemental_motion.skeletons[clip.skeleton_index], supplemental_path))
    animations = []
    motion_receipts = []
    native_event_links = plan.get("native_event_links", {})
    native_events = {}
    template_hash = None
    if native_event_links:
        if native_template is None:
            raise ValueError("The selected original weapon events require a native template")
        template_path = plan["native_event_template"]
        template = native_template.read(template_path)
        template_hash = sha256(template).hexdigest()
        native_events = {entry.name: entry.events for entry in mod_format.parse(template).animations if entry.events}
    for action, source in plan["actions"].items():
        clip, clip_skeleton, clip_file = clips[source]
        clip_tracks, rejected = _collect_tracks(clip, clip_skeleton, skeleton, scale)
        native_animation = ani_format.build_ani(binds, clip_tracks)
        animation_bytes = ani_format.serialize_ani(native_animation)
        ani_path = f"anrs/{prefix}{len(animations):02d}.ani"
        resources[ani_path] = animation_bytes
        event_name = native_event_links.get(action)
        source_events = native_events[event_name] if event_name else None
        if source_events is not None and any(frame > native_animation.num_frames for frame, _ in source_events.frames):
            raise ValueError(f"Native event from {event_name!r} falls beyond the converted action")
        animations.append(mod_format.Animation(
            name=action, anim_file=ani_path.replace("/", chr(92)),
            events=source_events, events_flag=int(source_events is not None)))
        motion_receipts.append({
            "action": action, "source_clip": source, "path": ani_path,
            "source_asset": clip_file.relative_to(root).as_posix(), "unmapped_source_bones": rejected,
            "native_frame_event_source": event_name,
            "frames": native_animation.num_frames, "bones": len(native_animation.bones),
            "source_root_motion_tracks": [item.track.tag.decode("ascii") for item in clip.root_motion],
            "sha256": sha256(animation_bytes).hexdigest(),
        })
    basis = np.eye(4)
    basis[:3, :3] = AXIS * scale
    carrier = emit_rigid_model(
        model, binds, basis, paths, animations, material_colours=colours,
        attachment_aliases=plan.get("attachment_aliases"),
    )
    model_path_native = f"mdrs/{prefix}.mod"
    resources[model_path_native] = mod_format.serialize(carrier.carrier)
    decoded = mod_format.parse(resources[model_path_native])
    if mod_format.serialize(decoded) != resources[model_path_native]:
        raise ValueError("Native candidate failed the byte-exact model round trip")
    readback = compare_mesh(model, [bone.name for bone in skeleton.bones], decoded, scale)
    if not readback["all_body_parts_match"]:
        mismatches = [f"{row['joint']} / {row['source_material']}" for row in readback["parts"] if not row["matches"]]
        raise ValueError("Native candidate lost or changed source body geometry: " + ", ".join(mismatches))
    return {
        "stage": "appearance-and-motion-codec-candidate",
        "name": plan["name"],
        "source_unit_id": plan["source_unit_id"],
        "model_source": model_path.relative_to(root).as_posix(),
        "model_source_sha256": sha256(raw_model).hexdigest(),
        "animation_source": motion_path.relative_to(root).as_posix(),
        "animation_source_sha256": sha256(raw_motion).hexdigest(),
        "native_model": model_path_native,
        "authored_material_description": plan.get("material_xml"),
        **({"material_recoveries": recoveries} if recoveries else {}),
        "native_material_colours": native_material_colours,
        "native_weapon_event_template_sha256": template_hash,
        "attachment_aliases": plan.get("attachment_aliases", {}),
        "bones": len(skeleton.bones),
        "source_vertices": len(model.positions),
        "triangles": carrier.output_triangles,
        "approximate_deformation_triangles": carrier.approximate_faces,
        "unweighted_triangles": carrier.unweighted_faces,
        "native_motion_bindings": motion_receipts,
        "known_limitations": [
            "Rigid bone-parented rendering trial; mixed source weights are approximated per triangle.",
            "Authored diffuse palette is transferred to native material and texture channels. Runtime shader effects and decal bindings are pending.",
            "Only declared native weapon events are adapted. Root-motion gameplay and registration remain pending.",
        ],
        "resource_sha256": {key: sha256(value).hexdigest() for key, value in sorted(resources.items())},
    }, resources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native-template-client", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    root = args.root.resolve()
    model, motion = ((root / plan[key]).resolve() for key in ("model", "motion"))
    if not model.is_relative_to(root) or not motion.is_relative_to(root):
        raise ValueError("Candidate source path escapes the recovered client")
    native = None
    if args.native_template_client is not None:
        from owner.units.assets import Baseline
        native = Baseline(args.native_template_client)
    receipt, resources = compile_candidate(root, model, motion, plan, native)
    for path, data in resources.items():
        destination = args.output / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    (args.output / "candidate.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"name": receipt["name"], "resource_count": len(resources), "triangles": receipt["triangles"],
                      "approximate_deformation_triangles": receipt["approximate_deformation_triangles"],
                      "motions": len(receipt["native_motion_bindings"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
