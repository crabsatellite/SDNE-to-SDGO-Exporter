"""Extract particle layer and asset evidence from a source Vision effect."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
import math
import ntpath
from pathlib import Path
import re
import struct

import numpy as np
from owner.maps import ani_format, mod_format, txr_format
from PIL import Image

from .geometry_readback import compare_mesh
from .model import AXIS, parse_mesh
from .native_model import emit_rigid_model
from .roster import AssetIndex, normalize_resource_name, read_string


LAYER_HEADER = re.compile(rb"[\x0b\x0c][\x00\x01]")
RELATIVE_ASSET = re.compile(rb"(?:\.\.[\\/])+(?:textures|meshes|shaders)[\\/]", re.IGNORECASE)
VIS_PARTICLE_TOPOLOGY = ("Billboards", "StretchVelocity", "StretchFixLength", "RingWave", "Mesh", "Trail")


def _optional_string(data: bytes, offset: int) -> tuple[str, int]:
    if struct.unpack_from("<i", data, offset)[0] == -1:
        return "", offset + 4
    value, end = read_string(data, offset)
    if value and not value.isprintable():
        raise ValueError("Particle layer string contains control characters")
    return value, end


def _resolve_relative(index: AssetIndex, source: str, link: str) -> dict:
    path = ntpath.normpath(ntpath.join(ntpath.dirname(source), link))
    return index.describe(normalize_resource_name(path))


class _LayerReader:
    def __init__(self, data: bytes, offset: int, end: int):
        self.data = data
        self.offset = offset
        self.end = end

    def take(self, layout: str) -> tuple:
        wire = struct.Struct("<" + layout)
        if wire.size > self.end - self.offset:
            raise ValueError("Particle field extends past its layer")
        values = wire.unpack_from(self.data, self.offset)
        self.offset += wire.size
        if any(isinstance(value, float) and not math.isfinite(value) for value in values):
            raise ValueError("Nonfinite particle parameter")
        return values

    def stochastic(self) -> dict:
        average, variation = self.take("2f")
        return {"average": average, "variation": variation}

    def string(self) -> str:
        value, limit = _optional_string(self.data, self.offset)
        if limit > self.end:
            raise ValueError("Particle string extends past its layer")
        self.offset = limit
        return value

    def curve(self, colour: bool = False) -> dict | None:
        count, = self.take("h")
        if count == 0:
            return None
        authored = self.take("B")[0] if count < 0 else 0
        count = abs(count)
        if authored == 0:
            values = self.take(f"{count}{'I' if colour else 'f'}")
            return {"lookup_count": count, "colour_words" if colour else "samples": values}
        if authored != 1:
            raise ValueError("Unsupported Vision lookup curve encoding")
        channels = []
        for _ in range(4 if colour else 1):
            version, length = self.take("Bi")
            if version != 0 or not 0 <= length <= (self.end - self.offset) // 24:
                raise ValueError("Unsupported Vision control-point curve")
            points = [self.take("6f") for _ in range(length)]
            low, high, lookup = self.take("2fi")
            channels.append({"points": points, "range": (low, high), "inner_lookup_count": lookup})
        return {"lookup_count": count, "authored_channels": channels}


def inspect_layer_dynamics(raw: bytes, start: int, end: int, descriptor_version: int) -> dict:
    """Read the v11 or v12 descriptor fields and emitter prefix, up to the bitmap."""
    wire = _LayerReader(raw, start, end)
    blend, columns, rows, used_frames = wire.take("4i")
    smooth, random_frame, foreground, handle_when_visible = wire.take("4B")
    aspect, field_4c = wire.take("fi")
    group_lifetime = wire.stochastic()
    timescale = wire.stochastic()
    sort_key, = wire.take("i")
    delay = wire.stochastic()
    center = wire.take("2f")
    bounds = wire.take("8f")
    inflate, depth, colour, scene = wire.take("2fIf")
    _, field_9c, repeat_on_destroy, soft = wire.take("4B")
    mask, _, _, fade_mode, fade_start, fade_end, render_order = wire.take("i2Ii2fi")
    color_curve, size_curve, animation_curve = wire.curve(colour=True), wire.curve(), wire.curve()
    animation_mode, = wire.take("i")
    particle_lifetime, animation_time, speed, start_size, growth = (wire.stochastic() for _ in range(5))
    rotation_mode, = wire.take("i")
    initial_angle, rotation_speed = wire.take("2f"), wire.take("2f")
    rotation_curve = wire.curve()
    rotation_duration, random_rotation, gravity_inertia, local_space, use_transform = wire.take("f4B")
    friction, = wire.take("f")
    gravity = wire.take("4f")
    inertia = wire.stochastic()
    constraint_mask, emitter_speed = wire.take("If")
    new_particle_count = wire.stochastic()
    child_group = wire.string()
    copy_flags, = wire.take("i")
    distortion, size_multiplier_enabled, plane_aligned, use_center = wire.take("4B")
    fixed_length, speed_multiplier = wire.stochastic(), wire.stochastic()
    size_multiplier = wire.take("4f")
    trail_overlap, has_normal = wire.take("fB")
    normal, field_19c, field_1a8 = (wire.take("4f") for _ in range(3))
    normal_w, axis_space = wire.take("fb")
    far_clip = wire.take("f")[0] if descriptor_version == 12 else None
    emitter_start = wire.offset
    emitter_version, shape, *dimensions = wire.take("Bi4f")
    if emitter_version not in (1, 2):
        raise ValueError(f"Unsupported Vision emitter version {emitter_version}")
    angle_20, angle_24, cone_mode = wire.take("2fi")
    frequency, fixed_count, startup_fill = (wire.stochastic() for _ in range(3))
    count_time, random_count_offset, field_49 = wire.take("f2B")
    field_4c, count_phase_54, count_phase_58 = wire.take("3f")
    count_curve = wire.curve()
    return {
        "decoded_byte_range": [start, wire.offset],
        "bitmap_and_extensions": {"offset": wire.offset, "bytes": end - wire.offset,
                                   "sha256": sha256(raw[wire.offset:end]).hexdigest()},
        "emitter": {"offset": emitter_start, "version": emitter_version, "shape_id": shape,
                    "dimensions_wire": dimensions, "cone_angle": [angle_24, angle_20], "cone_mode": cone_mode,
                    "frequency": frequency, "fixed_particle_count": fixed_count, "startup_fill_percentage": startup_fill,
                    "count_curve": count_curve, "count_curve_time": count_time, "random_count_offset": bool(random_count_offset),
                    "count_phase_wire": [count_phase_54, count_phase_58], "unlabeled_fields": {"0x49": field_49, "0x4c": field_4c}},
        "texture_animation": {"transparency": blend, "atlas": [columns, rows], "used_frames": used_frames,
                              "aspect": aspect, "center": center, "use_center": bool(use_center),
                              "mode": animation_mode, "time": animation_time, "smooth": bool(smooth),
                              "start_random_frame": bool(random_frame), "curve": animation_curve},
        "lifecycle": {"group_lifetime": group_lifetime, "timescale": timescale, "delay": delay,
                      "particle_lifetime": particle_lifetime, "repeat_on_destroy": bool(repeat_on_destroy),
                      "new_particle_count": new_particle_count, "child_group": child_group, "copy_flags": copy_flags},
        "lighting": {"modcolor_wire_u32": colour, "apply_scene_brightness": scene, "color_curve": color_curve},
        "visibility": {"sort_key": sort_key, "bounds_wire": bounds, "dynamic_inflate_interval": inflate,
                       "depth_offset": depth, "soft_particles": bool(soft), "always_in_foreground": bool(foreground),
                       "handle_when_visible": bool(handle_when_visible), "filter_mask": mask,
                       "fade_mode": fade_mode, "fade_start": fade_start, "fade_end": fade_end,
                       "render_order": render_order, "far_clip": far_clip},
        "motion": {"speed": speed, "friction": friction, "gravity_wire": gravity, "inertia": inertia,
                   "gravity_inertia": bool(gravity_inertia), "local_space": bool(local_space),
                   "use_transform_curve": bool(use_transform), "constraint_mask": constraint_mask,
                   "emitter_speed": emitter_speed},
        "size": {"start": start_size, "growth": growth, "curve": size_curve, "distortion": bool(distortion),
                 "size_multiplier_enabled": bool(size_multiplier_enabled), "plane_aligned": bool(plane_aligned),
                 "fixed_length": fixed_length, "speed_multiplier": speed_multiplier,
                 "multiplier": size_multiplier, "trail_overlap": trail_overlap},
        "rotation": {"mode": rotation_mode, "initial_angle": initial_angle, "speed": rotation_speed,
                     "curve_duration": rotation_duration, "random_curve_offset": bool(random_rotation),
                     "curve": rotation_curve, "has_normal": bool(has_normal), "normal_wire": normal,
                     "normal_w": normal_w, "axis_space": axis_space},
        "unlabeled_fields": {"0x4c": field_4c, "0x9c": field_9c, "0x19c": field_19c, "0x1a8": field_1a8},
    }


def inspect_particle(index: AssetIndex, logical_name: str, *, include_dynamics: bool = False,
                     resolve_resources: bool = True) -> dict:
    """Validate supported descriptor prefixes against the source layer count.

    Dynamics are optional. When requested, keep the still-undecoded bitmap
    and trailing fields hash-bound without inferring their serialized layout.
    """
    source = normalize_resource_name(logical_name)
    if source.endswith(".xml"):
        source = source[:-4] + ".vpfx"
    if not source.endswith(".vpfx"):
        raise ValueError("Expected an XML particle resource or its VPFX replacement")
    raw = index.read(source)
    archive_version, file_version, layer_count = struct.unpack_from("<IBI", raw)
    if (archive_version, file_version) != (31, 0) or layer_count > (len(raw) - 9) // 30:
        raise ValueError("Unsupported source VPFX header")

    layers = []
    for match in LAYER_HEADER.finditer(raw, 9):
        offset = match.start() + 2
        try:
            name, offset = _optional_string(raw, offset)
            description, offset = _optional_string(raw, offset)
            render_type = raw[offset]
            offset += 1
            if not name or not 0 <= render_type <= 12:
                continue
            fields = {}
            for field in (0x30, 0x20, 0x24, 0x28, 0x2C):
                value, offset = _optional_string(raw, offset)
                if value:
                    fields[f"{field:#x}"] = value
            if not fields or any(not RELATIVE_ASSET.match(path.encode("utf-8")) for path in fields.values()):
                continue
        except (ValueError, IndexError, struct.error):
            continue
        layers.append({"name": name, "description": description, "render_type": render_type,
                       "descriptor_version": raw[match.start()],
                       "enabled": raw[match.start() + 1] == 1, "file_offset": match.start(),
                       "prefix_end": offset, "resource_fields": fields})
    if len(layers) != layer_count or (layer_count and layers[0]["file_offset"] != 9):
        raise ValueError("VPFX descriptor headers did not match the authored layer count")

    for number, layer in enumerate(layers):
        start = layer["file_offset"]
        end = layers[number + 1]["file_offset"] if number + 1 < len(layers) else len(raw)
        references = set(layer["resource_fields"].values())
        for match in RELATIVE_ASSET.finditer(raw, layer["prefix_end"], end):
            try:
                name, limit = _optional_string(raw, match.start() - 4)
            except (ValueError, struct.error):
                continue
            if limit <= end and name and name.casefold().endswith((".dds", ".vm", ".vmesh", ".shaderlib")):
                references.add(name)
        layer["resource_references"] = (
            [_resolve_relative(index, source, path) for path in sorted(references)] if resolve_resources else []
        )
        layer["bytes_to_next_layer_or_file_end"] = end - start
        layer["sha256_to_next_layer_or_file_end"] = sha256(raw[start:end]).hexdigest()
        if include_dynamics:
            kind = layer["render_type"]
            layer["topology"] = VIS_PARTICLE_TOPOLOGY[kind] if kind < len(VIS_PARTICLE_TOPOLOGY) else None
            layer["dynamics"] = inspect_layer_dynamics(raw, layer["prefix_end"], end, layer["descriptor_version"])
    return {"original_logical_name": logical_name, "packed_asset": index.describe(source),
            "archive_version": archive_version, "layer_count": layer_count, "layers": layers}


def build_texture_resources(index: AssetIndex, effects: dict) -> tuple[dict[str, bytes], dict]:
    """Carry the original particle sprites into native TXRs without editing their pixels."""
    sources = {}
    for effect in effects.values():
        for layer in effect["layers"]:
            for resource in layer["resource_references"]:
                logical = resource["logical_path"]
                if logical.endswith(".dds"):
                    sources[logical] = resource
    output, receipts = {}, {}
    for logical, source in sorted(sources.items()):
        if not source.get("asset_path"):
            receipts[logical] = {"status": "unresolved-source-texture", "source": source}
            continue
        raw = index.read(logical)
        if sha256(raw).hexdigest() != source["decoded_sha256"]:
            raise ValueError(f"Source particle texture changed: {logical}")
        with Image.open(io.BytesIO(raw)) as texture:
            rgba = texture.convert("RGBA")
        pixels = rgba.tobytes()
        native = txr_format.build_png_txr(rgba.width, rgba.height, pixels)
        if issues := txr_format.validate(txr_format.parse(native)):
            raise ValueError(f"Invalid native texture {logical}: {issues}")
        with Image.open(io.BytesIO(native)) as restored:
            if restored.size != rgba.size or restored.convert("RGBA").tobytes() != pixels:
                raise ValueError(f"Native texture did not preserve source RGBA: {logical}")
        destination = f"txrs/sd2fx{source['decoded_sha256'][:16]}.txr"
        if destination in output and output[destination] != native:
            raise ValueError(f"Particle texture path collision: {destination}")
        output[destination] = native
        receipts[logical] = {"status": "native-texture-readback", "source": source, "path": destination,
                             "width": rgba.width, "height": rgba.height, "rgba_sha256": sha256(pixels).hexdigest(),
                             "native_sha256": sha256(native).hexdigest()}
    return output, receipts


def build_mesh_resources(index: AssetIndex, effects: dict, texture_receipts: dict) -> tuple[dict[str, bytes], dict]:
    """Carry single-material particle meshes and their original UV mapping into native MODs."""
    resources, meshes, layers = {}, {}, []
    basis = np.eye(4)
    basis[:3, :3] = AXIS
    rig = [ani_format.SkeletonBone(name="NULL", parent=-1, translation=(0.0, 0.0, 0.0),
                                 rotation=(0.0, 0.0, 0.0, 1.0))]
    for effect_name, effect in effects.items():
        for layer in effect["layers"]:
            if layer["topology"] != "Mesh":
                continue
            fields = layer["resource_fields"]
            model = _resolve_relative(index, effect["packed_asset"]["logical_path"], fields["0x30"])
            texture = _resolve_relative(index, effect["packed_asset"]["logical_path"], fields["0x20"])
            path = model["logical_path"]
            sprite = texture_receipts.get(texture["logical_path"], {})
            if (not path.endswith(".vmesh") or not model.get("asset_path") or
                    sprite.get("status") != "native-texture-readback"):
                raise ValueError(f"Particle mesh or diffuse texture is unresolved: {effect_name}/{layer['name']}")
            key = model["decoded_sha256"], texture["decoded_sha256"]
            if key not in meshes:
                raw = index.read(path)
                if sha256(raw).hexdigest() != key[0]:
                    raise ValueError(f"Source particle mesh changed: {path}")
                mesh = parse_mesh(raw)
                if mesh.weights is not None or len(mesh.materials) != 1:
                    raise ValueError(f"Expected one static particle material in {path}")
                carrier = emit_rigid_model(mesh, rig, basis, [sprite["path"]], ()).carrier
                data = mod_format.serialize(carrier)
                readback = mod_format.parse(data)
                report = compare_mesh(mesh, ["NULL"], readback, 1)
                if (not report["all_body_parts_match"] or mod_format.serialize(readback) != data or
                        readback.kudiz_materials[0].textures[0].replace("\\", "/") != sprite["path"]):
                    raise ValueError(f"Particle mesh readback changed its faces or texture: {path}")
                native = f"mdrs/sd2fx{sha256(''.join(key).encode('ascii')).hexdigest()[:16]}.mod"
                if native in resources and resources[native] != data:
                    raise ValueError(f"Particle mesh path collision: {native}")
                resources[native] = data
                meshes[key] = {"path": native, "sha256": sha256(data).hexdigest(), "source": model,
                               "diffuse_texture": sprite["path"], "triangles": report["source_faces"]}
            layers.append({"effect": effect_name, "layer": layer["name"], "source_offset": layer["file_offset"],
                           "mesh": meshes[key]["path"]})
    return resources, {"models": list(meshes.values()), "layers": layers,
                       "scope": "Native mesh geometry and source diffuse pixels. Effect placement, animation and blending are pending."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_client", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("effect", nargs="+")
    output_mode = parser.add_mutually_exclusive_group()
    output_mode.add_argument("--texture-output", type=Path, help="new directory for exact native sprite textures")
    output_mode.add_argument("--mesh-output", type=Path, help="new directory for native particle meshes and their textures")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.source_client.resolve()):
        parser.error("Choose a new evidence file outside the source client")
    index = AssetIndex(args.source_client)
    effects = {name: inspect_particle(index, name, include_dynamics=True) for name in args.effect}
    evidence = {"effects": effects}
    resource_output = args.texture_output or args.mesh_output
    if resource_output is not None:
        target = resource_output.resolve()
        if target.exists() or target.is_relative_to(args.source_client.resolve()):
            parser.error("Choose a new texture directory outside the source client")
        textures, evidence["native_textures"] = build_texture_resources(index, effects)
        resources = textures
        if args.mesh_output is not None:
            meshes, evidence["native_meshes"] = build_mesh_resources(index, effects, evidence["native_textures"])
            resources = textures | meshes
            print(f"Verified {len(meshes)} native particle meshes")
        for path, data in resources.items():
            destination = target / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        print(f"Verified {len(textures)} native sprite textures")
    args.output.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Decoded {sum(effect['layer_count'] for effect in effects.values())} layers in {len(effects)} effects")


if __name__ == "__main__":
    main()
