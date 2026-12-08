"""Record the authored SDNE material, shader and texture dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
from xml.etree import ElementTree

from .inventory import unpack_tripack
from .roster import AssetIndex


RENDER_LIBRARY = "Shaders/TriRendering.ShaderLib"
CUBEMAP_LIBRARY = "Shaders/TriCubemap.ShaderLib"
PASS_HEADER = re.compile(r"(?m)^(SHADER|EFFECT) ([^\r\n{]+) \{")
STAGE_SOURCE = re.compile(r"(vs|ps)_sourcecode=\$SOURCECODETAG\{(.*?)\}\$SOURCECODETAG", re.S)
EDGE_CLASS_NAME = b"TriPostProcessEdgeline"
EDGE_CLASS_TAG = struct.pack("<H", len(EDGE_CLASS_NAME)) + EDGE_CLASS_NAME
EDGE_FIELDS = struct.Struct("<BBff")


def read_scene_edge_settings(payload: bytes) -> dict:
    """Read a serialized TriPostProcessEdgeline record from a VBIN scene."""
    if payload[:4] != b"VBIN" or payload[12:16] != b"ENCS":
        raise ValueError("Expected a compiled SDNE scene")
    offset = payload.find(EDGE_CLASS_TAG)
    if offset < 0:
        return {"status": "no named edge component"}
    if payload.find(EDGE_CLASS_TAG, offset + len(EDGE_CLASS_TAG)) >= 0:
        raise ValueError("Expected one named TriPostProcessEdgeline class record")
    length_offset = offset + len(EDGE_CLASS_TAG)
    fields_start = length_offset + 4
    if fields_start > len(payload):
        raise ValueError("Truncated edge component length")
    size, = struct.unpack_from("<I", payload, length_offset)
    fields_end = fields_start + size
    if fields_end > len(payload):
        raise ValueError("Truncated edge component payload")
    fields = payload[fields_start:fields_end]
    result = {"class_tag_offset": offset, "payload_offset": fields_start,
              "payload_size": size, "payload_hex": fields.hex()}
    if len(fields) != EDGE_FIELDS.size:
        return result | {"status": "unresolved payload size"}
    version, enabled, start, width = EDGE_FIELDS.unpack(fields)
    if version != 0 or enabled not in (0, 1) or not math.isfinite(start) or not math.isfinite(width) or width <= 0:
        return result | {"status": "unresolved field values"}
    return result | {"status": "decoded", "version": version, "enabled": bool(enabled),
                     "start_z": start, "width_z": width}


def shader_evidence(text: str) -> dict:
    """Read effect routing and source-backed pass capabilities from a VSL library."""
    headers = list(PASS_HEADER.finditer(text))
    effects = {}
    passes = {}
    for number, start in enumerate(headers):
        end = headers[number + 1].start() if number + 1 < len(headers) else len(text)
        block = text[start.end():end]
        label = start[2]
        if start[1] == "EFFECT":
            techniques = []
            for entry in re.finditer(r'TECHNIQUE\s+"([^"]+)"\s*\{(.*?)\}', block, re.S):
                names = re.search(r"\bpasses\s*=([^;]+);", entry[2])
                tags = re.search(r'inclusionTags\s*=\s*"([^"]*)"', entry[2])
                techniques.append({"name": entry[1],
                                   "passes": re.findall(r'"([^"]+)"', names[1]) if names else [],
                                   "inclusion_tags": tags[1].split(";") if tags else []})
            effects[label] = techniques
        else:
            source = dict(STAGE_SOURCE.findall(block))
            pixel = source.get("ps", "")
            target = re.search(r"ps_mintarget\s*=\s*([^;]+)", block)
            passes[label] = {
                "pixel_source_sha256": sha256(pixel.encode("utf-8")).hexdigest() if pixel else None,
                "pixel_target": target[1] if target else None,
                "samplers": re.findall(r'samplername\s*=\s*"([^"]+)"', block),
                "light_grid_calculation": "GetLightGridSpec_WS(" in pixel,
                "reflection_cubemap_lookup": "vTexCUBE( Cubemap," in pixel,
                "light_grid_permutation_defined": bool(re.search(r"#define PERMUTATION_LIGHTGRID\s*$", pixel, re.M)),
                "normal_and_depth_sampled": all(f"vTex2D({name}" in pixel
                                                for name in ("NormalTexture", "DepthTexture")),
                "edge_mask_modulates_scene": "diffuse * edge" in pixel and "vTex2D(EdgeTexture" in pixel,
            }
    if not effects or not passes:
        raise ValueError("Shader library has no readable effects or passes")
    return {"effects": effects, "passes": passes}


def _project_path(index: AssetIndex, value: str, material_path: str) -> str:
    path = value.replace("\\", "/")
    if not path.startswith("../"):
        return path
    parent = PurePosixPath(material_path.replace("\\", "/")).parent.parent.parts
    parts = path.split("/")
    levels = next(number for number, part in enumerate(parts) if part != "..")
    tail = parts[levels:]
    if levels <= len(parent):
        relative = "/".join([*parent[:len(parent) - levels], *tail])
        if index.resolve(relative):
            return relative
    # Some exported companion XML files retain a relative prefix from the
    # original editor tree. The recovery index still resolves their project
    # resource at the canonical path, also used by the material converter.
    return "/".join(tail)


def build_render_evidence(index: AssetIndex, roster: dict) -> dict:
    @cache
    def library(name: str) -> dict:
        asset = index.describe(name)
        if not asset["asset_path"]:
            return {"asset": asset}
        return {"asset": asset, **shader_evidence(index.read(name).decode("utf-8"))}

    @cache
    def material(path: str) -> list[dict]:
        data = index.read(path)
        if b"<!DOCTYPE" in data.upper() or b"<!ENTITY" in data.upper():
            raise ValueError("External XML entities are unsupported")
        result = []
        for entry in ElementTree.fromstring(data).findall("./Materials/Material"):
            shader = entry.find("Shader")
            name = _project_path(index, shader.get("library", ""), path) if shader is not None else ""
            params = dict(pair.split("=", 1) for pair in shader.get("paramstring", "").split(";")
                          if "=" in pair) if shader is not None else {}
            effect = shader.get("effect", "") if shader is not None else ""
            mode = entry.get("Lighting", "")
            data = library(name.casefold()) if name else {}
            candidates = data.get("effects", {}).get(effect, [])
            declared = [t["name"] for t in candidates if mode.upper() in t["inclusion_tags"]]
            result.append({
                "name": entry.attrib["name"], "lighting": mode, "shader_library": name, "effect": effect,
                "lighting_technique_candidates": declared,
                "material_diffuse": params.get("MaterialDiffuse"), "material_ambient": params.get("MaterialAmbient"),
                "diffuse_alpha": params.get("DiffuseAlpha"), "emissive_intensity": params.get("EmissiveIntensity"),
                "maps": {key: _project_path(index, value, path) for key in ("diffuse", "normalmap", "specularmap")
                         if (value := entry.get(key))},
                "cubemap": params.get("Cubemap"),
            })
        return result

    units = {}
    library_names = {RENDER_LIBRARY.casefold(), CUBEMAP_LIBRARY.casefold()}
    for unit in roster["unit_rows"]:
        items = {}
        for model in unit.get("prefab_models", []):
            desc = model.get("materials", {})
            if not desc or not desc.get("asset_path"):
                continue
            path = desc["logical_path"]
            if index.describe(path).get("decoded_sha256") != desc["decoded_sha256"]:
                raise ValueError(f"Authored material changed after inventory: {path}")
            items[path] = {"materials": material(path), "source_sha256": desc["decoded_sha256"]}
            library_names.update(entry["shader_library"].casefold() for entry in material(path)
                                 if entry["shader_library"])
        units[unit["unit_id"]] = items
    return {"scope": "Shipped material configuration and available shader passes; scene activation unobserved",
            "libraries": {name: library(name) for name in sorted(library_names)}, "units": units}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_client", type=Path)
    parser.add_argument("inventory", type=Path, help="roster JSON")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_bytes())
    index = AssetIndex(args.source_client)
    audit = build_render_evidence(index, inventory)
    args.output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
