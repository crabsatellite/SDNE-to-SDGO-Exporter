"""Project uniformly emissive SDNE materials onto the first-gen emissive path."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

from PIL import Image

from owner.maps import mod_format

from .attachments import read_resources
from .model import parse_mesh
from .reflection import apply_source_reflection
from .rendering import _project_path
from .roster import AssetIndex


def emissive_colour(diffuse: tuple, intensity: float, alpha: int) -> tuple:
    """Compress an authored emissive colour into native LDR without changing hue."""
    if len(diffuse) != 4 or any(not 0 <= c <= 1 for c in diffuse):
        raise ValueError("Invalid source diffuse colour")
    if not math.isfinite(intensity) or intensity < 0 or not 0 <= alpha <= 255:
        raise ValueError("Invalid source emission")
    colour = tuple(c * (intensity * alpha / 255) for c in diffuse[:3])
    maximum = max(1.0, *colour)
    return tuple(c / maximum for c in colour) + (diffuse[3],)


def authored_slots(model: mod_format.ModFile, index: AssetIndex, parts: list[tuple[bytes, str]]) -> list:
    layouts = [(parse_mesh(raw).material_names, path) for raw, path in parts]
    if sum(max(10, len(names)) for names, _ in layouts) != len(model.materials):
        raise ValueError("Source part material layout does not match the carrier")
    if len(model.materials) != len(model.kudiz_materials):
        raise ValueError("Unpaired native material tables")
    slots = []
    base = 0
    for names, path in layouts:
        raw = index.read(path)
        if b"<!DOCTYPE" in raw.upper() or b"<!ENTITY" in raw.upper():
            raise ValueError("External material XML entities are unsupported")
        elements = {element.attrib["name"]: element
                    for element in ET.fromstring(raw).findall("./Materials/Material")}
        for local, name in enumerate(names):
            source = elements[name]
            shader = source.find("Shader")
            if shader is not None:
                values = dict(pair.split("=", 1) for pair in shader.get("paramstring", "").split(";") if "=" in pair)
                slots.append((base + local, path, source, shader, values))
        base += max(10, len(names))
    return slots


def apply_emission(model: mod_format.ModFile, index: AssetIndex, slots: list) -> list[dict]:
    """Apply the native eye-lamp treatment to unmasked source emitters only."""
    receipts = []
    updates = []
    for slot, path, source, shader, values in slots:
        if shader.get("effect") != "CubemapEmissive":
            continue
        name = source.attrib["name"]
        diffuse = tuple(float(x) for x in values["MaterialDiffuse"].split(","))
        intensity = float(values["EmissiveIntensity"])
        texture = _project_path(index, source.attrib["diffuse"], path)
        with Image.open(io.BytesIO(index.read(texture))) as image:
            lower, upper = image.convert("RGBA").getchannel("A").getextrema()
        entry = {"slot": slot, "authored_material": name, "source_xml": path,
                 "source_diffuse_texture": texture, "source_intensity": intensity,
                 "source_alpha_range": [lower, upper]}
        if lower != upper or upper == 0 or intensity == 0:
            entry["status"] = "native uniform emission not applied"
        else:
            colour = emissive_colour(diffuse, intensity, upper)
            for target in (model.materials[slot], model.kudiz_materials[slot]):
                if not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(target.diffuse, diffuse, strict=True)):
                    raise ValueError(f"Source colour and carrier slot disagree: {slot} ({name})")
                if any(target.emissive[:3]):
                    raise ValueError(f"Carrier already has an emissive value at slot {slot}")
                updates.append((target, colour))
            entry.update(status="native emissive material", native_emissive=list(colour))
        receipts.append(entry)
    for target, colour in updates:
        # The stock first-gen Freedom eye/camera materials use RGB emissive
        # with the three direct lighting terms zero.
        target.diffuse = target.ambient = target.specular = (0.0, 0.0, 0.0, colour[3])
        target.emissive = colour
    return receipts


def apply_body_emission(model: mod_format.ModFile, index: AssetIndex, draft: dict) -> list[dict]:
    """Apply source body emission while preserving the mounted weapons' material slots."""
    source = (index.root / draft["model_source"]).resolve()
    if not source.is_relative_to(index.root):
        raise ValueError("Source body path escapes the client")
    body = source.read_bytes()
    if sha256(body).hexdigest() != draft["model_source_sha256"]:
        raise ValueError("Source body changed since the carrier was built")
    count = max(10, len(parse_mesh(body).material_names))
    geometry = [node for node in model.nodes if node.name.startswith("sd2_mesh_") and node.mesh is not None]
    if not geometry or any(group.material >= count for node in geometry for group in node.mesh.groups):
        raise ValueError("The native body material slots do not match the source layout")
    body_view = replace(model, materials=model.materials[:count], kudiz_materials=model.kudiz_materials[:count])
    slots = authored_slots(body_view, index, [(body, draft["authored_material_description"])])
    return apply_emission(body_view, index, slots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_client", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("weapon_coverage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-reflection", action="store_true",
                        help="also bake a static approximation of the source masked environment reflection")
    args = parser.parse_args()
    source, output = args.candidate.resolve(), args.output.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Write the lighting candidate separately from the input")
    if output.exists():
        parser.error("Choose a new output directory for the lighting candidate")
    manifest = json.loads((source / "candidate.json").read_bytes())
    if not manifest.get("native_material_colours"):
        raise ValueError("Emission projection requires a carrier with authored material colours")
    index = AssetIndex(args.source_client)
    body_path = (index.root / manifest["model_source"]).resolve()
    if not body_path.is_relative_to(index.root):
        raise ValueError("Source model escapes the archive")
    body = body_path.read_bytes()
    if sha256(body).hexdigest() != manifest["model_source_sha256"]:
        raise ValueError("Source body changed since the carrier was built")
    parts = [(body, manifest["authored_material_description"])]
    weapons = json.loads(args.weapon_coverage.read_bytes())["compiled"]
    for attachment in manifest.get("source_weapon_attachments", []):
        part, = weapons[str(attachment["source_weapon_id"])]["models"]
        compiled = part["source_model"]
        authored = part["source_materials"]
        for asset in (compiled, authored):
            if index.describe(asset["logical_path"]).get("decoded_sha256") != asset["decoded_sha256"]:
                raise ValueError(f"Source attachment changed: {asset['logical_path']}")
        parts.append((index.read(compiled["logical_path"]), authored["logical_path"]))
    resources = read_resources(source, manifest["resource_sha256"])
    native = manifest["native_model"]
    model = mod_format.parse(resources[native])
    slots = authored_slots(model, index, parts)
    receipt = apply_emission(model, index, slots)
    if args.source_reflection:
        manifest["native_static_reflection"] = {
            "scope": "Source mask and solid-angle cubemap average, before native diffuse lighting",
            "materials": apply_source_reflection(model, index, slots, resources, native),
        }
    encoded = mod_format.serialize(model)
    if mod_format.validate(mod_format.parse(encoded)):
        raise ValueError("Emission candidate failed the native format readback")
    manifest["native_emission"] = {"input_model_sha256": sha256(resources[native]).hexdigest(), "slots": receipt}
    resources[native] = encoded
    manifest["resource_sha256"] = {path: sha256(data).hexdigest() for path, data in resources.items()}
    for name, payload in resources.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    (output / "candidate.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
