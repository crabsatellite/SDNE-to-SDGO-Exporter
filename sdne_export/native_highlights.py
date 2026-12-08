"""Replace provisional model highlights with an explicit stock first-generation reference."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

from owner.maps import mod_format
from owner.units.assets import Baseline
from owner.units.codec import decode_unit

from .attachments import read_resources


def replace_provisional_highlights(raw: bytes, stock: bytes, material_index: int) -> tuple[bytes, list[int]]:
    model = mod_format.parse(raw)
    original = mod_format.parse(stock)
    if (len(model.materials) != len(model.kudiz_materials)
            or len(original.materials) != len(original.kudiz_materials)):
        raise ValueError("Expected aligned first-generation material tables")
    active = {group.material for node in original.nodes if node.mesh for group in node.mesh.groups}
    if material_index not in active:
        raise ValueError("The highlight reference must be a visible stock material")
    plate = original.materials[material_index]
    override = original.kudiz_materials[material_index]
    if plate.power <= 0 or (plate.specular, plate.power) != (override.specular, override.power):
        raise ValueError("The stock material does not supply a consistent native highlight")

    originals = {}
    for index, pair in enumerate(zip(model.materials, model.kudiz_materials, strict=True)):
        if all(mat.power == 0 and all(math.isclose(value, 0.9, abs_tol=1e-6) for value in mat.specular[:3])
               for mat in pair):
            originals[index] = [(mat.specular, mat.power) for mat in pair]
            for mat in pair:
                mat.specular, mat.power = plate.specular, plate.power
    if not originals:
        return raw, []

    encoded = mod_format.serialize(model)
    readback = mod_format.parse(encoded)
    if mod_format.validate(readback) or mod_format.serialize(readback) != encoded:
        raise ValueError("The highlight candidate failed native format readback")
    for index, previous in originals.items():
        for target, (specular, power) in zip((readback.materials[index], readback.kudiz_materials[index]),
                                             previous, strict=True):
            target.specular, target.power = specular, power
    if mod_format.serialize(readback) != raw:
        raise ValueError("The comparison changed model bytes beyond the native highlights")
    return encoded, sorted(originals)


def adapt_candidate(candidate: Path, stock: bytes, unit: int, material: int) -> tuple[dict, dict[str, bytes]]:
    manifest = json.loads((candidate / "candidate.json").read_bytes())
    resources = read_resources(candidate, manifest["resource_sha256"])
    model_path = manifest["native_model"]
    before = resources[model_path]
    encoded, slots = replace_provisional_highlights(before, stock, material)
    resources[model_path] = encoded
    manifest["native_highlight_reference"] = {
        "reference_unit": unit, "reference_material": material,
        "reference_model_sha256": sha256(stock).hexdigest(), "changed_slots": slots,
        "model_sha256_before": sha256(before).hexdigest(), "model_sha256_after": sha256(encoded).hexdigest(),
    }
    manifest["resource_sha256"] = {name: sha256(raw).hexdigest() for name, raw in sorted(resources.items())}
    return manifest, resources


def write_candidate(output: Path, manifest: dict, resources: dict[str, bytes]) -> None:
    for name, raw in resources.items():
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    (output / "candidate.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("native_client", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-unit", type=int, required=True)
    parser.add_argument("--reference-material", type=int, required=True)
    parser.add_argument("--batch", action="store_true", help="apply the stock reference to each candidate subdirectory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve()) for path in (args.candidate, args.native_client)):
        parser.error("Choose a new output directory outside the input trees")
    native = Baseline(args.native_client)
    unit = decode_unit(native.record("unit", args.reference_unit))["client"]
    stock = native.read(unit["model_path"])
    if not args.batch:
        manifest, resources = adapt_candidate(args.candidate, stock, args.reference_unit, args.reference_material)
        if not manifest["native_highlight_reference"]["changed_slots"]:
            parser.error("The candidate has no matching provisional highlights")
        write_candidate(output, manifest, resources)
        return

    candidates = sorted(args.candidate.glob("*/candidate.json"))
    if not candidates:
        parser.error("The batch input contains no candidate subdirectories")
    rows = []
    for path in candidates:
        manifest, resources = adapt_candidate(path.parent, stock, args.reference_unit, args.reference_material)
        identity = manifest["source_unit_id"]
        if path.parent.name != str(identity):
            raise ValueError(f"Candidate directory and source identity disagree: {path.parent}")
        write_candidate(output / str(identity), manifest, resources)
        rows.append({"source_unit_id": identity, **manifest["native_highlight_reference"]})
    coverage = {"scope": "Native MOD readback only. Original diffuse, textures and motions are unchanged.",
                "source_model_path": unit["model_path"], "unit_rows": rows}
    (output / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
