"""Keep authored unit surfaces out of the first-generation decal slots."""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from owner.maps import mod_format


DECAL_SLOTS = frozenset({7, 8, 9})


def route(raw: bytes) -> tuple[bytes, list[dict]]:
    model = mod_format.parse(raw)
    if not any(node.mesh and node.name.startswith("sd2_mesh_") for node in model.nodes):
        return raw, []
    if mod_format.validate(model) or len(model.materials) != len(model.kudiz_materials):
        raise ValueError("Authored unit has invalid or unpaired native materials")
    original_offsets = [action.end_offset for action in model.animations]
    # Animation entries store absolute end offsets. Adding materials shifts all
    # of them, and older drafts can already contain offsets from a previous rig.
    for action in model.animations:
        action.end_offset = None
    affected = Counter()
    for node in model.nodes:
        if node.mesh:
            for group in node.mesh.groups:
                if group.material in DECAL_SLOTS and group.face_count:
                    affected[group.material] += group.face_count
    moved = {slot: len(model.materials) + i for i, slot in enumerate(sorted(affected))}
    for slot in moved:
        model.materials.append(model.materials[slot])
        model.kudiz_materials.append(model.kudiz_materials[slot])
    for node in model.nodes:
        if node.mesh:
            node.mesh.groups = [replace(group, material=moved[group.material])
                                if group.material in moved else group for group in node.mesh.groups]

    encoded = mod_format.serialize(model)
    checked = mod_format.parse(encoded)
    if mod_format.validate(checked) or mod_format.serialize(checked) != encoded:
        raise ValueError("The rerouted model failed native serialization readback")
    receipt = [{"original": slot, "native": new_slot, "faces": affected[slot]} for slot, new_slot in moved.items()]
    restore_for_readback(checked, receipt)
    for action, offset in zip(checked.animations, original_offsets, strict=True):
        action.end_offset = offset
    if mod_format.serialize(checked) != raw:
        raise ValueError("Decal material relocation changed unrelated model data")
    return encoded, receipt


def restore_for_readback(model: mod_format.ModFile, moves: Sequence[dict]) -> None:
    """Canonicalize a verified relocation in memory before comparing with the source body."""
    if not moves:
        return
    by_slot = {move["native"]: move["original"] for move in moves}
    count = len(model.materials)
    if (len(by_slot) != len(moves) or len(set(by_slot.values())) != len(moves)
            or not set(by_slot.values()) <= DECAL_SLOTS or not set(by_slot.values()) <= set(range(count - len(moves)))
            or len(model.kudiz_materials) != count or set(by_slot) != set(range(count - len(moves), count))):
        raise ValueError("Invalid native decal material routing")
    for native_slot, original in by_slot.items():
        if (model.materials[native_slot] != model.materials[original]
                or model.kudiz_materials[native_slot] != model.kudiz_materials[original]):
            raise ValueError("The relocated surface differs from its original native material")
    found = Counter()
    for node in model.nodes:
        if node.mesh:
            for group in node.mesh.groups:
                if group.material in by_slot:
                    found[group.material] += group.face_count
                elif group.material in DECAL_SLOTS and group.face_count:
                    raise ValueError("Authored geometry still uses a native decal slot")
            node.mesh.groups = [replace(group, material=by_slot[group.material])
                                if group.material in by_slot else group for group in node.mesh.groups]
    if found != {move["native"]: move["faces"] for move in moves}:
        raise ValueError("Relocated surface coverage differs from the receipt")
    del model.materials[count - len(moves):]
    del model.kudiz_materials[count - len(moves):]
    for action in model.animations:
        action.end_offset = None


def main() -> None:
    from owner.units.assets import Baseline

    from .native_animation_control import replace_native_payloads

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", action="append", nargs=2, required=True, metavar=("PATH", "SHA256"))
    args = parser.parse_args()
    source, output = args.template.resolve(), args.output.resolve()
    if output.exists() or output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Choose a new isolated output outside the original template")
    baseline = Baseline(source)
    payloads = {}
    receipts = {}
    for path, digest in args.model:
        if path in receipts:
            raise ValueError(f"Repeated model path: {path}")
        raw = baseline.read(path)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"The archived model differs from its expected digest: {path}")
        converted, moves = route(raw)
        if converted != raw:
            payloads[path] = converted
        receipts[path] = {"before_sha256": digest, "after_sha256": sha256(converted).hexdigest(), "moves": moves}
    if not payloads:
        raise ValueError("No addressed model requires material relocation or animation offset repair")
    replace_native_payloads(source, output / "client-template", payloads)
    result = {"native_decal_material_routing": receipts}
    (output / "material-routing.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
