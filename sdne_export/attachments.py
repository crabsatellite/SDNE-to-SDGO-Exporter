"""Build per-unit appearance drafts with proven SDNE spawn attachments."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from owner.maps import mod_format

from .weapons import attach_authored_weapon


DUMMY_CUBE_SHA256 = "9aeacaf8532438863134494c13fb1ddec8bca613979c46f5a9e6690d71c67804"


def hide_attachment_geometry(body: mod_format.ModFile, attachment: dict) -> None:
    prefix = f"w{attachment['weapon_model_id']}s{attachment['slot']}_"
    attached = [i for i, node in enumerate(body.nodes) if node.name.startswith(prefix) and node.mesh is not None]
    if not attached or sum(body.nodes[i].mesh.face_count for i in attached) != attachment["triangles"]:
        raise ValueError(f"The native carrier does not contain the declared attachment geometry: {prefix}")
    for i in attached:
        body.nodes[i] = replace(body.nodes[i], mesh=None, kind=mod_format.NODE_DUMMY,
                                vertex_format=mod_format.VF_NONE,
                                bbox_min=mod_format.EMPTY_BBOX[0], bbox_max=mod_format.EMPTY_BBOX[1])
    body.mesh_count = None


def omit_mounted_dummy_cubes(body: mod_format.ModFile, attachments: list[dict]) -> list[dict]:
    affected = [item for item in attachments if item.get("status") == "spawn-geometry-attached"
                and item.get("source_model_sha256") == DUMMY_CUBE_SHA256]
    for item in affected:
        if item["triangles"] != 12:
            raise ValueError("The mounted source dummy cube has an unexpected geometry extent")
        hide_attachment_geometry(body, item)
        item.update(status="source-dummy-mount", triangles=0)
    return affected


def read_resources(root: Path, hashes: dict[str, str]) -> dict[str, bytes]:
    resources = {}
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Resource leaves its draft directory: {name}")
        data = path.read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Resource hash mismatch: {name}")
        resources[name] = data
    return resources


def compile_attachments(unit: dict, models: dict, compiled_weapons: dict,
                        body_root: Path, weapon_root: Path) -> tuple[dict, dict[str, bytes]]:
    """Attach only the source spawn mount of an unambiguous weapon slot."""
    receipt = json.loads((body_root / "candidate.json").read_bytes())
    identity = unit["unit_id"]
    if receipt["source_unit_id"] != identity:
        raise ValueError(f"Body draft belongs to another unit: {identity}")
    resources = read_resources(body_root, receipt["resource_sha256"])
    path = receipt["native_model"]
    body = mod_format.parse(resources[path])
    sockets_in_body = Counter(node.name for node in body.nodes)
    slots = unit["weapon_model_slots"]
    if not isinstance(slots, list):
        raise ValueError(f"Weapon slots could not be decoded for unit {identity}")
    model_fields = {key: model["fields"] for key, model in models.items()}
    spawn_sockets = Counter(model_fields.get(str(slot["weapon_model_id"]), {}).get("0x18")
                            for slot in slots)
    attachments = []
    for slot in slots:
        weapon_id = str(slot["weapon_model_id"])
        fields = model_fields.get(weapon_id, {})
        socket = fields.get("0x18")
        weapon_parts = compiled_weapons.get(weapon_id, {}).get("models", [])
        entry = {"slot": slot["slot"], "weapon_model_id": int(weapon_id),
                 "spawn_socket": socket, "alternate_socket": fields.get("0x1c")}
        if not fields:
            entry["status"] = "unresolved-weapon-model"
        elif not socket:
            entry["status"] = "no-spawn-socket"
        elif spawn_sockets[socket] != 1:
            entry["status"] = "shared-spawn-socket-needs-visibility-logic"
        elif sockets_in_body[socket] != 1:
            entry["status"] = "no-unique-body-socket"
        elif len(weapon_parts) != 1:
            entry["status"] = "weapon-carrier-unresolved"
        elif weapon_parts[0]["source_model"]["decoded_sha256"] == DUMMY_CUBE_SHA256:
            entry.update(status="source-dummy-mount", triangles=0, source_model_sha256=DUMMY_CUBE_SHA256)
        else:
            part, = weapon_parts
            assets = read_resources(weapon_root, part["resource_sha256"])
            weapon_path = part["native_model"]
            weapon = mod_format.parse(assets.pop(weapon_path))
            for name, data in assets.items():
                if name in resources and resources[name] != data:
                    raise ValueError(f"Conflicting resource content: {name}")
            triangles = attach_authored_weapon(body, weapon, socket, f"w{weapon_id}s{slot['slot']}")
            resources.update(assets)
            entry.update(status="spawn-geometry-attached", triangles=triangles,
                         source_model_sha256=part["source_model"]["decoded_sha256"],
                         weapon_carrier_sha256=part["resource_sha256"][weapon_path])
        attachments.append(entry)

    if any(item["status"] == "spawn-geometry-attached" for item in attachments):
        encoded = mod_format.serialize(body)
        reparsed = mod_format.parse(encoded)
        if mod_format.serialize(reparsed) != encoded or mod_format.validate(reparsed):
            raise ValueError(f"Attached appearance failed the native carrier checks: {identity}")
        resources[path] = encoded
    return receipt | {
        "stage": "source-spawn-attachments-offline",
        "body_before_attachments_sha256": receipt["resource_sha256"][path],
        "spawn_attachments": attachments,
        "resource_sha256": {name: sha256(data).hexdigest() for name, data in sorted(resources.items())},
    }, resources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mechanics", type=Path)
    parser.add_argument("body_drafts", type=Path)
    parser.add_argument("weapon_drafts", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output_root = args.output.resolve()
    for source in (args.body_drafts.resolve(), args.weapon_drafts.resolve()):
        if output_root.is_relative_to(source) or source.is_relative_to(output_root):
            parser.error("Attachment outputs must be separate from their input drafts")
    mechanics_raw = args.mechanics.read_bytes()
    mechanics = json.loads(mechanics_raw)
    digest = sha256(mechanics_raw).hexdigest()
    weapon_drafts = json.loads((args.weapon_drafts / "coverage.json").read_bytes())
    if weapon_drafts["source_manifest_sha256"] != digest:
        raise ValueError("Weapon carriers were built from different source mechanics")
    models = mechanics["weapon_model_table"]["models"]
    coverage = {"source_mechanics_sha256": digest, "units": []}
    output_root.mkdir(parents=True, exist_ok=True)
    for unit in mechanics["unit_rows"]:
        identity = unit["unit_id"]
        body_root = args.body_drafts / str(identity)
        if not (body_root / "candidate.json").is_file():
            coverage["units"].append({"unit_id": identity, "status": "no-appearance-draft"})
            continue
        if not unit["weapon_model_slots"] or not isinstance(unit["weapon_model_slots"], list):
            coverage["units"].append({"unit_id": identity, "status": "no-decoded-weapon-slots"})
            continue
        receipt, resources = compile_attachments(unit, models, weapon_drafts["compiled"],
                                                  body_root, args.weapon_drafts)
        entries = receipt["spawn_attachments"]
        attached = sum(entry["status"] == "spawn-geometry-attached" for entry in entries)
        coverage["units"].append({"unit_id": identity, "status": "offline-checked",
                                  "attached": attached, "slots": entries})
        if not attached:
            continue
        destination = output_root / str(identity)
        for name, data in resources.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (destination / "candidate.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    (output_root / "coverage.json").write_text(json.dumps(coverage, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps({"units": len(coverage["units"]),
                      "units_with_attachments": sum(bool(unit.get("attached")) for unit in coverage["units"]),
                      "spawn_attachments": sum(unit.get("attached", 0) for unit in coverage["units"])}))


if __name__ == "__main__":
    main()
