"""Adapt a source-rig candidate to the original client's three motion-blend roots."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import shutil

from owner.maps import ani_format, mod_format
from owner.units.assets import Baseline

from .attachments import read_resources
from .native_animation_control import append_payloads
from .native_highlights import write_candidate


PELVIS = "Bip001 Pelvis"
SPINE = "Bip001 Spine"
THIGHS = ("Bip001 L Thigh", "Bip001 R Thigh")
ROLE_NAMES = {PELVIS: "Bipcore", SPINE: "Bip03A"}
LOWER_ROOT = "Bip03"


def bind_roots(raw: bytes) -> tuple[bytes, dict[str, str]]:
    model = mod_format.parse(raw)
    names = {node.name: i for i, node in enumerate(model.nodes)}
    if (len(names) != len(model.nodes) or any(name in names for name in (*ROLE_NAMES.values(), LOWER_ROOT))
            or not {PELVIS, SPINE, *THIGHS} <= names.keys()):
        raise ValueError("Expected one source pelvis, spine and both thigh roots")
    if any(node.index != i or not -1 <= node.parent < i for i, node in enumerate(model.nodes)):
        raise ValueError("Expected a parent-first generated model with canonical node indices")
    pelvis = names[PELVIS]
    if any(model.nodes[names[name]].parent != pelvis for name in (SPINE, *THIGHS)):
        raise ValueError("The upper and lower source branches must share the pelvis")
    if any(node.mesh is not None and node.mesh.bones for node in model.nodes):
        raise ValueError("This conversion expects a bone-parented rigid model")
    if any(name not in model.bone_names for name in ROLE_NAMES):
        raise ValueError("The source role nodes must have entries in the animation name table")
    for action in model.animations:
        if action.events is not None and any(
            name.encode("utf-16-le") + b"\0\0" in event
            for _, events in action.events.frames for event in events for name in ROLE_NAMES
        ):
            raise ValueError(f"An existing frame event identifies a renamed joint: {action.name}")

    insert = min(names[name] for name in THIGHS)
    joint = model.nodes[pelvis]
    lower = mod_format.Node(name=LOWER_ROOT, kind=mod_format.NODE_DUMMY, index=insert, parent=pelvis,
                            world_tm=joint.world_tm, offset_tm=joint.offset_tm)
    original_nodes = model.nodes
    model.nodes = []
    for index, node in enumerate(original_nodes):
        if index == insert:
            model.nodes.append(lower)
        parent = insert if node.name in THIGHS else node.parent + int(node.parent >= insert)
        model.nodes.append(replace(node, name=ROLE_NAMES.get(node.name, node.name), parent=parent,
                                   index=len(model.nodes)))
    model.bone_names = [ROLE_NAMES.get(name, name) for name in model.bone_names]
    encoded = mod_format.serialize(model)
    readback = mod_format.parse(encoded)
    if mod_format.validate(readback) or mod_format.serialize(readback) != encoded:
        raise ValueError("The three motion-blend roles failed native model readback")

    survivors = readback.nodes[:insert] + readback.nodes[insert + 1:]
    restored = [replace(node, name=original.name, index=original.index, parent=original.parent)
                for node, original in zip(survivors, original_nodes, strict=True)]
    reverse = {native: source for source, native in ROLE_NAMES.items()}
    readback.nodes = restored
    readback.bone_names = [reverse.get(name, name) for name in readback.bone_names]
    if mod_format.serialize(readback) != raw:
        raise ValueError("The role binding changed data outside the rig names and parent links")
    return encoded, ROLE_NAMES.copy()


def bind_ani(raw: bytes, names: dict[str, str]) -> bytes:
    animation = ani_format.parse_ani(raw)
    original = [bone.name for bone in animation.bones]
    if not names.keys() <= set(original) or set(original) & set(names.values()):
        raise ValueError("The ANI does not use the same source rig as its model")
    for bone in animation.bones:
        bone.name = names.get(bone.name, bone.name)
    encoded = ani_format.serialize_ani(animation)
    readback = ani_format.parse_ani(encoded)
    if ani_format.validate_ani(readback) or ani_format.serialize_ani(readback) != encoded:
        raise ValueError("The role-bound ANI failed native readback")
    for bone, name in zip(readback.bones, original, strict=True):
        bone.name = name
    if ani_format.serialize_ani(readback) != raw:
        raise ValueError("Binding the role names changed an original pose channel")
    return encoded


def adapt(candidate: Path) -> tuple[dict, dict[str, bytes]]:
    manifest = json.loads((candidate / "candidate.json").read_bytes())
    resources = read_resources(candidate, manifest["resource_sha256"])
    model = manifest["native_model"]
    resources[model], names = bind_roots(resources[model])
    available = {action.anim_file.replace("\\", "/").lower() for action in mod_format.parse(resources[model]).animations
                 if action.anim_file}
    updates = {}
    for path in sorted(available):
        new = bind_ani(resources[path], names)
        updates[path] = {"previous_sha256": sha256(resources[path]).hexdigest(), "sha256": sha256(new).hexdigest()}
        resources[path] = new
    manifest["native_motion_blend_roles"] = {"source_joint_names": names, "lower_root": LOWER_ROOT,
                                            "lower_root_children": THIGHS, "updated_animations": updates}
    manifest["resource_sha256"] = {name: sha256(data).hexdigest() for name, data in sorted(resources.items())}
    return manifest, resources


def make_native_control(stock: Path, previous: Path, output: Path, manifest: dict) -> dict:
    reference = json.loads((previous / "readback.json").read_bytes())
    if reference["source_unit_id"] != manifest["source_unit_id"]:
        raise ValueError("The blend-role control belongs to a different unit")
    package = previous / "SDGO-UnitImport-Client.zip"
    package_hash = reference["reference_control_package_sha256"]
    if sha256(package.read_bytes()).hexdigest() != package_hash:
        raise ValueError("The companion package differs from the prior isolated control")
    client = Baseline(previous / "client-template")
    expected = reference["main_archive_sha256_by_path"]
    if not expected.keys() <= client.entries.keys() or any(client._loose(path) is not None for path in expected):
        raise ValueError("The prior isolated control has overlapping or missing archive paths")
    payloads = {path: client.read(path) for path in expected}
    if any(sha256(raw).hexdigest() != expected[path] for path, raw in payloads.items()):
        raise ValueError("The prior isolated control differs from its archive receipt")

    path = manifest["native_model"]
    payloads[path], roles = bind_roots(payloads[path])
    changed = {path: sha256(payloads[path]).hexdigest()}
    updates = manifest["native_motion_blend_roles"]["updated_animations"]
    for path, row in updates.items():
        if expected.get(path) != row["previous_sha256"]:
            raise ValueError(f"The prior isolated control has different motion bytes for {path}")
        payloads[path] = bind_ani(payloads[path], roles)
        changed[path] = sha256(payloads[path]).hexdigest()
        if changed[path] != row["sha256"]:
            raise ValueError(f"The adapted motions disagree for {path}")
    append_payloads(stock, output / "client-template", payloads)
    delivered = output / package.name
    shutil.copyfile(package, delivered)
    if sha256(delivered.read_bytes()).hexdigest() != package_hash:
        raise ValueError("The companion package changed while copying")
    return {"source_unit_id": manifest["source_unit_id"], "reference_control_package_sha256": package_hash,
            "changed_paths": changed, "main_archive_sha256_by_path": expected | changed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive-control", type=Path, help="previous isolated directional archive")
    parser.add_argument("--stock-client", type=Path, help="unchanged client template for the main-archive control")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or output.is_relative_to(args.candidate.resolve()):
        parser.error("Choose a new directory outside the input candidate")
    if (args.archive_control is None) != (args.stock_client is None):
        parser.error("Pass both --archive-control and --stock-client to prepare an isolated native control")
    if args.archive_control is not None and any(output.is_relative_to(path.resolve())
                                                for path in (args.archive_control, args.stock_client)):
        parser.error("Choose an output outside both native client templates")
    manifest, resources = adapt(args.candidate)
    write_candidate(output, manifest, resources)
    if args.archive_control is not None:
        proof = make_native_control(args.stock_client, args.archive_control, output / "isolated-control", manifest)
        (output / "isolated-control/readback.json").write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
