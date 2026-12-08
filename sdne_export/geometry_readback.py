"""Check the source draw ranges against the actual first-generation MOD triangles."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from owner.maps import mod_format
from owner.units.assets import Baseline

from .decal_materials import restore_for_readback
from .model import AXIS, Mesh, parse_mesh, triangle_ranges
from .motion import parse_model_skeleton
from .native_model import _select_bone


MESH_PREFIX = "sd2_mesh_"
TOLERANCE = 0.0001


def _normalized_normals(normals: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths != 0)


def _source_faces(mesh: Mesh, names: list[str], scale: float) -> tuple[dict, Counter, Counter]:
    positions = np.asarray(mesh.positions) @ AXIS * scale
    normals = _normalized_normals(np.asarray(mesh.normals) @ AXIS)
    vertices = np.column_stack((positions, mesh.uvs, normals))
    groups = defaultdict(list)
    rigid_loss = Counter()
    unweighted = Counter()
    for part in triangle_ranges(mesh):
        for start in range(part.first_index, part.first_index + part.index_count, 3):
            tri = mesh.indices[start:start + 3]
            joint, approximate, missing = _select_bone(mesh, tri, part.bone)
            a, b, c = tri
            key = names[joint], part.material
            groups[key].append(vertices[[a, c, b]])
            rigid_loss[key] += approximate
            unweighted[key] += missing
    return groups, rigid_loss, unweighted


def _native_faces(model: mod_format.ModFile) -> dict:
    groups = defaultdict(list)
    for node in model.nodes:
        if not node.name.startswith(MESH_PREFIX) or node.mesh is None:
            continue
        mesh = node.mesh
        if (node.kind != mod_format.NODE_MESH or node.vertex_format != mod_format.VF_POS_NORMAL_UV
                or node.parent < 0 or mesh.bones):
            raise ValueError(f"Unsupported native body node layout: {node.name}")
        matrix = np.asarray(node.world_tm).reshape(4, 4)
        parent = model.nodes[node.parent]
        expected_world = np.asarray(node.local_tm).reshape(4, 4) @ np.asarray(parent.world_tm).reshape(4, 4)
        if not np.allclose(matrix, expected_world, atol=TOLERANCE, rtol=0):
            raise ValueError(f"Native body bind matrix disagrees with its parent: {node.name}")
        vertex = np.frombuffer(mesh.vertex_data, dtype="<f4").reshape(-1, 8)
        if not (np.allclose(vertex[:, :3].min(axis=0), node.bbox_min, atol=TOLERANCE, rtol=0)
                and np.allclose(vertex[:, :3].max(axis=0), node.bbox_max, atol=TOLERANCE, rtol=0)):
            raise ValueError(f"Native body bounds disagree with its vertex buffer: {node.name}")
        world = vertex[:, :3] @ matrix[:3, :3] + matrix[3, :3]
        normals = _normalized_normals(vertex[:, 3:6] @ matrix[:3, :3])
        points = np.column_stack((world, vertex[:, 6:8], normals))
        indices = np.frombuffer(mesh.index_data, dtype="<u2")
        end = 0
        for group in mesh.groups:
            if group.start_index != end:
                raise ValueError(f"Overlapping or missing native draw range in {node.name}")
            end += group.face_count * 3
            groups[parent.name, group.material].extend(points[indices[group.start_index:end].reshape(-1, 3)])
        if end != len(indices):
            raise ValueError(f"Native draw ranges do not cover every index in {node.name}")
    return groups


def compare_mesh(mesh: Mesh, names: list[str], model: mod_format.ModFile, scale: float) -> dict:
    if not names or mesh.uvs is None or mesh.normals is None or mesh.primitive != 0 or not 0.001 <= scale <= 10:
        raise ValueError("This check requires a rigged triangle list with normals, UVs and the original conversion scale")
    if mod_format.validate(model):
        raise ValueError("The native model failed structural validation")
    expected, rigid_loss, unweighted = _source_faces(mesh, names, scale)
    actual = _native_faces(model)
    parts = []
    for joint, material in sorted(expected.keys() | actual.keys()):
        source_faces = np.asarray(expected[joint, material])
        native_faces = np.asarray(actual[joint, material])
        error = normal_error = None
        if len(source_faces) and source_faces.shape == native_faces.shape:
            delta = np.abs(source_faces - native_faces)
            error = float(np.max(delta[:, :, :5]))
            normal_error = float(np.max(delta[:, :, 5:]))
        parts.append({"joint": joint, "material_slot": material,
                      "source_material": mesh.material_names[material] if material < len(mesh.material_names) else None,
                      "source_faces": len(source_faces), "native_faces": len(native_faces),
                      "rigid_approximation_faces": rigid_loss[joint, material],
                      "unweighted_faces": unweighted[joint, material], "max_position_or_uv_error": error,
                      "max_normal_error": normal_error,
                      "matches": error is not None and error <= TOLERANCE and normal_error <= TOLERANCE})
    return {"scope": "Body draw ranges, normals, bounds and ordered triangles in bind pose. Visibility, final skinning and rendering require a native run.",
            "source_faces": sum(row["source_faces"] for row in parts),
            "native_faces": sum(row["native_faces"] for row in parts),
            "rigid_approximation_faces": sum(rigid_loss.values()), "unweighted_faces": sum(unweighted.values()),
            "all_body_parts_match": bool(parts) and all(row["matches"] for row in parts), "parts": parts}


def compare(source: bytes, native: bytes, scale: float, material_moves: Sequence[dict] = ()) -> dict:
    from .native_blend_roots import ROLE_NAMES

    mesh, skeleton = parse_mesh(source), parse_model_skeleton(source)
    if skeleton is None:
        raise ValueError("Source model lacks the authored rig")
    model = mod_format.parse(native)
    restore_for_readback(model, material_moves)
    native_names = set(model.bone_names)
    names = [ROLE_NAMES.get(bone.name, bone.name) if bone.name not in native_names else bone.name
             for bone in skeleton.bones]
    return {"source_model_sha256": sha256(source).hexdigest(), "native_model_sha256": sha256(native).hexdigest(),
            **compare_mesh(mesh, names, model, scale)}


def _read_texture_bindings(native: Baseline, model: mod_format.ModFile, draft: mod_format.ModFile,
                           report: dict, hashes: dict) -> list[dict]:
    bindings = []
    for material in sorted({part["material_slot"] for part in report["parts"] if part["native_faces"]}):
        path = model.kudiz_materials[material].textures[0].replace("\\", "/").lower()
        draft_path = draft.kudiz_materials[material].textures[0].replace("\\", "/").lower()
        expected = hashes.get(draft_path)
        archived = path in native.entries
        loose = bool(path) and native._loose(path) is not None
        actual = sha256(native.read(path)).hexdigest() if archived != loose else None
        carrier = "ambiguous" if archived and loose else "main-archive" if archived else "loose" if loose else "missing"
        bindings.append({"material_slot": material, "texture_path": path, "carrier": carrier, "texture_sha256": actual,
                         "draft_path": draft_path, "draft_sha256": expected,
                         "matches": path == draft_path and actual is not None and actual == expected})
    return bindings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_client", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("native_client", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--verify-textures", action="store_true",
                        help="require one unambiguous native texture per unchanged draft body material")
    parser.add_argument("--material-routing", type=Path, help="read back a sealed native decal relocation")
    args = parser.parse_args()
    manifest = json.loads((args.candidate / "candidate.json").read_bytes())
    source_path = (args.source_client / manifest["model_source"]).resolve()
    if not source_path.is_relative_to(args.source_client.resolve()):
        raise ValueError("Source model path leaves the supplied client")
    source = source_path.read_bytes()
    if sha256(source).hexdigest() != manifest["model_source_sha256"]:
        raise ValueError("Source model bytes differ from the candidate input")
    baseline = Baseline(args.native_client)
    path = manifest["native_model"]
    if path not in baseline.entries or baseline._loose(path) is not None:
        raise ValueError("Expected one unambiguous main-archive model for this comparison")
    native = baseline.read(path)
    material_moves = []
    if args.material_routing:
        receipt = json.loads(args.material_routing.read_bytes())["native_decal_material_routing"][path]
        if sha256(native).hexdigest() != receipt["after_sha256"]:
            raise ValueError("The archived MOD does not match the native material routing receipt")
        material_moves = receipt["moves"]
    report = compare(source, native, args.scale, material_moves)
    report.update(source_unit_id=manifest["source_unit_id"], native_model=path)
    if material_moves:
        report["native_decal_material_routing"] = material_moves
    matches = report["all_body_parts_match"]
    if args.verify_textures:
        hashes = manifest["resource_sha256"]
        draft_path = (args.candidate / path).resolve()
        if not draft_path.is_relative_to(args.candidate.resolve()):
            raise ValueError("Draft model path leaves the supplied candidate")
        draft = draft_path.read_bytes()
        if sha256(draft).hexdigest() != hashes[path]:
            raise ValueError("Draft model differs from its declared digest")
        bindings = _read_texture_bindings(baseline, mod_format.parse(native), mod_format.parse(draft), report, hashes)
        report["diffuse_texture_bindings"] = bindings
        matches = matches and bool(bindings) and all(row["matches"] for row in bindings)
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    summary = {key: report[key] for key in ("source_faces", "native_faces", "all_body_parts_match")}
    if args.verify_textures:
        summary["all_diffuse_bindings_match"] = bool(bindings) and all(row["matches"] for row in bindings)
    print(json.dumps(summary))
    if not matches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
