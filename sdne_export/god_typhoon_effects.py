"""Fit the archived God Slash meshes to the native mesh particle emitters."""
from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re

import numpy as np
from owner.maps import mod_format
from owner.units.assets import Baseline

from .attachments import read_resources


ZFX_MODELS = {
    "fxrs/0542.zfx": ("2b04c2ffb531f184fbfc0a62baaacad647246355889b1077f5b0d86dcdf87c9c", "2067.mod", 3),
    "fxrs/0555.zfx": ("27423e2306ff1e4005575adc533979663196752a5dc4f6229c5c1a232c0de1c1", "2116.mod", 1),
}


def bind_emitter_mesh(raw: bytes, original: str, target: str, emitter_count: int) -> bytes:
    """Rewrite the type-2 model name fields of the reviewed version-5 ZFX carrier."""
    if not raw.startswith(b"ZOAEFFECT\0\0\x05") or emitter_count < 1 or len(raw) <= 35 * emitter_count + 12:
        raise ValueError("Expected a version-5 effect and its reviewed mesh emitter count")
    if any(not re.fullmatch(r"[a-z0-9_]{1,27}\.mod", name) for name in (original, target)):
        raise ValueError("The mesh particle loader requires a model basename that fits its 32-byte field")
    result = bytearray(raw)
    tail = len(raw) - (35 * emitter_count + 1)
    encoded = target.encode("ascii").ljust(32, b"\0")
    for i in range(emitter_count):
        start = tail + i * 35
        if raw[start:start + 3] != b"\x01\x01\x00" or raw[start + 3:start + 35].split(b"\0", 1)[0] != original.encode("ascii"):
            raise ValueError("The reviewed God effect mesh binding layout has changed")
        result[start + 3:start + 35] = encoded
    return bytes(result)


def bind_typhoon_effect(raw: bytes, *, hyper: bool) -> tuple[bytes, list[str]]:
    """Connect a compiled mesh effect to the native Typhoon event resources."""
    model = mod_format.parse(raw)
    donor = "fxrs/1013.zfx" if hyper else "fxrs/0542.zfx"
    replacement = "fxrs/sd2typhoonh.zfx" if hyper else "fxrs/sd2typhoon.zfx"
    bound = []
    for action in model.animations:
        if not action.name.startswith("atk03_stay") or action.events is None:
            continue
        updated = []
        for kind, value in action.events.resources:
            path = value.decode("utf-16-le").split("\0", 1)[0].replace("\\", "/").lower()
            if kind == 0x20003 and path == donor:
                value = replacement.replace("/", "\\").encode("utf-16-le").ljust(64, b"\0")
                if action.name not in bound:
                    bound.append(action.name)
            updated.append((kind, value))
        action.events.resources = updated
    if "atk03_stay01" not in bound:
        raise ValueError("The observed native Typhoon action lacks its reviewed visual event resource")
    result = mod_format.serialize(model, normalize=True)
    if mod_format.validate(mod_format.parse(result)):
        raise ValueError("The native unit could not round-trip the new particle effect reference")
    return result, bound


def fit_mesh(source_raw: bytes, donor_raw: bytes, *, slash: bool) -> tuple[bytes, float]:
    """Transfer source mesh data at the native carrier's radial scale and orientation."""
    original = mod_format.parse(donor_raw)
    source = mod_format.parse(source_raw)
    source_node, = [node for node in source.nodes if node.mesh is not None]
    native_node, = [node for node in original.nodes if node.mesh is not None]
    source_mesh, donor_mesh = source_node.mesh, native_node.mesh
    if any(node.vertex_format != mod_format.VF_POS_NORMAL_UV or node.mesh.bones
           for node in (source_node, native_node)):
        raise ValueError("Expected unskinned particle geometry with native UVs")
    source_group, = source_mesh.groups
    source_material = source.materials[source_group.material]
    texture = source.kudiz_materials[source_group.material].textures[0]
    material = max(donor_mesh.groups, key=lambda part: part.face_count).material
    if not texture or tuple(source_node.world_tm) != mod_format.IDENTITY:
        raise ValueError("The decoded particle mesh must provide one texture in local coordinates")
    vertices = np.frombuffer(source_mesh.vertex_data, dtype="<f4").reshape(-1, 8).copy()
    donor_vertices = np.frombuffer(donor_mesh.vertex_data, dtype="<f4").reshape(-1, 8)
    native_transform = np.asarray(native_node.world_tm).reshape(4, 4)[:3, :3]
    # The slab-like Slash02 lies in source YZ. The native Typhoon carrier uses XZ in world space.
    slash_orientation = np.asarray(((0, 1, 0), (-1, 0, 0), (0, 0, 1))) if slash else np.eye(3)
    source_radial = np.linalg.norm((vertices[:, :3] @ slash_orientation)[:, (0, 2)], axis=1).max()
    target_radial = np.linalg.norm((donor_vertices[:, :3] @ native_transform)[:, (0, 2)], axis=1).max()
    if not (np.isfinite(source_radial) and np.isfinite(target_radial) and min(source_radial, target_radial) > 0):
        raise ValueError("The particle carrier needs finite nondegenerate radial bounds")
    scale = target_radial / source_radial
    transform = slash_orientation @ np.linalg.inv(native_transform) * scale
    if np.linalg.det(transform) <= 0:
        raise ValueError("Particle geometry correction would invert triangle winding")
    vertices[:, :3] = vertices[:, :3] @ transform
    normals = vertices[:, 3:6] @ np.linalg.inv(transform).T
    lengths = np.linalg.norm(normals, axis=1)
    vertices[:, 3:6] = np.divide(normals, lengths[:, None], out=np.zeros_like(normals), where=lengths[:, None] > 0)
    native_node.mesh = replace(source_mesh, vertex_data=vertices.tobytes(),
                               groups=[replace(source_group, material=material)])
    native_node.bbox_min = tuple(float(v) for v in vertices[:, :3].min(axis=0))
    native_node.bbox_max = tuple(float(v) for v in vertices[:, :3].max(axis=0))
    original.materials[material] = replace(original.materials[material], texture=source_material.texture)
    original.kudiz_materials[material] = replace(original.kudiz_materials[material], textures=[texture, "", "", ""])
    result = mod_format.serialize(original, normalize=True)
    parsed = mod_format.parse(result)
    mesh, = [node.mesh for node in parsed.nodes if node.mesh is not None]
    if (mod_format.validate(parsed) or mod_format.serialize(parsed) != result or mesh.index_data != source_mesh.index_data
            or not np.array_equal(np.frombuffer(mesh.vertex_data, dtype="<f4").reshape(-1, 8)[:, 6:8], vertices[:, 6:8])):
        raise ValueError("Native particle geometry failed its topology and UV readback")
    return result, float(scale)


def build(stock: Baseline, source_root: Path, receipt: dict) -> tuple[dict[str, bytes], dict]:
    models = {model["source"]["logical_path"].split("\\")[-1]: model for model in receipt["native_meshes"]["models"]}
    textures = {texture["path"]: texture for texture in receipt["native_textures"].values()}
    result, variants = {}, {}
    for stem, donor, mesh_name in (("sd2typhoon", "fxrs/0542.zfx", "slash02.vmesh"),
                                   ("sd2typhoonh", "fxrs/0555.zfx", "slash02.vmesh"),
                                   ("sd2quickwheel", "fxrs/0555.zfx", "tube05.vmesh")):
        model = models[mesh_name]
        texture = textures[model["diffuse_texture"]]
        resources = read_resources(source_root, {model["path"]: model["sha256"], texture["path"]: texture["native_sha256"]})
        raw = stock.read(donor)
        expected, original, count = ZFX_MODELS[donor]
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"The first-generation God emitter does not match the reviewed bytes: {donor}")
        mod, scale = fit_mesh(resources[model["path"]], stock.read(f"mdrs/{original}"), slash=mesh_name == "slash02.vmesh")
        fx = f"fxrs/{stem}.zfx"
        model_path = f"mdrs/{stem}.mod"
        result.update({fx: bind_emitter_mesh(raw, original, f"{stem}.mod", count), model_path: mod,
                       texture["path"]: resources[texture["path"]]})
        variants[stem] = {"effect": fx, "model": model_path, "native_donor": donor, "native_mesh_emitters": count,
                          "source_mesh": mesh_name, "source_texture": texture["path"],
                          "triangles": model["triangles"], "scale_to_native_emitter": scale}
    if any(stock.exists(path) for path in result):
        raise ValueError("Compiled effect would replace a stock resource")
    return result, {"scope": "Source geometry and diffuse textures on native emitter timing and placement. Runtime pending.",
                    "variants": variants, "sha256": {k: sha256(v).hexdigest() for k, v in sorted(result.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock_client", type=Path)
    parser.add_argument("source_meshes", type=Path)
    parser.add_argument("mesh_receipt", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or any(out.is_relative_to(path.resolve()) for path in (args.stock_client, args.source_meshes)):
        parser.error("Choose a new effect output directory outside the input trees")
    resources, receipt = build(Baseline(args.stock_client), args.source_meshes, json.loads(args.mesh_receipt.read_bytes()))
    for name, content in resources.items():
        path = out / PurePosixPath(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (out / "effect-readback.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
