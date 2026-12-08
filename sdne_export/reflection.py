"""Project authored masked reflection into a first-generation diffuse texture."""
from __future__ import annotations

from functools import cache
from hashlib import sha256
import io
from pathlib import PurePosixPath
import struct

import numpy as np
from owner.maps import mod_format, txr_format
from PIL import Image

from .rendering import _project_path


LUMA = np.asarray((0.299, 0.587, 0.114))


def cubemap_mean(data: bytes) -> np.ndarray:
    """Read six single-level BGRA8 faces and weight texels by solid angle."""
    if len(data) < 148 or data[:4] != b"DDS " or data[84:88] != b"DX10":
        raise ValueError("Expected a DX10-header DDS cube")
    height, width, pitch, _, levels = struct.unpack_from("<5I", data, 12)
    if (not width or width != height or pitch != 4 * width or levels != 1
            or struct.unpack_from("<5I", data, 128) != (87, 3, 4, 1, 0)
            or len(data) != 148 + 6 * width * height * 4):
        raise ValueError("Expected one complete BGRA8 level on each DDS cube face")
    axis = (np.arange(width) + 0.5) * 2 / width - 1
    weight = (1 + axis[:, None] ** 2 + axis[None, :] ** 2) ** -1.5
    faces = np.frombuffer(data, offset=148, dtype=np.uint8).reshape(6, height, width, 4)
    return (faces[..., 2::-1] * weight[None, :, :, None]).sum(axis=(0, 1, 2)) / (6 * weight.sum() * 255)


def bake_masked_reflection(albedo: bytes, mask_data: bytes, colour: np.ndarray, diffuse: tuple) -> bytes:
    with Image.open(io.BytesIO(albedo)) as image:
        pixels = np.array(image.convert("RGBA"))
    height, width = pixels.shape[:2]
    with Image.open(io.BytesIO(mask_data)) as image:
        specular = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
        mask = np.asarray(specular) @ LUMA / 255
    # The native diffuse colour will multiply the baked texture at draw time.
    delta = mask[..., None] * (colour / np.asarray(diffuse[:3]))
    pixels[..., :3] = np.rint(255 * np.minimum(1, pixels[..., :3] / 255 + delta)).astype(np.uint8)
    return txr_format.build_png_txr(width, height, pixels.tobytes())


def apply_source_reflection(model: mod_format.ModFile, index, slots: list,
                            resources: dict[str, bytes], model_path: str) -> list[dict]:
    """Approximate only the orientation-independent part of source reflection."""
    active_slots = {group.material for node in model.nodes if node.mesh for group in node.mesh.groups}
    baked = {}
    additions = {}
    updates = []
    receipts = []
    prefix = PurePosixPath(model_path).stem

    @cache
    def load_cube(name: str) -> tuple[np.ndarray, str]:
        data = index.read(name)
        return cubemap_mean(data), sha256(data).hexdigest()

    @cache
    def load_mask(name: str) -> tuple[bytes, str]:
        data = index.read(name)
        return data, sha256(data).hexdigest()

    for slot, xml_path, source, shader, params in slots:
        spec = source.get("specularmap")
        if slot not in active_slots or shader.get("effect") != "Cubemap" or not spec:
            continue
        material = model.materials[slot]
        override = model.kudiz_materials[slot]
        strength = float(params["DiffuseAlpha"])
        saturation = float(params.get("CubemapToGray", "1"))
        if not 0 <= strength <= 1 or not 0 <= saturation <= 1:
            raise ValueError(f"Unsupported reflection parameters at slot {slot}")
        if not strength:
            continue
        if (not all(0 < channel <= 1 for channel in material.diffuse[:3])
                or material.diffuse != override.diffuse or material.ambient != override.ambient
                or any(material.emissive[:3]) or any(override.emissive[:3])):
            raise ValueError(f"Unsupported native diffuse/emissive values at slot {slot}")
        base_texture = override.textures[0].replace("\\", "/").lower()
        mask_name = _project_path(index, spec, xml_path)
        cube_name = _project_path(index, params["Cubemap"], xml_path)
        cube, cube_hash = load_cube(cube_name)
        mask_data, mask_hash = load_mask(mask_name)
        gray = cube @ LUMA
        colour = (gray + (cube - gray) * saturation) * strength
        key = (base_texture, mask_name, cube_name, strength, saturation, material.diffuse)
        if key not in baked:
            name = f"txrs/{prefix}r{len(baked):02}.txr"
            if name in resources or len(name.encode("utf-16-le")) >= mod_format.KUDIZ_TEXTURE_SIZE:
                raise ValueError(f"Reflection texture does not fit an unused native slot: {name}")
            additions[name] = bake_masked_reflection(resources[base_texture], mask_data, colour, material.diffuse)
            baked[key] = name
        name = baked[key]
        updates.append((material, override, name.replace("/", "\\")))
        receipts.append({"slot": slot, "material": source.attrib["name"], "source_xml": xml_path,
                         "specular_mask": mask_name, "specular_mask_sha256": mask_hash,
                         "source_cube": cube_name, "source_cube_sha256": cube_hash,
                         "source_cube_average": cube.tolist(), "source_reflection_weight": strength,
                         "input": base_texture, "output": name})
    for material, override, texture in updates:
        material.texture = texture
        override.textures[0] = texture
    resources.update(additions)
    return receipts
