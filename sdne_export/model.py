"""Source-side VMSH, SUBM and WGHT decoding for the 06072015 SDNE client."""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

import numpy as np

from .inventory import VBIN_HEADER, read_chunks, texture_references, unpack_tripack


DESCRIPTOR_MAGIC = 0x01020A0B
MESH_MAGIC = 0x4455ABCD
AXIS = np.asarray(((1, 0, 0), (0, 0, 1), (0, 1, 0)), dtype=float)


@dataclass(frozen=True)
class Submesh:
    first_index: int
    index_count: int
    first_vertex: int
    vertex_count: int
    material: int
    bone: int | None


@dataclass(frozen=True)
class Mesh:
    positions: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]] | None
    uvs: list[tuple[float, float]] | None
    indices: tuple[int, ...]
    submeshes: list[Submesh]
    weights: list[tuple[tuple[int, int], ...]] | None
    bounding_box: tuple[float, ...]
    primitive: int
    materials: list[tuple[str, ...]]
    material_names: list[str]


def triangle_ranges(mesh: Mesh) -> list[Submesh]:
    """Return source draw ranges only when each index belongs to exactly one triangle."""
    ranges = sorted((part for part in mesh.submeshes if part.index_count), key=lambda part: part.first_index)
    end = 0
    for part in ranges:
        if part.first_index != end or part.index_count % 3:
            raise ValueError(f"Source draw ranges have a gap, overlap or incomplete face at index {end}")
        if not 0 <= part.material < len(mesh.materials):
            raise ValueError(f"Source draw range at index {end} has no material slot {part.material}")
        end += part.index_count
    if not ranges or end != len(mesh.indices):
        raise ValueError(f"Source draw ranges stop at index {end} of {len(mesh.indices)}")
    return ranges


def parse_descriptor(data: bytes, offset: int) -> tuple[tuple[int, ...], int]:
    magic, version = struct.unpack_from("<2I", data, offset)
    if magic != DESCRIPTOR_MAGIC or version > 0x30:
        raise ValueError(f"Unsupported vertex descriptor {magic:#x}/{version:#x}")
    fields = struct.unpack_from("<21H", data, offset + 8)
    end = offset + 8 + 42 + (6 if version == 0x30 else 0)
    if struct.unpack_from("<I", data, end)[0] != DESCRIPTOR_MAGIC:
        raise ValueError("Vertex descriptor trailer does not match")
    return fields, end + 4


def submeshes(data: bytes, index_count: int, bounds: tuple[int, ...], vertex_count: int) -> list[Submesh]:
    raw_count = struct.unpack_from("<i", data)[0]
    version = 0
    cursor = 0
    if raw_count < 0:
        version = struct.unpack_from("<i", data, 4)[0]
        cursor = 8
        if version not in (1, 2, 3, 4):
            raise ValueError(f"Unsupported SUBM revision {version}")
        if version > 1:
            geometry_count = struct.unpack_from("<I", data, cursor)[0]
            cursor += 4
            if geometry_count > 10000:
                raise ValueError("Invalid SUBM geometry count")
            for _ in range(geometry_count):
                cursor += 36
                if version > 2:
                    name_size = struct.unpack_from("<i", data, cursor)[0]
                    if not 0 <= name_size <= 4096:
                        raise ValueError("Unsupported SUBM geometry name extent")
                    cursor += 4 + name_size
                if version > 3:
                    cursor += 2
    count = struct.unpack_from("<I", data, cursor)[0]
    cursor += 4
    stride = 64 if version >= 2 else 78 if version == 1 else 60
    if cursor + count * stride != len(data):
        raise ValueError(f"SUBM {version} record size/count differs")
    records = []
    for _ in range(count):
        start, size, _, _, first, vertices = struct.unpack_from("<6I", data, cursor)
        material = struct.unpack_from("<I", data, cursor + 56)[0]
        bone_word = struct.unpack_from("<I", data, cursor + 60)[0] if version >= 2 else 0xFFFFFFFF
        if start + size > index_count or first + vertices > vertex_count:
            raise ValueError("SUBM references buffers outside their extents")
        if size and not all(first <= value < first + vertices for value in bounds[start:start + size]):
            raise ValueError("SUBM index outside its declared local vertex range")
        records.append(Submesh(start, size, first, vertices, material, None if bone_word & 0xFFFF == 0xFFFF else bone_word & 0xFFFF))
        cursor += stride
    return records


def parse_weights(data: bytes, vertex_count: int, bones: int) -> list[tuple[tuple[int, int], ...]]:
    version = struct.unpack_from("<I", data)[0]
    if version != 1:
        raise ValueError(f"Unsupported WGHT revision {version}")
    cursor = 4
    output = []
    for _ in range(vertex_count):
        count = struct.unpack_from("<H", data, cursor)[0]
        cursor += 2
        if count > 64 or cursor + count * 4 > len(data):
            raise ValueError("Invalid WGHT influence count")
        influence = tuple(struct.iter_unpack("<2H", data[cursor:cursor + count * 4]))
        if any(index >= bones for index, _ in influence):
            raise ValueError("WGHT refers to a missing skeleton bone")
        output.append(influence)
        cursor += count * 4
    if cursor != len(data):
        raise ValueError("WGHT per-vertex table does not consume the chunk")
    return output


def read_channel(data: bytes, start: int, stride: int, count: int, entry: int, wanted: int, name: str) -> list[tuple[float, ...]] | None:
    if entry == 0xFFFF:
        return None
    code, offset = entry >> 12, entry & 0xFFF
    if code != wanted or offset + 4 * wanted > stride:
        raise ValueError(f"Unsupported {name} format {code:#x} at {offset}")
    cursor = start + offset
    layout = struct.Struct("<" + str(wanted) + "f")
    result = [layout.unpack_from(data, cursor + stride * index) for index in range(count)]
    if not all(math.isfinite(component) for vector in result for component in vector):
        raise ValueError(f"Invalid floating point value in {name} channel")
    return result


def parse_mesh(raw: bytes) -> Mesh:
    """Read verified layout using the fixed end of VMSH and the declared streams."""
    data = unpack_tripack(raw)
    if not data.startswith(VBIN_HEADER):
        raise ValueError("Not an admitted VBIN model")
    top = {chunk.tag: chunk for chunk in read_chunks(data, 8, len(data), 0)}
    if b"HSMV" not in top or b"MBUS" not in top:
        raise ValueError("VBIN lacks VMSH or SUBM")
    vmesh = top[b"HSMV"]
    replay, tag_version, magic, buffer_version = struct.unpack_from("<4s3I", data, vmesh.payload_offset)
    if replay != b"HSMV" or tag_version != 1 or magic != MESH_MAGIC or not 1 <= buffer_version <= 5:
        raise ValueError(f"Unsupported VMSH format {tag_version}/{buffer_version}")
    desc, after_descriptor = parse_descriptor(data, vmesh.payload_offset + 16)
    vertex_count = struct.unpack_from("<I", data, after_descriptor)[0]
    count_offset = after_descriptor + 4 + 1 + (1 if buffer_version >= 4 else 0) + (3 if buffer_version >= 3 else 0)
    primitive, index_count, index_format = struct.unpack_from("<3I", data, count_offset)
    if index_format not in (0x10, 0x20) or vertex_count > 1_000_000 or index_count > 3_000_000:
        raise ValueError("Unsupported VMSH index format or extent")
    stride = desc[0] & 0xFFF
    if not 12 <= stride <= 512:
        raise ValueError("Unsupported VMSH vertex stride")
    bbox_offset = vmesh.payload_end - 28
    stride_index = 2 if index_format == 0x10 else 4
    index_offset = bbox_offset - index_count * stride_index
    vertex_offset = index_offset - vertex_count * stride
    if vertex_offset < count_offset + 12:
        raise ValueError("VMSH buffers overlap their metadata")
    bbox = struct.unpack_from("<6f", data, bbox_offset)
    positions = read_channel(data, vertex_offset, stride, vertex_count, desc[1], 3, "position")
    if not positions:
        raise ValueError("VMSH has no points")
    if any(min(p[axis] for p in positions) < bbox[axis] - 0.05 or max(p[axis] for p in positions) > bbox[axis + 3] + 0.05
           for axis in range(3)):
        raise ValueError("Inferred VMSH position buffer exceeds file bounding box")
    normals = read_channel(data, vertex_offset, stride, vertex_count, desc[3], 3, "normal")
    uvs = read_channel(data, vertex_offset, stride, vertex_count, desc[4], 2, "UV")
    indices = struct.unpack_from("<" + str(index_count) + ("H" if stride_index == 2 else "I"), data, index_offset)
    if any(index >= vertex_count for index in indices):
        raise ValueError("VMSH index outside its vertex buffer")
    sub = top[b"MBUS"]
    parts = submeshes(data[sub.payload_offset:sub.payload_end], index_count, indices, vertex_count)
    weights = None
    if (weight := top.get(b"THGW")) is not None:
        skeleton = top.get(b"LEKS")
        if skeleton is None:
            raise ValueError("Weighted mesh lacks its skeleton")
        bone_count = struct.unpack_from("<H", data, skeleton.payload_offset + 2)[0]
        weights = parse_weights(data[weight.payload_offset:weight.payload_end], vertex_count, bone_count)
    material_section = top.get(b"SRTM")
    materials = []
    material_names = []
    if material_section is not None:
        material_count = struct.unpack_from("<I", data, material_section.payload_offset)[0]
        for material in read_chunks(data, material_section.payload_offset + 4, material_section.payload_end, 1):
            if material.tag != b"LRTM":
                raise ValueError("Unexpected VBIN material chunk")
            raw_name_size = struct.unpack_from("<I", data, material.payload_offset + 2)[0]
            name_start = material.payload_offset + 6
            if name_start + raw_name_size > material.payload_end:
                raise ValueError("Invalid VBIN material name length")
            material_names.append(data[name_start:name_start + raw_name_size].decode("utf-8"))
            materials.append(tuple(texture_references(data[material.payload_offset:material.payload_end])))
        if len(materials) != material_count:
            raise ValueError("Material count differs from the MTRS header")
    return Mesh(positions, normals, uvs, indices, parts, weights, bbox, primitive, materials, material_names)
