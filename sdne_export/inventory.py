"""Inventory SDNE source assets without taking game-engine dependencies."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import zlib


VBIN_HEADER = b"VBIN\x00\x00\x01\x00"
DDS_PATH = re.compile(rb"(?i)(?:[.]{2}[\\/])*textures[\\/][a-z0-9_./\\() -]+?\.dds")
MAX_MEMBER_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class Chunk:
    tag: bytes
    offset: int
    payload_offset: int
    payload_end: int


def unpack_tripack(raw: bytes) -> bytes:
    if not raw.startswith(b"TRIPACK1"):
        return raw
    if len(raw) < 12:
        raise ValueError("Truncated TRIPACK1 header")
    extent = struct.unpack_from("<I", raw, 8)[0]
    if extent > MAX_MEMBER_BYTES:
        raise ValueError("TRIPACK1 member exceeds the supported extent")
    stream = zlib.decompressobj(31)
    payload = stream.decompress(raw[12:], extent + 1)
    if len(payload) != extent or not stream.eof or stream.unused_data or stream.unconsumed_tail:
        raise ValueError("TRIPACK1 length or gzip integrity mismatch")
    return payload


def read_chunks(raw: bytes, offset: int, limit: int, depth: int) -> list[Chunk]:
    """Read a sequence of sibling chunks. Callers supply the start of nested data."""
    chunks = []
    while offset < limit:
        if offset + 4 > limit:
            raise ValueError("Truncated VBIN chunk marker")
        level = struct.unpack_from("<I", raw, offset)[0]
        if level == 0xFFFFFFFF and depth == 0 and offset + 4 == limit:
            break
        if level != depth or offset + 12 > limit:
            raise ValueError(f"Unexpected VBIN chunk depth at 0x{offset:x}")
        _, tag, size = struct.unpack_from("<I4sI", raw, offset)
        start = offset + 12
        end = start + size
        if end + 8 > limit or struct.unpack_from("<I4s", raw, end) != (depth, tag):
            raise ValueError(f"Invalid VBIN chunk boundary for {tag!r} at 0x{offset:x}")
        chunks.append(Chunk(tag, offset, start, end))
        offset = end + 8
    return chunks


def texture_references(data: bytes) -> list[str]:
    return sorted({m.group().decode("ascii").replace("\\", "/").lstrip("./")
                   for m in DDS_PATH.finditer(data)})


def texture_identity(data: bytes) -> dict:
    if len(data) < 128:
        raise ValueError("Truncated DDS in source archive")
    height, width = struct.unpack_from("<2I", data, 12)
    mipmaps = struct.unpack_from("<I", data, 28)[0]
    return {
        "width": width,
        "height": height,
        "mipmaps": max(1, mipmaps),
        "fourcc": data[84:88].decode("ascii", errors="replace"),
        "data_bytes": len(data) - (148 if data[84:88] == b"DX10" else 128),
    }


def inventory(root: Path) -> dict:
    models: dict[str, dict] = {}
    animations: dict[str, dict] = {}
    textures: dict[str, dict] = {}
    recognized_data = []
    type_counts: Counter[str] = Counter()
    for source in sorted((root / "Assets").glob("Asset*/*")):
        if not source.is_file() or source.is_symlink():
            continue
        path = source.relative_to(root).as_posix()
        raw = source.read_bytes()
        payload = unpack_tripack(raw)
        type_counts["assets"] += 1
        digest = sha256(payload).hexdigest()
        if payload.startswith(VBIN_HEADER):
            sections = read_chunks(payload, 8, len(payload), 0)
            tags = {section.tag: section for section in sections}
            type_counts["vbin"] += 1
            if b"HSMV" in tags:
                item = models.setdefault(digest, {"paths": [], "bytes": len(payload)})
                item["paths"].append(path)
                if len(item["paths"]) == 1:
                    item["materials"] = texture_references(payload)
                    item["weights"] = b"THGW" in tags
                    item["bone_count"] = (struct.unpack_from("<H", payload, tags[b"LEKS"].payload_offset + 2)[0]
                                          if b"LEKS" in tags else 0)
                    item["top_level_tags"] = [s.tag.decode("ascii", "replace") for s in sections]
                type_counts["model_occurrences"] += 1
            if b"MINA" in tags:
                item = animations.setdefault(digest, {"paths": [], "bytes": len(payload)})
                item["paths"].append(path)
                type_counts["animation_occurrences"] += 1
        elif payload.startswith(b"DDS "):
            item = textures.setdefault(digest, texture_identity(payload) | {"paths": []})
            item["paths"].append(path)
            type_counts["dds_occurrences"] += 1
        elif payload.startswith((b"\xd0\xcf\x11\xe0", b"PK\x03\x04")):
            recognized_data.append({"path": path, "sha256": digest, "bytes": len(payload), "prefix": payload[:8].hex()})
    if not models or not animations:
        raise ValueError("Source root yielded no models or no animation containers")
    return {
        "source_asset": "client.sdne.06072015.original",
        "counts": dict(type_counts),
        "models": models,
        "animations": animations,
        "textures": textures,
        "data_document_candidates": recognized_data,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted SDNE client root with Assets directory")
    parser.add_argument("output", type=Path, help="Destination for a private source inventory")
    args = parser.parse_args()
    result = inventory(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "counts": result["counts"],
        "unique_models": len(result["models"]),
        "unique_animation_containers": len(result["animations"]),
        "unique_dds": len(result["textures"]),
        "data_document_candidates": len(result["data_document_candidates"]),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
