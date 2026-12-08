"""Create an isolated client control with exact gameplay payloads in the native archive."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
import struct

from owner.native_archive import CHUNK_SIZE, build_archive
from owner.units.assets import Baseline
from owner.units.compiler import _write_zip

from .overlay_package import read_unit_package, remove_loose_gameplay_models, verified_overlay


def is_animation(path: str) -> bool:
    relative = PurePosixPath(path)
    return relative.parent == PurePosixPath("anrs") and relative.suffix == ".ani"


def is_model_or_audio(path: str) -> bool:
    relative = PurePosixPath(path)
    return (relative.parent.as_posix(), relative.suffix) in {("mdrs", ".mod"), ("sdrs", ".zsd")}


def is_texture(path: str) -> bool:
    relative = PurePosixPath(path)
    return relative.parent == PurePosixPath("txrs") and relative.suffix == ".txr"


def is_gameplay_asset(path: str) -> bool:
    relative = PurePosixPath(path)
    return (is_animation(path) or is_model_or_audio(path) or is_texture(path)
            or (relative.parent == PurePosixPath("fxrs") and relative.suffix == ".zfx"))


def _write_native_archive(template: Path, destination: Path, payloads: dict[str, bytes], archive: bytes,
                          index_bytes: bytes, original_chunks: int) -> None:
    chunk_stride = CHUNK_SIZE + 8
    relocated = bytearray(archive)
    for offset in range(0, len(relocated), chunk_stride):
        following, previous = struct.unpack_from("<II", relocated, offset)
        struct.pack_into("<II", relocated, offset, following + original_chunks,
                         previous + original_chunks if offset else max(0, original_chunks - 1))
    shutil.copytree(template, destination)
    pack = destination / "GPackData.zpk"
    if pack.stat().st_nlink != 1 or pack.stat().st_size != original_chunks * chunk_stride:
        raise ValueError("Expected an independent native test archive copy")
    with pack.open("ab") as file:
        file.write(relocated)
    (destination / "GPackData.zdx").write_bytes(index_bytes)
    installed = Baseline(destination)
    if any(installed.read(name) != data for name, data in payloads.items()):
        raise ValueError("Native readback differs from the tested gameplay data")


def append_payloads(template: Path, destination: Path, payloads: dict[str, bytes]) -> None:
    stock = Baseline(template)
    if not payloads or any(not is_gameplay_asset(name) or stock.exists(name)
                           for name in payloads):
        raise ValueError("Expected new native gameplay paths that do not collide with the native client")
    _, archive, index = build_archive(payloads, payloads.__contains__)
    index_bytes = (template / "GPackData.zdx").read_bytes()
    version, chunk_size, chunks, _, entries, _ = struct.unpack_from("<6I", index_bytes)
    chunk_stride = CHUNK_SIZE + 8
    original_pack = template / "GPackData.zpk"
    if version != 1 or chunk_size != CHUNK_SIZE or original_pack.stat().st_size != chunks * chunk_stride:
        raise ValueError("Unsupported native archive layout for this control")

    position = 24
    for _ in range(entries):
        while struct.unpack_from("<H", index_bytes, position)[0] != 0xAA:
            position += 2
        position += 38
    new_index = bytearray(index_bytes[:position])
    for entry in index["entries"]:
        path = entry["path"].replace("/", "\\")
        for character in path + "\0":
            new_index.extend(struct.pack("<H", ord(character) ^ 0xAA))
        new_index.extend(struct.pack("<III", entry["zsize"], entry["start_chunk"] + chunks,
                                     entry["chunks"]) + bytes(24))
    new_index.extend(index_bytes[position:])
    struct.pack_into("<I", new_index, 8, chunks + len(archive) // chunk_stride)
    struct.pack_into("<I", new_index, 16, entries + len(payloads))

    _write_native_archive(template, destination, payloads, archive, new_index, chunks)


def append_animations(template: Path, destination: Path, animations: dict[str, bytes]) -> None:
    if not animations or not all(map(is_animation, animations)):
        raise ValueError("Expected new animation paths in anrs")
    append_payloads(template, destination, animations)


def replace_native_payloads(template: Path, destination: Path, payloads: dict[str, bytes], *,
                            additions: dict[str, bytes] | None = None) -> None:
    """Retarget reviewed entries and add their new dependencies in one client copy."""
    additions = additions or {}
    baseline = Baseline(template)
    if not payloads or any(not is_gameplay_asset(name)
                           or name not in baseline.entries or baseline._loose(name) is not None
                           for name in payloads):
        raise ValueError("Expected existing main-archive gameplay paths with no loose overrides")
    if any(not is_gameplay_asset(name)
           or baseline.exists(name) for name in additions):
        raise ValueError("Expected new native gameplay paths that do not collide with the native client")
    all_payloads = payloads | additions
    _, archive, index = build_archive(all_payloads, all_payloads.__contains__)
    new_index = bytearray((template / "GPackData.zdx").read_bytes())
    version, chunk_size, chunks, _, count, _ = struct.unpack_from("<6I", new_index)
    stride = CHUNK_SIZE + 8
    if version != 1 or chunk_size != CHUNK_SIZE or (template / "GPackData.zpk").stat().st_size != chunks * stride:
        raise ValueError("Unsupported native archive layout for replacement")
    by_path = {entry["path"]: entry for entry in index["entries"]}
    changed = set()
    position = 24
    for _ in range(count):
        start = position
        while struct.unpack_from("<H", new_index, position)[0] != 0xAA:
            position += 2
        decoded = bytearray(new_index[start:position])
        for i in range(0, len(decoded), 2):
            decoded[i] ^= 0xAA
        path = decoded.decode("utf-16-le").replace("\\", "/").lower()
        if path in payloads:
            if path in changed:
                raise ValueError(f"Main archive has a duplicate replacement path: {path}")
            entry = by_path[path]
            struct.pack_into("<III", new_index, position + 2, entry["zsize"], entry["start_chunk"] + chunks,
                             entry["chunks"])
            changed.add(path)
        position += 38
    if changed != payloads.keys():
        raise ValueError("The main archive index did not bind every replacement")
    new_entries = bytearray()
    for path in sorted(additions):
        entry = by_path[path]
        for character in path.replace("/", "\\") + "\0":
            new_entries.extend(struct.pack("<H", ord(character) ^ 0xAA))
        new_entries.extend(struct.pack("<III", entry["zsize"], entry["start_chunk"] + chunks,
                                       entry["chunks"]) + bytes(24))
    new_index[position:position] = new_entries
    struct.pack_into("<I", new_index, 8, chunks + len(archive) // stride)
    struct.pack_into("<I", new_index, 16, count + len(additions))
    _write_native_archive(template, destination, all_payloads, archive, new_index, chunks)


def extract_test_animations(files: dict[str, bytes], *, model_and_audio: bool = False, archive_textures: bool = False
                            ) -> tuple[dict[str, bytes], dict[str, bytes]]:
    """Split archive-bound payloads from the accompanying native overlay."""
    output, _ = remove_loose_gameplay_models(files)
    manifest, assets = verified_overlay(output)
    payloads = {name: data for name, data in assets.items() if is_animation(name)}
    if not payloads:
        raise ValueError("Expected an animation bank")
    if model_and_audio or archive_textures:
        payloads.update((name, data) for name, data in assets.items()
                        if (model_and_audio and is_model_or_audio(name)) or (archive_textures and is_texture(name)))
        for name in manifest["owned_paths"]:
            if name not in payloads:
                continue
            member = "client/" + name
            if output.get(member) != payloads[name]:
                raise ValueError(f"Loose gameplay resource and native overlay differ: {name}")
            del output[member]
        manifest["owned_paths"] = [name for name in manifest["owned_paths"] if name not in payloads]
    overlay_assets = {name: data for name, data in assets.items() if name not in payloads}
    if not overlay_assets:
        raise ValueError("Expected a nonempty companion overlay")
    overlay = manifest["resource_overlay"]
    index, archive, _ = build_archive(overlay_assets, overlay_assets.__contains__)
    output[overlay["index"]], output[overlay["archive"]] = index, archive
    output[overlay["config"]] = (
        "[runtime]\nschema=1\nindex=resources.zdx\nindex_sha256=" + sha256(index).hexdigest()
        + "\narchive=resources.zpk\narchive_sha256=" + sha256(archive).hexdigest() + "\n"
    ).encode("ascii")
    overlay["paths"] = sorted(overlay_assets)
    manifest["files"] = {name: sha256(data).hexdigest() for name, data in output.items() if name != "manifest.json"}
    output["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    verified_overlay(output)
    return payloads, output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client_template", type=Path)
    parser.add_argument("unit_package", type=Path)
    parser.add_argument("new_test_root", type=Path)
    parser.add_argument("--model-and-audio", action="store_true", help="also archive model MODs and sound ZSDs")
    parser.add_argument("--archive-textures", action="store_true", help="also place the exact TXRs in the native test archive")
    args = parser.parse_args()
    template, source, output = (p.resolve() for p in (args.client_template, args.unit_package, args.new_test_root))
    if output.exists() or output.is_relative_to(template):
        parser.error("Select a new test directory outside the source client")
    payloads, client_files = extract_test_animations(read_unit_package(source), model_and_audio=args.model_and_audio,
                                                     archive_textures=args.archive_textures)
    append_payloads(template, output / "client-template", payloads)
    client_zip = output / "SDGO-UnitImport-Client.zip"
    _write_zip(client_zip, client_files)
    receipt = {"source_package_sha256": sha256(source.read_bytes()).hexdigest(),
               "test_package_sha256": sha256(client_zip.read_bytes()).hexdigest(),
               "animations_verified_in_native_archive": {name: sha256(data).hexdigest()
                                                         for name, data in payloads.items() if is_animation(name)}}
    if args.model_and_audio:
        receipt["model_and_audio_verified_in_native_archive"] = {
            name: sha256(data).hexdigest() for name, data in payloads.items() if is_model_or_audio(name)
        }
    if args.archive_textures:
        receipt["textures_verified_in_native_archive"] = {
            name: sha256(data).hexdigest() for name, data in payloads.items() if is_texture(name)
        }
    (output / "animation-control.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(payloads)} native archive gameplay entries")


if __name__ == "__main__":
    main()
