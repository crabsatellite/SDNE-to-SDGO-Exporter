"""Prepare a private comparison package without duplicate loose gameplay models."""
from __future__ import annotations

import argparse
from configparser import ConfigParser
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from owner.native_archive import read_archive_bytes
from owner.units.compiler import _write_zip


MAX_PACKAGE_BYTES = 160 * 1024 * 1024
MAX_RESOURCE_BYTES = 64 * 1024 * 1024


def remove_loose_gameplay_models(files: dict[str, bytes]) -> tuple[dict[str, bytes], list[str]]:
    manifest, assets = verified_overlay(files)
    listed = manifest["files"]
    loose = manifest["owned_paths"]
    chosen = [path for path in loose if path.startswith(("mdrs/", "anrs/")) and path.endswith((".mod", ".ani"))]
    output = files.copy()
    for path in chosen:
        member = "client/" + path
        if path not in assets or files.get(member) != assets[path]:
            raise ValueError(f"Loose gameplay resource and native overlay differ: {path}")
        del output[member]
        del listed[member]
    if chosen:
        manifest["owned_paths"] = [path for path in loose if "client/" + path in output]
        output["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")
    return output, chosen


def verified_overlay(files: dict[str, bytes]) -> tuple[dict, dict[str, bytes]]:
    manifest = json.loads(files["manifest.json"])
    if manifest["module"] != "unit_catalog" or manifest["schema_version"] != 1:
        raise ValueError("Expected a native unit_catalog publication")
    listed = manifest["files"]
    if listed.keys() != files.keys() - {"manifest.json"} or any(
        sha256(files[name]).hexdigest() != digest for name, digest in listed.items()
    ):
        raise ValueError("The source unit package does not match its manifest")
    overlay = manifest["resource_overlay"]
    if overlay["schema"] != 1:
        raise ValueError("Expected a single-part native overlay")
    config = PurePosixPath(overlay["config"])
    ini = ConfigParser(interpolation=None)
    ini.read_string(files[config.as_posix()].decode("utf-8-sig"))
    runtime = ini["runtime"]
    for kind, filename in (("index", "resources.zdx"), ("archive", "resources.zpk")):
        member = config.with_name(filename).as_posix()
        if (runtime[kind] != filename or overlay[kind] != member
                or runtime[kind + "_sha256"].lower() != sha256(files[member]).hexdigest()):
            raise ValueError(f"Native overlay {kind} does not match the runtime configuration")
    if runtime["schema"] != "1":
        raise ValueError("Expected a single-part native runtime configuration")
    declared = set(overlay["paths"])
    assets = read_archive_bytes(files[overlay["index"]], files[overlay["archive"]], declared.__contains__,
                                max_archive_bytes=MAX_PACKAGE_BYTES, max_resource_bytes=MAX_RESOURCE_BYTES,
                                max_total_bytes=MAX_PACKAGE_BYTES)
    if declared != assets.keys():
        raise ValueError("The native overlay does not contain its exact declared resource set")
    return manifest, assets


def read_unit_package(source: Path) -> dict[str, bytes]:
    if source.stat().st_size > MAX_PACKAGE_BYTES:
        raise ValueError("Source unit package exceeds 160 MiB")
    with ZipFile(source) as archive:
        entries = [item for item in archive.infolist() if not item.is_dir()]
        if (len(entries) > 4096 or sum(item.file_size for item in entries) > MAX_PACKAGE_BYTES
                or any(item.file_size > MAX_RESOURCE_BYTES for item in entries)
                or len({item.filename.casefold() for item in entries}) != len(entries)):
            raise ValueError("Source unit package exceeds the installer archive limits")
        return {item.filename: archive.read(item) for item in entries}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_package", type=Path)
    parser.add_argument("output_package", type=Path)
    args = parser.parse_args()
    source, output = args.source_package.resolve(), args.output_package.resolve()
    if output.exists() or source == output:
        parser.error("Choose a new output ZIP")
    files, omitted = remove_loose_gameplay_models(read_unit_package(source))
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_zip(output, files)
    print(json.dumps({"overlay_only_gameplay_paths": omitted,
                      "output_sha256": sha256(output.read_bytes()).hexdigest()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
