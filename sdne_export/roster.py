"""Resolve shipped SDNE resource references to private client assets."""
from __future__ import annotations

import argparse
from binascii import crc32
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
import struct
from xml.etree import ElementTree

from .inventory import unpack_tripack


ASSET_NAME = re.compile(r"[0-9A-F]{8}")
UNIT_DATA = r"Data\UnitData.bin"
ACTION_DATA = r"Data\ActionData.bin"
UNIT_GROWTH = r"Data\UnitGrowthData.bin"
NPC_DATA = r"Data\NpcData.bin"
NPC_ACTION_DATA = r"Data\NpcActionData.bin"
PREFAB_PATH_PREFIX = re.compile(rb"(?i)(?:models|scripts|textures|particles)[\\/]")
PREFAB_PATH_EXTENSIONS = (".model", ".anim", ".lua", ".xml", ".dds", ".vcolmesh")
PC_DESIGN = re.compile(r"^models\\character\\pc\\\d+\\(\d{5})_[^\\]+\\", re.I)
TEXTURE_PATH = re.compile(r"(?i)(?:^|[\\/])(textures[\\/].+\.dds)$")
UNIT_FIELDS = struct.Struct("<41I5B6I")


def normalize_resource_name(name: str) -> str:
    path = PureWindowsPath(name)
    if path.anchor or not path.parts or ".." in path.parts:
        raise ValueError(f"Expected a project-relative SDNE resource name: {name!r}")
    return str(path).lower()


def resource_crc(name: str) -> str:
    return f"{crc32(normalize_resource_name(name).encode('ascii')):08X}"


class AssetIndex:
    """Index CRC names from a single extracted client tree."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.assets = {}
        for path in sorted((self.root / "Assets").glob("Asset*/*")):
            if not ASSET_NAME.fullmatch(path.name) or path.is_symlink() or not path.is_file():
                continue
            if path.name in self.assets:
                raise ValueError(f"Repeated CRC name {path.name} in managed Assets tree")
            self.assets[path.name] = path
        if not self.assets:
            raise ValueError(f"No hashed SDNE resources found under {self.root}")

    def resolve(self, logical_name: str) -> Path | None:
        return self.assets.get(resource_crc(logical_name))

    @lru_cache(maxsize=4096)
    def describe(self, logical_name: str) -> dict:
        name_hash = resource_crc(logical_name)
        path = self.assets.get(name_hash)
        descriptor = {"logical_path": logical_name, "crc32": name_hash}
        if path is None:
            return descriptor | {"asset_path": None}
        raw = path.read_bytes()
        payload = unpack_tripack(raw)
        return descriptor | {
            "asset_path": path.relative_to(self.root).as_posix(),
            "stored_sha256": sha256(raw).hexdigest(),
            "decoded_sha256": sha256(payload).hexdigest(),
            "decoded_bytes": len(payload),
            "decoded_header_hex": payload[:8].hex(),
        }

    def read(self, logical_name: str) -> bytes:
        path = self.resolve(logical_name)
        if path is None:
            raise FileNotFoundError(logical_name)
        return unpack_tripack(path.read_bytes())


def resolve_assets(root: Path, logical_names: list[str]) -> dict[str, Path | None]:
    index = AssetIndex(root)
    return {name: index.resolve(name) for name in logical_names}


def read_string(data: bytes, offset: int) -> tuple[str, int]:
    size, = struct.unpack_from("<I", data, offset)
    start = offset + 4
    end = start + size
    if end > len(data):
        raise ValueError(f"Truncated VArchive string at offset {offset:#x}")
    return data[start:end].decode("utf-8"), end


def parse_unit_data(data: bytes, *, include_combat_references: bool = False,
                    include_base_combat: bool = False) -> list[dict]:
    """Read the complete version-zero UnitData or NpcData table."""
    version, count = struct.unpack_from("<HI", data)
    if version != 0:
        raise ValueError(f"Unsupported UnitData version {version}")
    offset = 6
    rows = []
    for _ in range(count):
        start = offset
        unit_id, flag = struct.unpack_from("<IB", data, offset)
        name, offset = read_string(data, offset + 5)
        prefab, offset = read_string(data, offset)
        fields_start = offset
        fields = UNIT_FIELDS.unpack_from(data, offset)
        extra_script, offset = read_string(data, offset + UNIT_FIELDS.size)
        if not name or (prefab and not prefab.lower().endswith(".vprefab")):
            raise ValueError(f"Unexpected UnitData record at {start:#x}")
        rows.append({
            "unit_id": unit_id,
            "name": name,
            "row_start": start,
            "row_end": offset,
            "status_byte": flag,
            "prefab_logical_path": prefab or None,
            "type_id": fields[0],
            "action_ids": list(fields[36:40]),
            "form_slots": list(fields[48:50]),
            "extra_script_logical_path": extra_script or None,
        })
        if include_combat_references:
            rows[-1]["action_fields"] = {
                f"{0x14 + index * 4:#x}": fields[index] for index in range(34, 41)
            } | {"0xc0": fields[46]}
            rows[-1]["unclassified_reference_0xc4"] = fields[47]
        if include_base_combat:
            hp, melee, ranged, critical = struct.unpack_from("<iiif", data, fields_start + 0x30 - 0x14)
            defense = struct.unpack_from("<2i", data, fields_start + 0x44 - 0x14)
            resistance = struct.unpack_from("<3f", data, fields_start + 0x68 - 0x14)
            rows[-1]["base_combat"] = {
                "hit_points": hp, "melee_attack": melee, "ranged_attack": ranged,
                "critical_damage_stat": critical, "melee_defense": defense[0], "ranged_defense": defense[1],
                "resistance_by_attack_attribute": list(resistance),
            }
    if offset != len(data) or len({row["unit_id"] for row in rows}) != count:
        raise ValueError("UnitData failed complete extent or unique ID validation")
    ids = {row["unit_id"] for row in rows}
    if any(form and form not in ids for row in rows for form in row["form_slots"]):
        raise ValueError("UnitData form slots reference unknown unit IDs")
    return rows


def parse_unit_growth(data: bytes) -> dict[int, str]:
    version, count = struct.unpack_from("<HI", data)
    if version != 0:
        raise ValueError(f"Unsupported UnitGrowthData version {version}")
    for extra in (0, 4):
        offset = 6
        rows = {}
        try:
            for _ in range(count):
                unit_id, = struct.unpack_from("<I", data, offset)
                name, end = read_string(data, offset + 5)
                offset = end + extra + struct.calcsize("<10f")
                if unit_id in rows or offset > len(data):
                    raise ValueError("UnitGrowthData repeated ID or invalid row extent")
                rows[unit_id] = name
            if offset == len(data):
                return rows
        except (ValueError, UnicodeDecodeError, struct.error):
            continue
    raise ValueError("UnitGrowthData failed complete extent validation")


def prefab_resources(data: bytes) -> dict[str, int]:
    """Retain project resource path occurrences from VArchive strings."""
    resources = {}
    for match in PREFAB_PATH_PREFIX.finditer(data):
        start = match.start()
        if start < 4:
            continue
        try:
            name, _ = read_string(data, start - 4)
        except ValueError:
            continue
        if name.isascii() and name.isprintable() and name.lower().endswith(PREFAB_PATH_EXTENSIONS):
            resources.setdefault(normalize_resource_name(name), start)
    return resources


ACTION_FLOAT_FIELDS = frozenset({
    0x40, 0x50, 0x54, 0x58, 0x64, 0x78, 0x84, 0x88, 0x98, 0xA4, 0xB8,
    0xD4, 0xD8, 0xDC, 0xFC, 0x100, 0x104, 0x108, 0x10C, 0x110, 0x138, 0x140, 0x144,
})
ACTION_BYTE_FIELDS = frozenset({0x2C, 0x5C, 0x80, 0x8C, 0xCC, 0xE8, 0x14C})


def _action_fields(data: bytes, offset: int, start: int, end: int, result: dict | None) -> int:
    for field in range(start, end, 4):
        size = 1 if field in ACTION_BYTE_FIELDS else 4
        raw = data[offset:offset + size]
        if len(raw) != size:
            raise ValueError(f"Truncated ActionData field {field:#x} at {offset:#x}")
        if result is not None:
            wire_type = "u8" if size == 1 else "float32" if field in ACTION_FLOAT_FIELDS else "word32"
            result[f"{field:#x}"] = {"wire_type": wire_type, "file_offset": offset, "hex": raw.hex()}
        offset += size
    return offset


def _parse_action_data_layout(data: bytes, *, include_parameters: bool, extended_201508: bool) -> dict[int, dict]:
    version, count = struct.unpack_from("<HI", data)
    if version != 0:
        raise ValueError(f"Unsupported ActionData version {version}")
    offset = 6
    actions = {}
    for _ in range(count):
        start = offset
        action_id, flag = struct.unpack_from("<IB", data, offset)
        label, offset = read_string(data, offset + 5)
        unit_id, = struct.unpack_from("<I", data, offset)
        action_name, offset = read_string(data, offset + 4)
        animation, offset = read_string(data, offset)
        parameters = {} if include_parameters else None
        offset = _action_fields(data, offset, 0x1C, 0x74, parameters)
        object_path, offset = read_string(data, offset)
        offset = _action_fields(data, offset, 0x78, 0x7C, parameters)
        collision_mesh, offset = read_string(data, offset)
        offset = _action_fields(data, offset, 0x80, 0xF0, parameters)
        strings = {"0x74": object_path, "0x7c": collision_mesh}
        for field in (0xF0, 0xF4, 0xF8):
            strings[f"{field:#x}"], offset = read_string(data, offset)
        offset = _action_fields(data, offset, 0xFC, 0x114, parameters)
        if extended_201508:
            strings["0x114"], offset = read_string(data, offset)
            strings["0x118"], offset = read_string(data, offset)
            if offset + 12 > len(data):
                raise ValueError(f"Truncated ActionData extra words at {offset:#x}")
            if parameters is not None:
                for idx_w, foff in enumerate((0x11C, 0x120, 0x124)):
                    raw = data[offset + idx_w * 4:offset + (idx_w + 1) * 4]
                    parameters[f"{foff:#x}"] = {"wire_type": "float32" if idx_w == 0 else "word32",
                                                "file_offset": offset + idx_w * 4, "hex": raw.hex()}
            offset += 12
            for field in (0x128, 0x12C, 0x130):
                strings[f"{field:#x}"], offset = read_string(data, offset)
            strings["0x134_ext"], offset = read_string(data, offset)
            if offset + 4 > len(data):
                raise ValueError(f"Truncated ActionData word at {offset:#x}")
            offset += 4
            strings["0x13c_cinema"], offset = read_string(data, offset)
            if offset + 26 > len(data):
                raise ValueError(f"Truncated ActionData tail at {offset:#x}")
            offset += 26
        else:
            for field in range(0x114, 0x134, 4):
                strings[f"{field:#x}"], offset = read_string(data, offset)
            offset = _action_fields(data, offset, 0x134, 0x150, parameters)
        for field in (0x150, 0x154):
            strings[f"{field:#x}"], offset = read_string(data, offset)
        if action_id in actions:
            raise ValueError(f"Repeated ActionData ID {action_id}")
        actions[action_id] = {
            "action_id": action_id,
            "status_byte": flag,
            "unit_id": unit_id,
            "row_start": start,
            "row_end": offset,
            "label": label,
            "name": action_name,
            "sequence": animation,
            "other_strings_by_native_offset": {field: value for field, value in strings.items() if value},
        }
        if include_parameters:
            actions[action_id]["parameters_by_native_offset"] = parameters
            actions[action_id]["row_sha256"] = sha256(data[start:offset]).hexdigest()
    if offset != len(data):
        raise ValueError("ActionData failed complete extent validation")
    return actions


def parse_action_data(data: bytes, *, include_parameters: bool = False) -> dict[int, dict]:
    """Read version-zero ActionData (supporting both 06072015 and 2015-08-27 schemas)."""
    for extended in (False, True):
        try:
            return _parse_action_data_layout(data, include_parameters=include_parameters, extended_201508=extended)
        except (ValueError, UnicodeDecodeError, struct.error):
            continue
    raise ValueError("ActionData failed complete extent validation")


def model_materials(index: AssetIndex, model: str) -> dict:
    material_path = model + r"_data\materials.xml"
    material = index.describe(material_path)
    if material["asset_path"] is None:
        return material
    xml = ElementTree.fromstring(index.read(material_path))
    textures = set()
    for node in xml.iter():
        for value in node.attrib.values():
            texture = TEXTURE_PATH.search(value)
            if texture is not None:
                textures.add(normalize_resource_name(texture[1]))
    return material | {"textures": [index.describe(path) for path in sorted(textures)]}


def pc_manifest_models(index: AssetIndex) -> dict[int, dict[str, list[str]]]:
    """Read model names from authored resource manifests under numbered PC folders."""
    by_id = defaultdict(lambda: defaultdict(list))
    for path in index.assets.values():
        raw = path.read_bytes()
        payload = unpack_tripack(raw)
        if not payload.startswith(b"<root>") or b"<Resources Version=" not in payload[:200]:
            continue
        try:
            xml = ElementTree.fromstring(payload)
        except ElementTree.ParseError:
            continue
        for node in xml.findall("./Resources/Resource"):
            logical = node.get("Filename", "").replace("/", "\\").lower()
            match = PC_DESIGN.match(logical)
            if match and node.get("Manager") == "Static/Dynamic Meshes" and logical.endswith(".model"):
                by_id[int(match[1])][logical].append(path.relative_to(index.root).as_posix())
    return by_id


def bind_unit_resources(index: AssetIndex, row: dict) -> None:
    prefab = row["prefab_logical_path"]
    extra_script = row["extra_script_logical_path"]
    row["prefab"] = index.describe(prefab) if prefab else None
    row["extra_script"] = index.describe(extra_script) if extra_script else None
    resources = prefab_resources(index.read(prefab)) if prefab and index.resolve(prefab) else {}
    row["prefab_resources"] = [
        index.describe(path) | {"prefab_offset": resources[path]} for path in sorted(resources)
    ]
    row["prefab_models"] = [
        index.describe(path) | {"materials": model_materials(index, path)}
        for path in sorted(resources) if path.endswith(".model")
    ]


def build_roster(root: Path) -> dict:
    index = AssetIndex(root)
    rows = parse_unit_data(index.read(UNIT_DATA))
    growth = parse_unit_growth(index.read(UNIT_GROWTH))
    manifests = pc_manifest_models(index)
    ids = {row["unit_id"] for row in rows}
    action_rows = parse_action_data(index.read(ACTION_DATA))
    npc_rows = parse_unit_data(index.read(NPC_DATA))
    npcs = {row["unit_id"]: row for row in npc_rows}
    npc_actions = parse_action_data(index.read(NPC_ACTION_DATA))
    for row in npc_rows:
        bind_unit_resources(index, row)
        row["action_references"] = [
            {"slot": slot, "action_id": action, "npc_action_data_record": npc_actions.get(action)}
            for slot, action in enumerate(row["action_ids"], 1) if action
        ]
    for row in rows:
        unit_id = row["unit_id"]
        row["growth_label"] = growth.get(unit_id)
        row["action_references"] = [
            {"slot": slot, "action_id": action,
             "action_data_record": action_rows.get(action), "npc_action_data_record": npc_actions.get(action)}
            for slot, action in enumerate(row["action_ids"], 1) if action
        ]
        bind_unit_resources(index, row)
        if not row["prefab_models"]:
            row["design_model_candidates"] = [
                index.describe(path) | {"manifest_paths": sources, "materials": model_materials(index, path)}
                for path, sources in sorted(manifests.get(unit_id, {}).items())
            ]
            row["npc_visual_candidate_ids_from_action_owner"] = sorted({
                npc_actions[action]["unit_id"] for action in row["action_ids"]
                if action in npc_actions and npc_actions[action]["unit_id"] in npcs
            })
    return {
        "source_asset": "client.sdne.06072015.original",
        "source_tables": {path: index.describe(path) for path in
                          (UNIT_DATA, UNIT_GROWTH, ACTION_DATA, NPC_DATA, NPC_ACTION_DATA)},
        "table_record_counts": {UNIT_DATA: len(rows), UNIT_GROWTH: len(growth), ACTION_DATA: len(action_rows),
                                NPC_DATA: len(npc_rows), NPC_ACTION_DATA: len(npc_actions)},
        "unit_rows": rows,
        "npc_rows": npc_rows,
        "growth_ids_without_unit_row": sorted(growth.keys() - ids),
        "design_resource_ids_without_unit_row": {
            str(unit_id): [index.describe(path) | {"manifest_paths": sources}
                           for path, sources in sorted(models.items())]
            for unit_id, models in sorted(manifests.items()) if unit_id not in ids
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted SDNE client root with Assets directory")
    parser.add_argument("output", type=Path, help="Destination for the private authored roster JSON")
    args = parser.parse_args()
    result = build_roster(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result['unit_rows'])} UnitData rows to {args.output}")


if __name__ == "__main__":
    main()
