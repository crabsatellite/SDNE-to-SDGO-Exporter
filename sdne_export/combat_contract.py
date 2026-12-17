"""Read the original weapon's action table and verify gameplay clocks after serialization."""
from __future__ import annotations

import hashlib
import re
import struct

from owner.maps import ani_format, mod_format


def weapon_actions(raw: bytes) -> dict:
    """Melee entry, chase and combo rows have separate roles. Numeric suffixes are not phase IDs."""
    if len(raw) != 1871:
        raise ValueError("Expected a native weapon record")
    def name(offset: int) -> str:
        return mod_format.decode_wstr(raw[offset:offset+100])[0].strip()
    entries = [name(0x19C), name(0x200)]
    main = [name(0x265 + 100 * n) for n in range(5)]
    melee = raw[106] == 1
    count = raw[0x264]
    if melee and (count > len(main) or not all(main[:count])):
        raise ValueError("Incomplete native melee sequence")
    banks = sorted({int(m[1]) for label in entries + main
                    if (m := re.match(r"atk0([1-9])(?:_|$)", label, re.I))})
    return {
        "entry": entries, "stages": main, "banks": banks,
        "combo": main[:count] if melee else [],
        "attack_speed": struct.unpack_from("<f", raw, 118)[0],
    }


def verify_weapon(reference: bytes, candidate: bytes, weapon_id: int) -> dict:
    """Allow the new identity and five presentation strings only."""
    actions = weapon_actions(reference)
    if len(candidate) != len(reference) or struct.unpack_from("<I", candidate)[0] != weapon_id:
        raise ValueError("Unexpected weapon identity or length after export")
    normalized = bytearray(candidate)
    for start, length in ((0, 4), (164, 60), (224, 60), (288, 60), (348, 60), (1465, 100)):
        normalized[start:start + length] = reference[start:start + length]
    if normalized != reference:
        offset = next(i for i, (a, b) in enumerate(zip(reference, normalized)) if a != b)
        raise ValueError(f"Weapon {weapon_id} changed gameplay data at {offset:#x}")
    return actions


def bind_banks(slots: dict) -> dict:
    """Return animation-bank -> equipment slot. Never reassign the logical weapon rows."""
    banks = {}
    for slot, binding in slots.items():
        for bank in binding["native_actions"]["banks"]:
            if banks.setdefault(bank, slot) != slot:
                raise ValueError(f"Native attack bank {bank} has ambiguous weapon ownership")
    return banks


def gameplay_clock(events):
    # 12 sends an application event, 15 moves the actor, 17 changes speed.
    # Do not treat any of these as an audio command or clamp terminal events.
    if not events:
        return []
    return [(fr, record) for fr, records in events.frames for record in records
            if len(record) == mod_format.ANIM_EVENT_SIZE and struct.unpack_from("<i", record, 4)[0] in (12, 15, 17)]


def describe_clock(events):
    rows = gameplay_clock(events)
    return {
        "dispatch": [[fr, int(struct.unpack_from("<f", rec, 8)[0])] for fr, rec in rows
                     if struct.unpack_from("<i", rec, 4)[0] == 12],
        "speed": [[fr, round(struct.unpack_from("<f", rec, 8)[0], 6)] for fr, rec in rows
                  if struct.unpack_from("<i", rec, 4)[0] == 17],
        "displacements": sum(struct.unpack_from("<i", rec, 4)[0] == 15 for _, rec in rows),
        "sha256": hashlib.sha256(b"".join(struct.pack("<i", fr) + rec for fr, rec in rows)).hexdigest(),
    }


def verify_clocks(stock, candidate, resources, baseline, chosen):
    """Compare the re-parsed frame event bytes and corresponding native ANI, not the export plan."""
    actual = {a.name: a for a in candidate.animations}
    result = {}
    for ref in stock.animations:
        if not ref.anim_file:
            continue
        name = ref.name
        low = name.lower()
        if not low.startswith(("atk", "wait", "run", "boost", "jump", "guard", "swap", "change")):
            continue
        action = actual.get(name)
        if action is None or not action.anim_file:
            raise ValueError(f"{name}: missing action")
        if gameplay_clock(ref.events) != gameplay_clock(action.events):
            raise ValueError(f"{name}: native event, displacement or rate changed")
        native = ref.anim_file.replace("\\", "/").lower()
        output = action.anim_file.replace("\\", "/").lower()
        ref_ani = ani_format.parse_ani(baseline.read(native))
        raw = resources[output] if output in resources else baseline.read(output)
        baked = ani_format.parse_ani(raw)
        if ref_ani.num_frames != baked.num_frames:
            raise ValueError(f"{name}: changed native duration {ref_ani.num_frames} -> {baked.num_frames}")
        result[name] = dict(native=native, output=output, frames=baked.num_frames,
                            source=chosen.get(name, "stock"), **describe_clock(action.events))
    return result


def restore_funnel_nodes(unit, original, model, weapons):
    """Preserve the launcher's ordered node table and its related rack fields.

    The client reads the weapon display row as an indexed list for these
    range types. A generic equipment visibility string cannot replace it.
    """
    available = {node.name.casefold() for node in model.nodes}
    launchers = {}
    for slot, weapon in weapons.items():
        if weapon[106] not in (4, 6, 7):
            continue
        if slot not in (1, 2, 3):
            raise ValueError("Funnel launcher must use an ordinary slot")
        offset = 0x326 + 300 * (slot - 1)
        raw = mod_format.decode_wstr(original[offset:offset + 300])[0].strip()
        names = [name.strip() for name in raw.rstrip(";").split(";")]
        count = struct.unpack_from("<H", weapon, 124)[0]
        if not count or len(names) < count or any(not name for name in names):
            raise ValueError(f"Incomplete funnel launch list in slot {slot}: expected {count} entries")
        missing = [name for name in names if name.casefold() not in available]
        if missing:
            raise ValueError(f"Missing funnel model nodes in slot {slot}: {missing}")
        unit[offset:offset + 300] = original[offset:offset + 300]
        launchers[slot] = names
    if launchers:
        # The companion rack list is used for returning emitters and
        # switching weapons. A melee-tip fallback must never replace it.
        for start, size in ((0x6AA, 300), (0xB5A, 200), (0xCEA, 200), (0xE7A, 200)):
            unit[start:start + size] = original[start:start + size]
    return launchers
