"""Read authored animation timestamps and effect bindings from source assets."""
from __future__ import annotations

from hashlib import sha256
import math
import struct

from .roster import read_string


def _count(data: bytes, offset: int, minimum_record_size: int) -> tuple[int, int]:
    count, = struct.unpack_from("<I", data, offset)
    offset += 4
    if count > (len(data) - offset) // minimum_record_size:
        raise ValueError(f"Record count exceeds the source extent at {offset - 4:#x}")
    return count, offset


def _tail(data: bytes, offset: int) -> dict:
    return {"offset": offset, "bytes": len(data) - offset, "sha256": sha256(data[offset:]).hexdigest()}


def parse_transition_events(data: bytes) -> dict:
    """Read the clip events at the front of a VTRA v4 stream.

    Graph and blend records follow these sequences. Their original byte range
    is preserved as evidence until a graph reader can consume them.
    """
    if struct.unpack_from("<I4sB", data) != (31, b"VTRA", 4):
        raise ValueError("Unsupported transition animation event header")
    file_count, offset = _count(data, 9, 7)
    files = []
    for _ in range(file_count):
        if data[offset] != 4:
            raise ValueError("Unsupported transition animation library type")
        name, offset = read_string(data, offset + 1)
        if not name:
            raise ValueError("Transition animation library must have a name")
        files.append({"name": name, "flags": data[offset]})
        offset += 1
    clip_count, offset = _count(data, offset, 19)
    clips = {}
    for _ in range(clip_count):
        start = offset
        if data[offset] != 4:
            raise ValueError("Unsupported transition clip type")
        library, offset = read_string(data, offset + 1)
        clip, offset = read_string(data, offset)
        option, policy = struct.unpack_from("<BI", data, offset)
        offset += 5
        if policy not in (0, 1):
            raise ValueError(f"Unsupported transition clip policy {policy} in {clip!r}")
        if policy:
            count, offset = _count(data, offset, 4)
            if count:
                raise ValueError(f"Unsupported transition clip policy entries in {clip!r}")
        event_count, offset = _count(data, offset, 10)
        events = []
        for _ in range(event_count):
            event_start = offset
            seconds, event_type = struct.unpack_from("<fB", data, offset)
            name, offset = read_string(data, offset + 5)
            flags = data[offset]
            offset += 1
            if not math.isfinite(seconds) or seconds < 0 or not name:
                raise ValueError(f"Invalid transition event in {clip!r}")
            events.append({"name": name, "seconds": seconds, "type": event_type,
                           "flags": flags, "file_offset": event_start})
        if not clip or (library, clip) in clips:
            raise ValueError(f"Missing or repeated transition clip {library!r}/{clip!r}")
        clips[library, clip] = {"library": library, "name": clip, "option": option,
                                "policy": policy, "file_offset": start, "events": events}
    return {"libraries": files, "clips": list(clips.values()), "unparsed_graph": _tail(data, offset)}


def parse_effect_bindings(data: bytes) -> dict:
    """Read the named bindings in a v2 or v3 .event file cleanly."""
    version, = struct.unpack_from("<H", data)
    if version not in (2, 3):
        raise ValueError(f"Unsupported effect event version {version}")
    clip_count, offset = _count(data, 2, 8)
    clips = {}
    for _ in range(clip_count):
        name, offset = read_string(data, offset)
        event_count, offset = _count(data, offset, 8)
        events = {}
        for _ in range(event_count):
            event, offset = read_string(data, offset)
            count, offset = _count(data, offset, 36)
            bindings = []
            for _ in range(count):
                words = struct.unpack_from("<9I", data, offset)
                bindings.append({"file_offset": offset, "words": words})
                offset += 36
            if not event or event in events:
                raise ValueError(f"Missing or repeated effect binding {name!r}/{event!r}")
            events[event] = bindings
        if not name or name in clips:
            raise ValueError(f"Missing or repeated effect clip {name!r}")
        clips[name] = events
    return {"version": version, "clips": clips, "unparsed_effect_table": _tail(data, offset)}


def parse_effect_target_prefix(data: bytes, offset: int) -> dict:
    """Decode known TriAnim targets (v2 & v3) and retain any undecoded suffix."""
    version = struct.unpack_from("<H", data)[0]
    if version not in (2, 3):
        raise ValueError("Unsupported TriAnim effect target table")
    header_step = 40 if version == 2 else 41
    target_count, offset = _count(data, offset, 44)
    targets = []
    for identity in range(target_count):
        start = offset
        kind, selector, bone, *transform = struct.unpack_from("<Iii7f", data, offset)
        if kind not in (0, 1, 2):
            return {"declared_count": target_count, "targets": targets,
                    "unparsed_targets": {**_tail(data, start), "first_kind": kind, "first_index": identity}}
        if not all(math.isfinite(value) for value in transform):
            raise ValueError(f"Nonfinite TriAnim target transform: {identity}")
        offset += header_step
        if kind in (0, 2):
            resource, offset = read_string(data, offset)
            parameters = {}
            if kind == 2:
                *values, flags = struct.unpack_from("<3fB", data, offset)
                parameters = {"sound_values": values, "sound_flags": flags}
                offset += 13
        elif kind == 1:
            fields = struct.unpack_from("<I4fif", data, offset)
            resource, offset = read_string(data, offset + 28)
            last, = struct.unpack_from("<f", data, offset)
            parameters = {"light_fields": fields, "light_final_value": last}
            offset += 4
        targets.append({
            "index": identity, "file_offset": start, "kind": ("particle", "light", "sound")[kind],
            "selector": selector, "bone_index": bone, "position": transform[:3],
            "quaternion_wire": transform[3:], "resource": resource, "parameters": parameters,
            "record_sha256": sha256(data[start:offset]).hexdigest(),
        })
    if offset != len(data):
        raise ValueError("TriAnim target map does not cover the full source file")
    return {"declared_count": target_count, "targets": targets, "unparsed_targets": None}


def _parse_targets_resilient(data: bytes, offset: int, version: int) -> dict[int, str]:
    """Recover `{target_index: sound_resource}` across v2 and v3 `.event` files, including files with decals (`kind=3`)."""
    import re
    header_step = 40 if version == 2 else 41
    target_count, off_t = _count(data, offset, 1)
    sounds: dict[int, str] = {}
    tid = 0
    while tid < target_count and off_t + 40 <= len(data):
        kind, _sel, bone, *transform = struct.unpack_from("<Iii7f", data, off_t)
        if kind in (0, 1, 2) and -1 <= bone <= 512 and all(math.isfinite(x) for x in transform):
            try:
                pos = off_t + header_step
                if kind in (0, 2):
                    res, pos = read_string(data, pos)
                    low_r = res.lower()
                    if (kind == 0 and (low_r.endswith(".xml") or "particles" in low_r)) or (
                        kind == 2 and (low_r.endswith((".mp3", ".wav", ".ogg")) or "sound" in low_r)
                    ):
                        if kind == 2:
                            pos += 13
                            sounds[tid] = res
                        off_t = pos
                        tid += 1
                        continue
                elif kind == 1:
                    _res, pos = read_string(data, pos + 28)
                    off_t = pos + 4
                    tid += 1
                    continue
            except Exception:
                pass
        match = re.search(rb"(?i)(?:Particles|Sound)[\\/][^\x00]{4,160}\.(?:xml|mp3|wav|ogg)", data[off_t:])
        if not match:
            break
        str_off = off_t + match.start()
        hdr_off = str_off - 4 - header_step
        decal_cnt = len(re.findall(rb"(?i)Shaders[\\/]ProjectedDecals\.Shaderlib", data[off_t:str_off]))
        tid += max(1, decal_cnt)
        if hdr_off >= off_t and struct.unpack_from("<I", data, hdr_off)[0] in (0, 2):
            off_t = hdr_off
        else:
            is_snd = data[str_off:str_off + 5].lower() == b"sound"
            if is_snd:
                sounds[tid] = data[str_off:off_t + match.end()].decode("ascii", "ignore")
            off_t = off_t + match.end() + (13 if is_snd else 0)
            tid += 1
    return sounds


def extract_unit_clip_sounds(
    index, model_path: str, anim_paths: list[str], *,
    clip_sources: dict[str, str] | None = None,
) -> dict[str, list[tuple[float | None, str]]]:
    """Join sound bindings to the selected animation library, preserving repeat cues.

    None denotes an unresolved clock. Callers must never guess its position.
    Integrity and format failures propagate instead of producing silent exports.
    """
    def stem(path: str) -> str:
        return path.replace("/", "\\").rsplit(".", 1)[0].lower()

    def variants(base: str) -> tuple[str, ...]:
        return tuple(dict.fromkeys((base, base.removesuffix("_all"))))

    model = stem(model_path)
    sources = {key.lower(): stem(path) for key, path in (clip_sources or {}).items()}
    banks = dict.fromkeys(b for path in [model_path, *anim_paths] for b in variants(stem(path)))
    clocks: dict[tuple[str, str, str], list[float]] = {}
    for bank in banks:
        path = bank + ".vtransition"
        if not index.resolve(path):
            continue
        for clip in parse_transition_events(index.read(path))["clips"]:
            library = stem(clip["library"]).rsplit("\\", 1)[-1]
            if library != bank.rsplit("\\", 1)[-1]:
                continue
            for event in clip["events"]:
                key = (bank, clip["name"].lower(), event["name"].lower())
                clocks.setdefault(key, []).append(event["seconds"])

    result: dict[str, list[tuple[float | None, str]]] = {}
    for bank in banks:
        path = bank + ".event"
        if not index.resolve(path):
            continue
        data = index.read(path)
        parsed = parse_effect_bindings(data)
        version = parsed["version"]
        targets = _parse_targets_resilient(data, parsed["unparsed_effect_table"]["offset"], version)
        for name, events in parsed["clips"].items():
            clip = name.lower()
            if clip_sources is not None and clip not in sources:
                continue
            selected = variants(sources.get(clip, bank))
            # A model can bind events on a clip borrowed from a common library.
            if bank not in selected and bank not in variants(model):
                continue
            for event, bindings in events.items():
                times = next((clocks[b, clip, event.lower()] for b in selected
                              if (b, clip, event.lower()) in clocks), [None])
                for binding in bindings:
                    words = binding["words"]
                    if version == 3 and words[0] != 4:
                        continue
                    sound = targets.get(words[version - 2])
                    if not sound:
                        continue
                    if index.resolve(sound) is None:
                        raise FileNotFoundError(f"{path}: missing sound {sound} for {name}/{event}")
                    out = result.setdefault(clip, [])
                    for t in times:
                        if (t, sound) not in out:
                            out.append((t, sound))
    for cues in result.values():
        # A legacy event alias and its renamed event can target the same
        # sound. Retain every distinct timed occurrence, never add a guess.
        timed = {sound for t, sound in cues if t is not None}
        cues[:] = [(t, sound) for t, sound in cues if t is not None or sound not in timed]
        cues.sort(key=lambda cue: math.inf if cue[0] is None else cue[0])
    return result


def parse_effect_targets(data: bytes, offset: int) -> list[dict]:
    """Require the complete v2 particle, light, and sound target map."""
    result = parse_effect_target_prefix(data, offset)
    if tail := result["unparsed_targets"]:
        raise ValueError(f"Unsupported TriAnim target kind {tail['first_kind']} at {tail['offset']:#x}")
    return result["targets"]


def source_event_frame(clip: dict, name: str, fps: int) -> int:
    """Convert a uniquely named authored event to its nearest native frame."""
    if fps <= 0:
        raise ValueError("Native event timing requires a positive frame rate")
    matches = [event["seconds"] for event in clip["events"] if event["name"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one authored event {name!r} in {clip['name']!r}")
    seconds = matches[0]
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid authored event time for {name!r}")
    return math.floor(seconds * fps + 0.5)
