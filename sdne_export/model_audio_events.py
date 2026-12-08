"""Verified native `.mod` CFrameEventSys audio protocol and `.zsd` validator."""
from __future__ import annotations

import io
import math
from pathlib import PurePosixPath
import struct
from typing import Sequence
import wave

from owner.maps import mod_format


SOUND_RESOURCE_TYPE = 0x30000
EVENT_PLAY_3D_SOUND = 11
EVENT_SET_SAMPLE_VOLUME = 12
EVENT_PRELOAD_RESOURCE = 14
EXPECTED_SAMPLE_RATE = 44100
EXPECTED_CHANNELS = 1
EXPECTED_SAMPLE_WIDTH = 2


def normalize_sound_vpath(vpath: str) -> str:
    """Normalize a virtual sound path into lowercase forward-slash `sdrs/*.zsd` form."""
    norm = vpath.strip().replace("\\", "/").lower()
    if not norm.startswith("sdrs/") or not norm.endswith(".zsd") or ".." in norm or "/" in norm[5:]:
        raise ValueError(f"Expected sdrs/<leaf>.zsd path, got {vpath!r}")
    if len(norm.encode("utf-16-le")) >= mod_format.RESOURCE_PATH_SIZE:
        raise ValueError(f"Sound resource path exceeds 0x40 bytes: {vpath!r}")
    return norm


def validate_zsd_3d_wav(raw: bytes) -> dict[str, int]:
    """Verify `.zsd` holds uncompressed PCM16 mono 44100 Hz WAV audio for Miles 3D playback."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) < 44 or raw[:4] != b"RIFF":
        raise ValueError("ZSD payload is not a valid RIFF WAVE buffer")
    with wave.open(io.BytesIO(raw), "rb") as audio:
        channels = audio.getnchannels()
        rate = audio.getframerate()
        width = audio.getsampwidth()
        comptype = audio.getcomptype()
        frames = audio.getnframes()
        samples = audio.readframes(frames)
    if comptype != "NONE" or width != EXPECTED_SAMPLE_WIDTH:
        raise ValueError(f"ZSD must be PCM16 (got comptype={comptype!r}, width={width})")
    if channels != EXPECTED_CHANNELS or rate != EXPECTED_SAMPLE_RATE:
        raise ValueError(f"ZSD 3D sound must be mono 44100 Hz (got ch={channels}, rate={rate})")
    if frames <= 0 or not samples:
        raise ValueError("ZSD contains zero audio frames")
    peak = max(abs(val) for (val,) in struct.iter_unpack("<h", samples[: min(len(samples), frames * 2)]))
    if peak == 0:
        raise ValueError("ZSD audio waveform is completely silent")
    return {"channels": channels, "rate": rate, "width": width, "frames": frames, "peak": peak}


def _encode_resource_slot(vpath: str) -> bytes:
    win = vpath.replace("/", "\\").encode("utf-16-le") + b"\0\0"
    if len(win) > mod_format.RESOURCE_PATH_SIZE:
        raise ValueError(f"Resource path does not fit 0x40 bytes: {vpath!r}")
    return win.ljust(mod_format.RESOURCE_PATH_SIZE, b"\0")


def build_sound_preload_event(res_index: int, zsd_vpath: str) -> bytes:
    """Build the frame -1 CFrameEventSys::LoadRes preload record for a sound resource."""
    norm = normalize_sound_vpath(zsd_vpath)
    leaf = PurePosixPath(norm).name
    head = struct.pack("<11i", res_index, EVENT_PRELOAD_RESOURCE, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    tail = mod_format.encode_wstr(leaf, 128)
    return head + tail


def build_sound_play_event(res_index: int) -> bytes:
    """Build an in-timeline `cmd=11` Play3DSound AnimEvent (`w2` is float32 resource index)."""
    if res_index < 0:
        raise ValueError(f"Invalid sound resource index {res_index}")
    return struct.pack("<iif8i", -1, EVENT_PLAY_3D_SOUND, float(res_index), 0, 0, 0, 0, 0, 0, 0, 0) + b"\0" * 128


def clamp_trigger_frame(frame: int, num_frames: int) -> int:
    """Clamp an event frame strictly inside active CModel playback bounds `[1, num_frames - 2]` when `num_frames >= 3`."""
    if num_frames >= 3:
        return max(1, min(int(frame), num_frames - 2))
    return max(0, min(int(frame), max(0, num_frames - 1)))


def ensure_action_sound_events(
    events: mod_format.FrameEvents | None,
    zsd_vpath: str,
    trigger_frames: Sequence[int],
    num_frames: int,
    *,
    replace_existing_sounds: bool = False,
) -> mod_format.FrameEvents:
    """Attach or replace sound resources & `cmd=11` triggers on a native `FrameEvents` table."""
    norm = normalize_sound_vpath(zsd_vpath)
    if not trigger_frames:
        raise ValueError("At least one trigger frame is required")

    resources = list(events.resources) if events is not None else []
    by_frame: dict[int, list[bytes]] = {}
    if events is not None:
        for fr, recs in events.frames:
            by_frame[int(fr)] = list(recs)

    sound_indices = {i for i, (kind, _rb) in enumerate(resources) if kind == SOUND_RESOURCE_TYPE}
    res_index: int | None = None
    if replace_existing_sounds and sound_indices:
        # Rewrite the primary sound resource slot while preserving non-sound indices intact.
        res_index = min(sound_indices)
        resources[res_index] = (SOUND_RESOURCE_TYPE, _encode_resource_slot(norm))
    else:
        for i in sorted(sound_indices):
            existing = mod_format.decode_wstr(resources[i][1])[0].replace("\\", "/").lower()
            if existing == norm:
                res_index = i
                break
        if res_index is None:
            res_index = len(resources)
            resources.append((SOUND_RESOURCE_TYPE, _encode_resource_slot(norm)))

    # Normalize existing frame -1 preload strings and clamp any non-negative cmd=11/12/15 trigger inside bounds.
    clamped_by_frame: dict[int, list[bytes]] = {}
    has_preload_for_res = False
    existing_play_frames: list[int] = []
    for fr, recs in sorted(by_frame.items()):
        for rec in recs:
            if len(rec) != mod_format.ANIM_EVENT_SIZE:
                clamped_by_frame.setdefault(fr, []).append(rec)
                continue
            w0, w1 = struct.unpack_from("<ii", rec, 0)
            if fr < 0 and w1 == EVENT_PRELOAD_RESOURCE and w0 == res_index:
                rec = build_sound_preload_event(res_index, norm)
                has_preload_for_res = True
                clamped_by_frame.setdefault(-1, []).append(rec)
            elif fr >= 0 and w1 in (EVENT_PLAY_3D_SOUND, EVENT_SET_SAMPLE_VOLUME):
                dst_fr = clamp_trigger_frame(fr, num_frames)
                if w1 == EVENT_PLAY_3D_SOUND:
                    fval = struct.unpack_from("<f", rec, 8)[0]
                    t_idx = int(fval) if math.isfinite(fval) else 0
                    if replace_existing_sounds:
                        rec = build_sound_play_event(res_index)
                        t_idx = res_index
                    if t_idx == res_index:
                        existing_play_frames.append(dst_fr)
                clamped_by_frame.setdefault(dst_fr, []).append(rec)
            else:
                dst_fr = -1 if fr < 0 else clamp_trigger_frame(fr, num_frames) if fr >= num_frames - 1 and num_frames >= 3 else min(fr, max(0, num_frames - 1))
                clamped_by_frame.setdefault(dst_fr, []).append(rec)

    if not has_preload_for_res:
        clamped_by_frame.setdefault(-1, []).append(build_sound_preload_event(res_index, norm))

    if replace_existing_sounds or not existing_play_frames:
        desired = sorted({clamp_trigger_frame(fr, num_frames) for fr in trigger_frames})
        for dst_fr in desired:
            if dst_fr not in existing_play_frames:
                clamped_by_frame.setdefault(dst_fr, []).append(build_sound_play_event(res_index))

    return mod_format.FrameEvents(resources=resources, frames=sorted(clamped_by_frame.items()))


def inspect_mod_sound_events(model: mod_format.ModFile) -> dict[str, list[tuple[int, str]]]:
    """Return `{action_name: [(frame, sdrs/*.zsd)]}` for every Play3DSound event in a `.mod`."""
    out: dict[str, list[tuple[int, str]]] = {}
    for anim in model.animations:
        if anim.events is None:
            continue
        res = anim.events.resources
        hits: list[tuple[int, str]] = []
        for fr, recs in anim.events.frames:
            if fr < 0:
                continue
            for rec in recs:
                if len(rec) != mod_format.ANIM_EVENT_SIZE:
                    continue
                _w0, w1, w2f = struct.unpack_from("<iif", rec, 0)
                if w1 == EVENT_PLAY_3D_SOUND:
                    if not math.isfinite(w2f):
                        raise ValueError(f"{anim.name}: non-finite sound resource index")
                    idx = int(w2f)
                    if not 0 <= idx < len(res) or res[idx][0] != SOUND_RESOURCE_TYPE:
                        raise ValueError(f"{anim.name}: cmd=11 references invalid sound resource slot {idx}")
                    vpath = mod_format.decode_wstr(res[idx][1])[0].replace("\\", "/").lower()
                    hits.append((int(fr), vpath))
        if hits:
            out[anim.name] = hits
    return out
