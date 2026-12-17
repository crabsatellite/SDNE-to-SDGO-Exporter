"""Self-authored boundary, source-scope, and synthetic conversion smoke tests."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys
import unittest
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]

BANNED_EXTENSIONS = frozenset({
    ".dds", ".mod", ".ani", ".zfx", ".zsd", ".txr", ".spr",
    ".vmesh", ".model", ".anim", ".vpfx", ".vprefab",
    ".zpk", ".zdx", ".gdt", ".mp3", ".wav", ".ogg",
    ".patch", ".exe", ".dll", ".v" + "plugin",
})


def _banned_tokens() -> tuple[str, ...]:
    # Build tokens dynamically so this check does not trigger on its own source.
    return (
        "SDGO-" + "Library",
        "E:\\" + "Dev",
        "S:" + "\\",
        "D:\\" + "SDGO",
        "qq26" + "repairiii",
        "Code" + "up",
        "local-stage-" + "examples",
        "_decode" + "_gdt",
        ".v" + "Plugin",
        "0x1017" + "f6d0",
        "0x1000" + "7b00",
        "test\\server\\" + "Server",
        "test/server/" + "Server",
        "SDGO-Asset-" + "Library",
        "install" + ".bat",
        "update" + ".bat",
    )


def verify_repository_boundary() -> None:
    assert not (REPO / "sdne_export" / "model_audio_events.py").exists(), (
        "Local fallback copy of model_audio_events.py is forbidden"
    )
    tokens = [t.lower() for t in _banned_tokens()]
    for path in sorted(REPO.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(REPO)
        if ".git" in rel.parts or "__pycache__" in rel.parts:
            continue
        assert path.suffix.lower() not in BANNED_EXTENSIONS, f"Banned binary/game asset in repo: {rel}"
        if path.suffix.lower() in {".py", ".md", ".txt", ".json", ".toml", ".ini", ".yml", ".yaml"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            low = text.lower()
            for tok in tokens:
                assert tok not in low, f"Private/circumvention token {tok!r} found in {rel}"
            if path.suffix.lower() == ".md":
                import re
                assert re.search(r"(?i)(?:^|[^a-z0-9_])[a-z]:[\\/]", text) is None, f"Drive-letter path found in {rel}"
                assert "/Users/" not in text and "/home/" not in text, f"Personal home path found in {rel}"


def verify_source_scope(tmp_root: Path) -> None:
    from sdne_export.roster import resource_crc
    from sdne_export.source_archive import VerifiedAssetIndex

    client = tmp_root / "synthetic_sdne_client"
    asset_dir = client / "Assets" / "Asset00"
    asset_dir.mkdir(parents=True)

    good_logical = r"models\synthetic\unit.model"
    good_crc = resource_crc(good_logical)
    good_payload = b"VBIN" + b"\x00" * 12 + b"SYNTHETIC_MODEL"
    good_stored = b"TRIPACK1" + struct.pack("<I", len(good_payload)) + gzip.compress(good_payload)
    (asset_dir / good_crc).write_bytes(good_stored)

    gdt_logical = r"models\synthetic\blocked.gdt"
    gdt_crc = resource_crc(gdt_logical)
    gdt_bytes = b"\xf9\xf8\x10\x00\x00\x00" + b"\x00" * 16
    (asset_dir / gdt_crc).write_bytes(gdt_bytes)

    pe_logical = r"models\synthetic\plugin.dll"
    pe_crc = resource_crc(pe_logical)
    pe_bytes = b"MZ\x90\x00" + b"\x00" * 16
    (asset_dir / pe_crc).write_bytes(pe_bytes)

    unlisted_logical = r"models\synthetic\unlisted.model"
    unlisted_crc = resource_crc(unlisted_logical)
    (asset_dir / unlisted_crc).write_bytes(good_stored)

    prof_path = tmp_root / "synthetic-profile.json"
    prof_path.write_text(json.dumps({
        "version": 1,
        "profile_id": "synthetic-smoke",
        "entries": {
            f"Assets/Asset00/{good_crc}": [
                len(good_stored), hashlib.sha256(good_stored).hexdigest(),
                len(good_payload), hashlib.sha256(good_payload).hexdigest(),
                "tripack1-gzip",
            ],
            f"Assets/Asset00/{gdt_crc}": [
                len(gdt_bytes), hashlib.sha256(gdt_bytes).hexdigest(),
                len(gdt_bytes), hashlib.sha256(gdt_bytes).hexdigest(),
                "raw-vbin",
            ],
            f"Assets/Asset00/{pe_crc}": [
                len(pe_bytes), hashlib.sha256(pe_bytes).hexdigest(),
                len(pe_bytes), hashlib.sha256(pe_bytes).hexdigest(),
                "raw-vbin",
            ],
        },
    }), encoding="utf-8")

    idx = VerifiedAssetIndex(client, profile_path=prof_path)
    assert idx.read(good_logical) == good_payload

    # 1. Refuse encrypted GDT header even if present on disk
    try:
        idx.read(gdt_logical)
    except ValueError as exc:
        assert "Encrypted GDT" in str(exc)
    else:
        raise AssertionError("Encrypted GDT payload was not rejected")

    # 2. Refuse PE binary header
    try:
        idx.read(pe_logical)
    except ValueError as exc:
        assert "Executable PE" in str(exc)
    else:
        raise AssertionError("PE executable payload was not rejected")

    # 3. Refuse unlisted asset outside compatibility profile
    try:
        idx.read(unlisted_logical)
    except ValueError as exc:
        assert "outside the compatible" in str(exc)
    else:
        raise AssertionError("Unlisted asset was not rejected")

    # 4. Refuse SHA-256 mismatch
    (asset_dir / good_crc).write_bytes(good_stored[:-1] + bytes([good_stored[-1] ^ 1]))
    try:
        idx.read(good_logical)
    except ValueError as exc:
        assert "digest differs" in str(exc)
    else:
        raise AssertionError("Tampered asset was not rejected")


def verify_synthetic_conversion(framework: Path) -> None:
    import io
    import numpy as np
    from PIL import Image

    if str(framework) not in sys.path:
        sys.path.insert(0, str(framework))

    from owner.maps import mod_format
    from owner.units.assets import _image_to_png
    from sdne_export.particle_port import _build_cone_booster_txr, _build_saber_core_txr

    # Synthesize a neutral radial mask image (no external game file) and test cone/saber TXR builders
    synth_buf = io.BytesIO()
    mask_im = Image.new("RGBA", (32, 32), (220, 220, 220, 255))
    mask_im.save(synth_buf, "PNG")
    synth_raw = synth_buf.getvalue()

    cone_txr = _build_cone_booster_txr(synth_raw, (0.41, 0.76, 1.0))
    cone_png = _image_to_png(cone_txr, require_png=False)
    with Image.open(io.BytesIO(cone_png)) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        assert arr.mean() >= 55.0, f"Synthetic cone flame too dark: {arr.mean():.1f}"
        assert np.abs(arr[:, 0, :] - arr[:, -1, :]).max() <= 12.0, "Cone flame UV wrap discontinuity"

    saber_txr = _build_saber_core_txr(synth_raw, (1.0, 0.43, 0.69))
    saber_png = _image_to_png(saber_txr, require_png=False)
    with Image.open(io.BytesIO(saber_png)) as sim:
        assert sim.size[0] >= 16 and sim.size[1] >= 16

    # Verify synthetic mod with 3-axis positive Global_Script cmd=10 beam saber scale round-trips cleanly
    ev_preload = bytearray(172)
    struct.pack_into("<11i", ev_preload, 0, 0, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    ev_scale = bytearray(172)
    struct.pack_into("<ii3f6i", ev_scale, 0, 0, 10, 0.12, 0.12, 0.12, 0, 0, 0, 0, 0, 0)
    ev_spawn = bytearray(172)
    struct.pack_into("<iif8i", ev_spawn, 0, -1, 6, 0.0, 0, 0, 0, 0, 0, 0, 0, 0)
    ev_spawn[44:172] = "beam sword".encode("utf-16-le").ljust(128, b"\0")[:128]
    res_list = [(0x20003, "Fxrs\\0020.zfx".encode("utf-16-le").ljust(64, b"\0")[:64])]

    dummy = mod_format.Node(
        name="beam sword",
        kind=mod_format.NODE_DUMMY,
        index=0,
        parent=-1,
        local_tm=mod_format.IDENTITY,
        rotation=(0.0, 0.0, 0.0, 1.0),
        position=(0.0, 0.0, 0.0),
        world_tm=mod_format.IDENTITY,
        offset_tm=mod_format.IDENTITY,
    )
    gs = mod_format.Animation(
        name="Global_Script",
        anim_file=None,
        events=mod_format.FrameEvents(resources=res_list, frames=[(-1, [bytes(ev_preload), bytes(ev_scale), bytes(ev_spawn)])]),
        events_flag=1,
    )
    m_bytes = mod_format.serialize(mod_format.ModFile(nodes=[dummy], materials=[], kudiz_materials=[], animations=[gs]))
    parsed = mod_format.parse(m_bytes)
    mod_format.validate(parsed)
    gs_parsed = next(a for a in parsed.animations if a.name == "Global_Script")
    assert gs_parsed.events is not None
    sx, sy, sz = struct.unpack_from("<3f", gs_parsed.events.frames[0][1][1], 8)
    assert abs(sx - 0.12) < 1e-5 and abs(sy - 0.12) < 1e-5 and abs(sz - 0.12) < 1e-5


def verify_protocol_gate(tmp_root: Path) -> None:
    from sdne_export.__main__ import _attach_framework

    old_fw = tmp_root / "old_framework"
    (old_fw / "owner" / "units").mkdir(parents=True)
    (old_fw / "owner" / "maps").mkdir(parents=True)
    (old_fw / "VERSION").write_text("1.16.88\n", encoding="utf-8")
    (old_fw / "owner" / "units" / "assets.py").write_text("", encoding="utf-8")
    (old_fw / "owner" / "maps" / "mod_format.py").write_text("", encoding="utf-8")
    try:
        _attach_framework(old_fw)
    except RuntimeError as exc:
        assert "Outdated SDGO-Mod-Framework protocol" in str(exc)
    else:
        raise AssertionError("Outdated framework (< 1.16.89) was not rejected")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", required=True, type=Path)
    args = parser.parse_args()
    framework = args.framework.resolve(strict=True)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    verify_repository_boundary()
    with TemporaryDirectory(prefix="sdne-exporter-smoke-") as tmp:
        tmp_root = Path(tmp)
        verify_source_scope(tmp_root)
        verify_protocol_gate(tmp_root)
    verify_synthetic_conversion(framework)
    suite = unittest.defaultTestLoader.discover(str(REPO / "tests"), pattern="test_presentation.py")
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        raise SystemExit(1)
    print("SMOKE_OK")


if __name__ == "__main__":
    main()
