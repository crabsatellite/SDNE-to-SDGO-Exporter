"""Profile-verified, read-only access to unencrypted SDNE client resources."""
from __future__ import annotations

from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import stat
import struct

from .roster import ASSET_NAME, resource_crc

ALLOWED_SOURCE_CODECS = frozenset({
    "raw-vbin",
    "raw-dds",
    "raw-mp3",
    "raw-wav",
    "raw-xml",
    "raw-bin-table-v0",
    "tripack1-gzip",
})
TRIPACK_MAGIC = b"TRIPACK1"
MAX_ASSET_BYTES = 128 * 1024 * 1024

DEFAULT_PROFILE = Path(__file__).resolve().parent / "profiles" / "sdne-201508.json"
DEFAULT_ROSTER = Path(__file__).resolve().parent / "profiles" / "sdne-201508-roster.json"


def _is_reparse(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    return bool(
        stat.S_ISLNK(st.st_mode)
        or (getattr(st, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))
    )


def unpack_tripack_verified(raw: bytes) -> bytes:
    """Decode standard gzip-wrapped TRIPACK1 payloads without bypassing any cipher."""
    if not raw.startswith(TRIPACK_MAGIC):
        return raw
    if len(raw) < 12:
        raise ValueError("Truncated TRIPACK1 container")
    expected_size, = struct.unpack_from("<I", raw, 8)
    if expected_size > MAX_ASSET_BYTES:
        raise ValueError("TRIPACK1 payload exceeds maximum asset limit")
    payload = gzip.decompress(raw[12:])
    if len(payload) != expected_size:
        raise ValueError(f"TRIPACK1 decoded length {len(payload)} != header {expected_size}")
    return payload


class VerifiedAssetIndex:
    """Strict profile-gated asset index that admits only listed unencrypted SDNE files."""

    def __init__(self, root: Path, profile_path: Path | None = DEFAULT_PROFILE):
        self.root = Path(root).resolve(strict=True)
        if _is_reparse(self.root):
            raise ValueError(f"Source client root must not be a symlink or reparse point: {self.root}")
        self.profile_path = Path(profile_path).resolve(strict=True) if profile_path is not None else None
        self.profile_entries: dict[str, tuple[int, str, int, str, str]] | None = None
        if self.profile_path is not None:
            prof = json.loads(self.profile_path.read_text(encoding="utf-8"))
            if prof.get("version") != 1 or not isinstance(prof.get("entries"), dict):
                raise ValueError(f"Unsupported source asset compatibility profile: {self.profile_path}")
            parsed: dict[str, tuple[int, str, int, str, str]] = {}
            for rel, spec in prof["entries"].items():
                if not isinstance(spec, list) or len(spec) != 5:
                    raise ValueError(f"Malformed compatibility profile entry: {rel}")
                s_len, s_sha, d_len, d_sha, codec = spec
                if codec not in ALLOWED_SOURCE_CODECS:
                    raise ValueError(f"Unsupported codec {codec!r} in compatibility profile for {rel}")
                parsed[str(rel)] = (int(s_len), str(s_sha), int(d_len), str(d_sha), str(codec))
            self.profile_entries = parsed

        assets_dir = self.root / "Assets"
        if not assets_dir.is_dir() or _is_reparse(assets_dir):
            raise ValueError(f"Expected a normal Assets directory under {self.root}")

        self.assets: dict[str, Path] = {}
        self.asset_relpaths: dict[str, str] = {}
        for path in sorted(assets_dir.glob("Asset*/*")):
            if not ASSET_NAME.fullmatch(path.name) or _is_reparse(path) or not path.is_file():
                continue
            resolved_p = path.resolve(strict=True)
            if not resolved_p.is_relative_to(self.root):
                raise ValueError(f"Escaping asset path under {self.root}: {path}")
            if path.name in self.assets:
                raise ValueError(f"Repeated CRC name {path.name} in Assets tree")
            self.assets[path.name] = resolved_p
            self.asset_relpaths[path.name] = resolved_p.relative_to(self.root).as_posix()
        if not self.assets:
            raise ValueError(f"No hashed SDNE resources found under {self.root}")

    def _entry_for_relpath(self, rel: str, logical_name: str) -> tuple[int, str, int, str, str] | None:
        if self.profile_entries is None:
            return None
        spec = self.profile_entries.get(rel)
        if spec is None:
            raise ValueError(f"Source entry {logical_name!r} ({rel}) is outside the compatible unencrypted profile")
        return spec

    def resolve(self, logical_name: str) -> Path | None:
        crc = resource_crc(logical_name)
        path = self.assets.get(crc)
        if path is None:
            return None
        self._entry_for_relpath(self.asset_relpaths[crc], logical_name)
        return path

    @lru_cache(maxsize=4096)
    def describe(self, logical_name: str) -> dict:
        crc = resource_crc(logical_name)
        path = self.resolve(logical_name)
        descriptor = {"logical_path": logical_name, "crc32": crc}
        if path is None:
            return descriptor | {"asset_path": None}
        payload = self.read(logical_name)
        raw = path.read_bytes()
        return descriptor | {
            "asset_path": self.asset_relpaths[crc],
            "stored_sha256": sha256(raw).hexdigest(),
            "decoded_sha256": sha256(payload).hexdigest(),
            "decoded_bytes": len(payload),
            "decoded_header_hex": payload[:8].hex(),
        }

    def read(self, logical_name: str) -> bytes:
        crc = resource_crc(logical_name)
        path = self.resolve(logical_name)
        if path is None:
            raise FileNotFoundError(logical_name)
        return self._read_checked(path, self.asset_relpaths[crc], logical_name)

    def read_table(self, relative_path: str) -> bytes:
        rel = relative_path.replace("\\", "/").lstrip("/")
        if rel.startswith("..") or re.match(r"^[a-zA-Z]:", rel):
            raise ValueError(f"Invalid table path: {relative_path!r}")
        path = (self.root / rel).resolve(strict=True)
        if _is_reparse(path) or not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError(f"Table path must remain a normal file under {self.root}: {relative_path}")
        return self._read_checked(path, rel, relative_path)

    def _read_checked(self, path: Path, rel: str, label: str) -> bytes:
        if _is_reparse(path):
            raise ValueError(f"Refusing symlink/reparse asset: {rel}")
        raw = path.read_bytes()
        if len(raw) > MAX_ASSET_BYTES:
            raise ValueError(f"Asset exceeds max byte limit: {rel}")
        if raw[:2] == b"\xf9\xf8":
            raise ValueError(f"Encrypted GDT container rejected outside unencrypted scope: {label}")
        if raw[:2] == b"MZ":
            raise ValueError(f"Executable PE binary rejected outside unencrypted scope: {label}")

        spec = self._entry_for_relpath(rel, label)
        if spec is not None:
            s_len, s_sha, d_len, d_sha, codec = spec
            if len(raw) != s_len:
                raise ValueError(f"Source size differs for {rel}: {len(raw)} != {s_len}")
            actual_stored = sha256(raw).hexdigest()
            if actual_stored != s_sha:
                raise ValueError(f"Source digest differs for {rel}: {actual_stored} != {s_sha}")
            if codec == "tripack1-gzip":
                if not raw.startswith(TRIPACK_MAGIC):
                    raise ValueError(f"Expected TRIPACK1 gzip payload for {rel}")
                decoded = unpack_tripack_verified(raw)
            else:
                decoded = raw
            if decoded[:2] == b"\xf9\xf8":
                raise ValueError(f"Encrypted GDT payload rejected after unpack: {label}")
            if decoded[:2] == b"MZ":
                raise ValueError(f"Executable PE payload rejected after unpack: {label}")
            if len(decoded) != d_len:
                raise ValueError(f"Decoded size differs for {rel}: {len(decoded)} != {d_len}")
            actual_dec = sha256(decoded).hexdigest()
            if actual_dec != d_sha:
                raise ValueError(f"Decoded digest differs for {rel}: {actual_dec} != {d_sha}")
            return decoded

        decoded = unpack_tripack_verified(raw)
        if decoded[:2] == b"\xf9\xf8" or decoded[:2] == b"MZ":
            raise ValueError(f"Protected or executable payload rejected: {label}")
        return decoded
