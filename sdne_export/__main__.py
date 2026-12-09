"""Convert verified unencrypted SDNE assets into SDGO-Mod-Framework unit packs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from .source_archive import DEFAULT_PROFILE, DEFAULT_ROSTER

REPO = Path(__file__).resolve().parents[1]
MIN_FRAMEWORK_VERSION = (1, 16, 89)


def _parse_version(text: str) -> tuple[int, int, int]:
    parts = text.strip().split(".")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        raise RuntimeError(f"Invalid SDGO-Mod-Framework VERSION {text!r}: refusing export.")
    return tuple(int(p) for p in parts)


def _attach_framework(framework: Path) -> Path:
    fw = framework.resolve(strict=True)
    ver_file = fw / "VERSION"
    if (
        not ver_file.is_file()
        or not (fw / "owner" / "units" / "assets.py").is_file()
        or not (fw / "owner" / "maps" / "mod_format.py").is_file()
    ):
        raise ValueError(f"Select an SDGO-Mod-Framework checkout: {fw}")
    ver_text = ver_file.read_text(encoding="utf-8").strip()
    if _parse_version(ver_text) < MIN_FRAMEWORK_VERSION:
        raise RuntimeError(
            f"Outdated SDGO-Mod-Framework protocol ({ver_text} < 1.16.89): refusing export without fallback. "
            "Update SDGO-Mod-Framework to >= 1.16.89 first."
        )
    if str(fw) not in sys.path:
        sys.path.insert(0, str(fw))
    try:
        from owner.units import assets, codec, model_audio_events, project  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Outdated or incomplete SDGO-Mod-Framework protocol (< 1.16.89 / unit-project v2): refusing export without fallback."
        ) from exc
    if (
        "bullet_effect" not in codec.WEAPON_FIELDS
        or "fire_sound" not in codec.WEAPON_FIELDS
        or "skill" not in assets.RECORD_FILES
        or 2 not in getattr(project, "SUPPORTED_SCHEMA_VERSIONS", ())
    ):
        raise RuntimeError(
            "Outdated or incomplete SDGO-Mod-Framework protocol (< 1.16.89 / unit-project v2): refusing export without fallback."
        )
    return fw


def _new_output(output: Path, *inputs: Path) -> Path:
    parent = output.parent.resolve(strict=True)
    resolved = parent / output.name
    if resolved.exists() or resolved.is_symlink():
        raise FileExistsError(resolved)
    if any(resolved.is_relative_to(path) for path in (REPO, *inputs)):
        raise ValueError("Choose a local output outside the repository, source client, target client, and framework")
    return resolved


def _resolve_selection(roster_path: Path, selectors: list[str] | None) -> set[str] | None:
    if not selectors:
        return None
    roster = json.loads(roster_path.read_text(encoding="utf-8"))
    by_family = {fam["family_key"].lower(): fam["family_key"] for fam in roster["families"]}
    by_unit_id: dict[str, str] = {}
    for fam in roster["families"]:
        by_unit_id[str(fam["root_unit_id"])] = fam["family_key"]
        for fm in fam["forms"]:
            by_unit_id[str(fm["unit_id"])] = fam["family_key"]
    selected: set[str] = set()
    for raw in selectors:
        tok = raw.strip()
        if not tok:
            continue
        if tok.lower() in by_family:
            selected.add(by_family[tok.lower()])
        elif tok in by_unit_id:
            selected.add(by_unit_id[tok])
        else:
            raise ValueError(f"Unknown --select family_key or unit_id: {tok!r}")
    if not selected:
        raise ValueError("--select matched no families")
    return selected


def export_units(args: argparse.Namespace) -> dict:
    fw = _attach_framework(args.framework)
    source = args.source_client.resolve(strict=True)
    target = args.target_client.resolve(strict=True)
    roster_path = args.roster.resolve(strict=True)
    profile_path = args.profile.resolve(strict=True) if args.profile is not None else None
    output = _new_output(args.output, source, target, fw)
    only_families = _resolve_selection(roster_path, args.select)

    from owner.units.assets import Baseline
    from .batch_pack_assembler import build_sdunit_archives
    from .full_roster_compiler import compile_full_roster

    with TemporaryDirectory(prefix=".sdne-units-stage-", dir=output.parent) as tmp:
        tmp_dir = Path(tmp)
        build_dir = tmp_dir / "build"
        staging = tmp_dir / "out"
        manifest = compile_full_roster(
            sd2_client=source,
            baseline_client=target,
            build_dir=build_dir,
            catalog_path=roster_path,
            server_ini=None,
            profile_path=profile_path,
            only_families=only_families,
        )
        if only_families is not None:
            manifest = {
                **manifest,
                "families": [f for f in manifest["families"] if f["family_key"] in only_families],
            }
        baseline = Baseline(target)
        baseline._loose_roots = []
        zip_report = build_sdunit_archives(staging, manifest, build_dir / "blobs", baseline)
        summary = {
            "schema": "sdgo.sdne-units-export/1",
            "profile": str(profile_path) if profile_path else None,
            "families": [f["family_key"] for f in manifest["families"]],
            "forms": sum(len(f["forms"]) for f in manifest["families"]),
            "weapons": sum(len(fm["weapons"]) for f in manifest["families"] for fm in f["forms"]),
            **zip_report,
        }
        (staging / "export-report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(output)
        return summary


def export_batch(args: argparse.Namespace) -> dict:
    fw = _attach_framework(args.framework)
    source = args.source_client.resolve(strict=True)
    target = args.target_client.resolve(strict=True)
    server_ini = args.server_ini.resolve(strict=True)
    roster_path = args.roster.resolve(strict=True)
    profile_path = args.profile.resolve(strict=True) if args.profile is not None else None
    unit_catalog_dir = (
        args.unit_catalog_dir.resolve(strict=True)
        if args.unit_catalog_dir is not None
        else (target / "sdgo" / "mods" / "unit_catalog").resolve(strict=True)
    )
    output = _new_output(args.output, source, target, fw)
    only_families = _resolve_selection(roster_path, args.select)

    from .batch_pack_assembler import assemble_batch_publication
    from .full_roster_compiler import compile_full_roster

    with TemporaryDirectory(prefix=".sdne-batch-stage-", dir=output.parent) as tmp:
        tmp_dir = Path(tmp)
        build_dir = tmp_dir / "build"
        staging = tmp_dir / "deliverables"
        manifest = compile_full_roster(
            sd2_client=source,
            baseline_client=target,
            build_dir=build_dir,
            catalog_path=roster_path,
            server_ini=server_ini,
            profile_path=profile_path,
            only_families=only_families,
        )
        if only_families is not None:
            filtered = {
                **manifest,
                "families": [f for f in manifest["families"] if f["family_key"] in only_families],
            }
            (build_dir / "compile-report.json").write_text(
                json.dumps(filtered, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        receipt = assemble_batch_publication(
            compile_report=build_dir / "compile-report.json",
            blobs_dir=build_dir / "blobs",
            deliverables_dir=staging,
            baseline_client=target,
            server_ini=server_ini,
            unit_catalog_dir=unit_catalog_dir,
        )
        staging.rename(output)
        return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name, need_sql in (("units", False), ("batch", True)):
        p = sub.add_parser(name, help="Export standalone .sdunit.zip archives" if not need_sql else "Export full batch publication + .sdunit.zip")
        p.add_argument("--source-client", required=True, type=Path, help="Extracted unencrypted SDNE client root (contains Assets/)")
        p.add_argument("--target-client", required=True, type=Path, help="Local 1st-gen SDGO client baseline directory")
        p.add_argument("--framework", required=True, type=Path, help="Local SDGO-Mod-Framework checkout")
        p.add_argument("--output", required=True, type=Path, help="Non-existing output directory outside source/target/repo")
        p.add_argument("--select", action="append", default=None, help="Select family_key or unit_id (repeatable)")
        p.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Source asset compatibility profile JSON")
        p.add_argument("--roster", type=Path, default=DEFAULT_ROSTER, help="Roster mapping JSON")
        if need_sql:
            p.add_argument("--server-ini", required=True, type=Path, help="WorldServer.ini for batch SQL row generation")
            p.add_argument("--unit-catalog-dir", type=Path, default=None, help="Optional unit_catalog module directory under target client")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "units":
        result = export_units(args)
    else:
        result = export_batch(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
