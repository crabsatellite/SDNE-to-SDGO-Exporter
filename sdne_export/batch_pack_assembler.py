"""Assemble Mod-importable deliverables from the compiled SD2 roster."""
from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import shutil
import struct
import zipfile

from PIL import Image

from owner.native_archive import build_archive_file
from owner.units import acquisition_sources, archive, batch_server, codec, preset_install, preset_recipe, project as unit_project, skill_atlases, stages
from owner.units.assets import Baseline, _image_to_png, normalize_png, render_portrait, sprite_binary
from owner.units.blueprint_resources import sprite_frames
from owner.units.compiler import HOST, HOST_SHA256, native_catalog, fnv
from owner.units.repository import ITEM_COLUMNS, UNIT_COLUMNS, WEAPON_COLUMNS, Repository

OWNER_KEY = "sdne_sd2"
OVERLAY_EXTS = {
    "mdrs": ".mod",
    "anrs": ".ani",
    "txrs": ".txr",
    "fxrs": ".zfx",
    "sprs": ".spr",
    "sdrs": ".zsd",
    "scp": ".scp",
}


def _sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def _json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _wchar(buf: bytearray, offset: int, capacity: int, text: str) -> None:
    enc = text.encode("utf-16-le")
    if len(enc) >= capacity:
        raise ValueError(f"Text {text!r} exceeds {capacity} bytes @{offset}")
    buf[offset:offset + capacity] = enc.ljust(capacity, b"\0")


def _allowed_overlay(name: str) -> bool:
    top = name.split("/", 1)[0]
    return top in OVERLAY_EXTS and name.endswith(OVERLAY_EXTS[top])


def _assemble_publication(
    target_dir: Path,
    report: dict,
    blobs_dir: Path,
    baseline: Baseline,
    rcat: dict,
    unit_catalog_dir: Path,
    *,
    index_ids: list[int],
    owner_key: str = OWNER_KEY,
    include_default_presets: bool = False,
) -> dict:
    """Build a complete batch-server + preset_install compatible publication directory."""
    composed = None
    if include_default_presets:
        recipe_path = unit_catalog_dir / "default-presets.json"
        if recipe_path.is_file():
            composed = preset_recipe.compose(preset_recipe.load(recipe_path), baseline, rcat)
    expected_fams = len(report["families"]) + (len(composed["families"]) if composed else 0)
    if len(index_ids) != expected_fams:
        raise ValueError(f"Expected {expected_fams} index_ids, got {len(index_ids)}")
    if target_dir.exists():
        shutil.rmtree(target_dir)
    pkg_dir = target_dir / "package"
    mod_dir = pkg_dir / "client" / "sdgo" / "mods" / "unit_catalog"
    mod_dir.mkdir(parents=True, exist_ok=True)

    def blob(digest: str) -> bytes:
        return (blobs_dir / f"{digest}.bin").read_bytes()

    records: list[tuple[int, int, bytes]] = []
    server_families: list[dict] = []
    published_families: list[dict] = []
    registrations: list[dict] = []

    overlay_loaders: dict[str, object] = {}
    for vpath, digest in sorted(report["overlay_blobs"].items()):
        p = blobs_dir / f"{digest}.bin"
        overlay_loaders[vpath] = lambda path=p: path.read_bytes()

    both_items_by_opts = {}
    for cid, v in sorted(rcat["items"].items()):
        ib = baseline.record("item", cid)
        if cid // 100_000 == 11 and not (1_119_000 <= cid <= 1_119_999) and ib is not None and ib[4] == 0:
            both_items_by_opts.setdefault((v["TimeLimit"], v["Option1"], v["Option2"]), cid)

    for fam_idx, fam in enumerate(report["families"]):
        root_uid = fam["root_unit_id"]
        cat_id = fam["category_id"]
        tmpl_id = fam["item_template_id"]
        tmpl_sql = rcat["items"].get(tmpl_id)
        tmpl_bin = baseline.record("item", tmpl_id)
        if tmpl_sql is None or tmpl_bin is None or tmpl_bin[4] != 0:
            opt_key = (tmpl_sql["TimeLimit"], tmpl_sql["Option1"], tmpl_sql["Option2"]) if tmpl_sql is not None else None
            fallback_id = (
                both_items_by_opts.get(opt_key) if opt_key is not None else None
            ) or next(iter(both_items_by_opts.values()))
            tmpl_id = fallback_id
            tmpl_sql = rcat["items"][tmpl_id]
            tmpl_bin = baseline.record("item", tmpl_id)
        if tmpl_bin is None or tmpl_bin[4] != 0:
            raise ValueError(f"Missing released baseline item template {tmpl_id}")

        # Build client unit records (kind 2) & weapon records (kind 10)
        fam_weapons: list[dict] = []
        fam_forms: list[dict] = []
        fam_names: list[dict] = []
        for fm in fam["forms"]:
            uraw = blob(fm["record_sha256"])
            records.append((2, fm["unit_id"], uraw))
            fam_forms.append({
                "id": fm["unit_id"],
                "transform_target": fm["transform_target"],
                "model": fm["model_vpath"],
                "server": fm["server_row"],
                "names": {"UnitNumber": fm["unit_id"], "NameCN": fm["name_cn"][:48], "NameEN": fm["name_en"][:48]},
                "record_sha256": fm["record_sha256"],
            })
            fam_names.append({
                "UnitNumber": fm["unit_id"],
                "NameCN": fm["name_cn"][:48],
                "NameEN": fm["name_en"][:48],
            })
            for cw in fm["weapons"]:
                wraw = blob(cw["record_sha256"])
                records.append((10, cw["weapon_id"], wraw))
                fam_weapons.append({
                    "id": cw["weapon_id"],
                    "server": cw["server_row"],
                    "record_sha256": cw["record_sha256"],
                })

        # Client item category record (kind 34)
        item_buf = bytearray(tmpl_bin)
        struct.pack_into("<I", item_buf, 0, cat_id)
        _wchar(item_buf, 5, 100, fam["name_cn"][:48])
        _wchar(item_buf, 214, 200, f"{fam['name_cn']}（来自SD2客户端移植，保留一代战斗机制）。"[:95])
        _wchar(item_buf, 414, 200, "SD2样式扩展机体；可使用一代强化与涂装。"[:95])
        struct.pack_into("<I", item_buf, 105, root_uid)
        records.append((34, cat_id, bytes(item_buf)))

        # Encyclopedia index record (kind 85)
        index_id = index_ids[fam_idx]
        root_fm = next(fm for fm in fam["forms"] if fm["is_root"])
        sprites = root_fm["sprites"]
        idx_buf = bytearray(614)
        struct.pack_into("<I", idx_buf, 0, index_id)
        idx_buf[5] = 1
        struct.pack_into("<I", idx_buf, 6, root_uid)
        _wchar(idx_buf, 14, 100, sprites["index_owned"].replace("/", "\\"))
        _wchar(idx_buf, 114, 100, sprites["index_missing"].replace("/", "\\"))
        records.append((85, index_id, bytes(idx_buf)))

        server_item = {
            **{col: tmpl_sql[col] for col in ITEM_COLUMNS},
            "CatalogueID": cat_id,
            "RefIndex": root_uid,
            "Name": fam["name_en"][:48],
        }
        server_families.append({
            "family_key": fam["family_key"],
            "root_unit_id": root_uid,
            "item_template_id": tmpl_id,
            "units": [fm["server_row"] for fm in fam["forms"]],
            "weapons": [w["server"] for w in fam_weapons],
            "item": server_item,
            "names": fam_names,
            **({"behavior_profile": fam["behavior_profile"]} if fam["behavior_profile"] else {}),
        })
        published_families.append({
            "family_key": fam["family_key"],
            "name": fam["name_cn"],
            "name_en": fam["name_en"],
            "root_unit_id": root_uid,
            "category_id": cat_id,
            "item_template_id": tmpl_id,
            "behavior_profile": fam["behavior_profile"],
            "unit_index_id": index_id,
            "forms": fam_forms,
            "weapons": fam_weapons,
            "visibility": "private",
        })
        owned_png_sha = report["overlay_blobs"][f"txrs/{root_fm['short_prefix']}o.txr"]
        primary_png_sha = report["overlay_blobs"][f"txrs/{root_fm['short_prefix']}p.txr"]
        cap_png_sha = report["overlay_blobs"][f"txrs/{root_fm['short_prefix']}c.txr"]
        registrations.append({
            "key": f"unit:{root_uid}",
            "provider": "unit_catalog",
            "kind": "unit",
            "unit_id": root_uid,
            "category_id": cat_id,
            "family_key": fam["family_key"],
            "unit_index_id": index_id,
            "index_owned_sprite": sprites["index_owned"],
            "index_missing_sprite": sprites["index_missing"],
            "display_name": fam["name_cn"],
            "forms": [fm["unit_id"] for fm in fam["forms"]],
            "shop_sprite": sprites["index_owned"],
            "secret_store_sprite": sprites["shop"],
            "capsule_sprite": sprites["capsule"],
            "unit_primary_sprite": sprites["unit_primary"],
            "custom_candidate_sprite": sprites["detail"],
            "shop_image_sha256": owned_png_sha,
            "shop_source_sha256": primary_png_sha,
            "capsule_image_sha256": cap_png_sha,
            "enabled": True,
            "storefront_changes": False,
            "gacha_changes": False,
            "blueprints": [],
            "primary_blueprint_id": 0,
        })

    # Add 1 anchor skill record (kind 13) + optional composed default preset families/skills
    sk = report["anchor_skill"]
    sk_id = sk["skill_id"]
    sk_raw = blob(sk["client_sha256"])
    records.append((13, sk_id, sk_raw))

    sk_spr = sk["sprite_vpath"]
    sk_txr = sk["texture_vpath"]
    sk_spr_raw = overlay_loaders[sk_spr]()
    sk_txr_raw = overlay_loaders[sk_txr]()
    atlas_sprites: list[dict] = [{
        "path": sk_spr,
        "sha256": _sha(sk_spr_raw),
        "textures": [{"path": sk_txr, "sha256": _sha(sk_txr_raw)}],
    }]
    atlas_skills: list[dict] = [{"id": sk_id, "record_sha256": sk["client_sha256"], "sprite": sk_spr}]
    atlas_skill_records: dict[int, bytes] = {sk_id: sk_raw}
    atlas_resources: dict[str, bytes] = {sk_spr: sk_spr_raw, sk_txr: sk_txr_raw}
    skill_ids_list: list[int] = [sk_id]
    skill_defs: list[dict] = [{
        "id": sk_id,
        "client_sha256": sk["client_sha256"],
        "definition": {"kind": "explicit", "origin": "source-derived", "values": sk["server_row"]},
    }]
    stage_rules_list: list = []
    demo_graph_families: list[dict] = []

    if composed is not None:
        source_frames = sprite_frames(baseline.read("sprs/0594.spr"))["frames"]
        for d_sid, d_raw_src in composed["skill_records"].items():
            d_raw = bytearray(d_raw_src)
            frame = source_frames[struct.unpack_from("<H", d_raw, 426)[0]]
            png = _image_to_png(baseline.read(frame["texture"]), require_png=False, crop=tuple(frame["uv"]))
            with Image.open(io.BytesIO(png)) as d_img:
                dw, dh = d_img.size
            d_tex = f"txrs/demoskill{d_sid}.txr"
            d_spr = f"sprs/demoskill{d_sid}.spr"
            d_spr_bytes = sprite_binary(d_tex, dw, dh)
            overlay_loaders[d_tex] = lambda b=png: b
            overlay_loaders[d_spr] = lambda b=d_spr_bytes: b
            struct.pack_into("<H", d_raw, 426, 0)
            d_sk_raw = bytes(d_raw)
            d_sk_sha = _sha(d_sk_raw)
            records.append((13, d_sid, d_sk_raw))
            atlas_sprites.append({
                "path": d_spr,
                "sha256": _sha(d_spr_bytes),
                "textures": [{"path": d_tex, "sha256": _sha(png)}],
            })
            atlas_skills.append({"id": d_sid, "record_sha256": d_sk_sha, "sprite": d_spr})
            atlas_skill_records[d_sid] = d_sk_raw
            atlas_resources[d_spr] = d_spr_bytes
            atlas_resources[d_tex] = png
            skill_ids_list.append(d_sid)
            skill_defs.append({
                "id": d_sid,
                "client_sha256": d_sk_sha,
                "definition": {"kind": "explicit", "origin": "authored", "values": composed["skill_rows"][d_sid]},
            })

        next_idx_cursor = len(report["families"])
        for dfam in composed["families"]:
            entry = dfam["recipe"]
            d_root = entry["root_unit_id"]
            d_cat = entry["item_category_id"]
            d_tmpl_id = entry["item_template_id"]
            d_tmpl_sql = rcat["items"][d_tmpl_id]
            d_tmpl_bin = baseline.record("item", d_tmpl_id)
            if d_tmpl_bin is None or d_tmpl_bin[4] != 0:
                d_tmpl_id = next(iter(both_items_by_opts.values()))
                d_tmpl_sql = rcat["items"][d_tmpl_id]
                d_tmpl_bin = baseline.record("item", d_tmpl_id)

            dfam_forms: list[dict] = []
            dfam_names: list[dict] = []
            dfam_weapons: list[dict] = []
            form_rec_refs: list[dict] = []
            form_meta_by_id = {f["id"]: f for f in entry["forms"]}
            for u_row in dfam["units"]:
                uid = u_row["UnitNumber"]
                uraw = dfam["records"][2, uid]
                usha = _sha(uraw)
                records.append((2, uid, uraw))
                udec = codec.decode_unit(uraw)["client"]
                f_cn = entry["name"] if uid == d_root else form_meta_by_id[uid]["name"]
                t_uid = next((f["target"] for f in entry["forms"] if f["id"] == uid), 0)
                dfam_forms.append({
                    "id": uid,
                    "transform_target": t_uid,
                    "model": udec["model_path"],
                    "server": u_row,
                    "names": {"UnitNumber": uid, "NameCN": f_cn[:48], "NameEN": u_row["UnitModelName"][:48]},
                    "record_sha256": usha,
                })
                dfam_names.append({
                    "UnitNumber": uid,
                    "NameCN": f_cn[:48],
                    "NameEN": u_row["UnitModelName"][:48],
                })
                form_rec_refs.append({"id": uid, "client_sha256": usha})
            for w_row in dfam["weapons"]:
                wid = w_row["WeaponNo"]
                wraw = dfam["records"][10, wid]
                records.append((10, wid, wraw))
                dfam_weapons.append({
                    "id": wid,
                    "server": w_row,
                    "record_sha256": _sha(wraw),
                })

            item_buf = bytearray(d_tmpl_bin)
            struct.pack_into("<I", item_buf, 0, d_cat)
            _wchar(item_buf, 5, 100, entry["name"][:48])
            _wchar(item_buf, 214, 200, entry["description"][:95])
            _wchar(item_buf, 414, 200, "通用演示机；获取途径由服主另行配置。"[:95])
            struct.pack_into("<I", item_buf, 105, d_root)
            records.append((34, d_cat, bytes(item_buf)))

            d_root_dec = codec.decode_unit(dfam["records"][2, d_root])["client"]
            d_index_id = index_ids[next_idx_cursor]
            next_idx_cursor += 1
            idx_buf = bytearray(614)
            struct.pack_into("<I", idx_buf, 0, d_index_id)
            idx_buf[5] = 1
            struct.pack_into("<I", idx_buf, 6, d_root)
            _wchar(idx_buf, 14, 100, d_root_dec["portrait_shop"].replace("/", "\\"))
            _wchar(idx_buf, 114, 100, d_root_dec["portrait_shop"].replace("/", "\\"))
            records.append((85, d_index_id, bytes(idx_buf)))

            d_server_item = {
                **{col: d_tmpl_sql[col] for col in ITEM_COLUMNS},
                "CatalogueID": d_cat,
                "RefIndex": d_root,
                "Name": ("Demo_" + str(d_root))[:48],
            }
            server_families.append({
                "family_key": entry["family_key"],
                "root_unit_id": d_root,
                "item_template_id": d_tmpl_id,
                "units": dfam["units"],
                "weapons": dfam["weapons"],
                "item": d_server_item,
                "names": dfam_names,
                "behavior_profile": entry["profile"],
            })
            published_families.append({
                "family_key": entry["family_key"],
                "name": entry["name"],
                "name_en": f"Demo_{d_root}",
                "root_unit_id": d_root,
                "category_id": d_cat,
                "item_template_id": d_tmpl_id,
                "behavior_profile": entry["profile"],
                "unit_index_id": d_index_id,
                "forms": dfam_forms,
                "weapons": dfam_weapons,
                "visibility": "private",
            })
            d_shop_sha = _sha(baseline.portrait(d_root_dec["portrait_shop"]))
            d_cap_sha = _sha(baseline.portrait(d_root_dec["portrait_capsule"]))
            registrations.append({
                "key": f"unit:{d_root}",
                "provider": "unit_catalog",
                "kind": "unit",
                "unit_id": d_root,
                "category_id": d_cat,
                "family_key": entry["family_key"],
                "unit_index_id": d_index_id,
                "index_owned_sprite": d_root_dec["portrait_shop"],
                "index_missing_sprite": d_root_dec["portrait_shop"],
                "display_name": entry["name"],
                "forms": [u["UnitNumber"] for u in dfam["units"]],
                "shop_sprite": d_root_dec["portrait_shop"],
                "secret_store_sprite": d_root_dec["portrait_shop"],
                "capsule_sprite": d_root_dec["portrait_capsule"],
                "unit_primary_sprite": d_root_dec["portrait_shop"],
                "custom_candidate_sprite": d_root_dec["portrait_detail"],
                "shop_image_sha256": d_shop_sha,
                "shop_source_sha256": d_shop_sha,
                "capsule_image_sha256": d_cap_sha,
                "enabled": True,
                "storefront_changes": False,
                "gacha_changes": False,
                "blueprints": [],
                "primary_blueprint_id": 0,
            })
            demo_graph_families.append({
                "schema": "sdgo.unit-form-graphs/1",
                "owner": entry["family_key"],
                "families": [entry["family_key"]],
                "roots": [d_root],
                "records": form_rec_refs,
            })
        stage_rules_list = list(composed["stage_rules"])

    catalog_bytes = native_catalog(records)
    catalog_sha = _sha(catalog_bytes)
    catalog_fnv = struct.unpack_from("<I", catalog_bytes, 24)[0]
    (mod_dir / "catalog.bin").write_bytes(catalog_bytes)

    # Single-part archive (< 2 GiB) so it works in BOTH batch_server AND preset_install
    zdx, inv = build_archive_file(overlay_loaders, _allowed_overlay, mod_dir / "resources.zpk", part_chunks=0)
    (mod_dir / "resources.zdx").write_bytes(zdx)
    zdx_sha = _sha(zdx)
    zpk_sha = inv["archive_sha256"]
    overlay_ini = (
        f"[runtime]\nschema=1\nindex=resources.zdx\nindex_sha256={zdx_sha}\n"
        f"archive=resources.zpk\narchive_sha256={zpk_sha}\n"
    ).encode("ascii")
    (mod_dir / "resource-overlay.ini").write_bytes(overlay_ini)

    revision = _sha(catalog_bytes + zdx + zpk_sha.encode("ascii"))

    # Required preset_install sidecars
    all_records_map = {(k, i): r for k, i, r in records}
    (mod_dir / "stage-rules.bin").write_bytes(stages.encode(stage_rules_list, catalog_bytes, all_records_map))
    cm_bytes = struct.pack("<9I", 0x4D474453, 1, catalog_fnv, 0, 0, 0, 0, 0, 0x811C9DC5)
    (mod_dir / "combat-mechanics.bin").write_bytes(cm_bytes)
    avail_doc = {"schema_version": 1, "provider": "unit_catalog", "revision": revision, "blueprints": {}}
    (mod_dir / "blueprint-availability.json").write_bytes(_json_bytes(avail_doc))
    (mod_dir / "blueprint-availability.bin").write_bytes(acquisition_sources.encode_availability(avail_doc, catalog_fnv))

    atlas_manifest = {
        "schema": "sdgo.unit-skill-atlases/1",
        "owner": owner_key,
        "revision": "",
        "sprites": atlas_sprites,
        "skills": atlas_skills,
    }
    atlas_manifest["revision"] = _sha(_json_bytes({k: v for k, v in atlas_manifest.items() if k != "revision"}))
    atlas_bin = skill_atlases.compile_bundle(
        [atlas_manifest], catalog_sha, zdx_sha, zpk_sha,
        atlas_skill_records, atlas_resources,
    )
    (mod_dir / "skill-atlases.bin").write_bytes(atlas_bin)

    defs = {
        "protocol": "sdgo.unit-family",
        "schema_version": 1,
        "revision": revision,
        "owner": owner_key,
        "families": published_families,
        "registrations": registrations,
        "affiliations": [],
        "skills": skill_ids_list,
        "deferred_entries": [],
        "excluded_contexts": [],
    }
    (mod_dir / "definitions.json").write_bytes(_json_bytes(defs))

    # Copy unit_catalog runtime DLL & module config
    for fname in ("unit_catalog.dll", "manager.json", "symbols.fragment.ini", "default-presets.json"):
        src = unit_catalog_dir / fname
        if src.is_file():
            (mod_dir / fname).write_bytes(src.read_bytes())
    (pkg_dir / "symbols.fragment.ini").write_bytes((unit_catalog_dir / "symbols.fragment.ini").read_bytes())

    mod_ini_text = (unit_catalog_dir / "mod.ini").read_text("utf-8-sig")
    data_files = [
        "symbols.fragment.ini", "catalog.bin", "definitions.json",
        "resource-overlay.ini", "resources.zdx", "resources.zpk",
        "skill-atlases.bin", "stage-rules.bin", "combat-mechanics.bin",
    ]
    mod_ini_text = re.sub(r"(?m)^enabled\s*=.*$", "enabled=1", mod_ini_text)
    mod_ini_text = re.sub(r"(?m)^files\s*=.*$", "files=" + ",".join(data_files), mod_ini_text)
    (mod_dir / "mod.ini").write_bytes(mod_ini_text.encode("utf-8"))

    module_hashes = {
        f"client/sdgo/mods/unit_catalog/{p.name}": _sha(p.read_bytes())
        for p in sorted(mod_dir.iterdir()) if p.is_file()
    }
    module_hashes["symbols.fragment.ini"] = _sha((pkg_dir / "symbols.fragment.ini").read_bytes())
    pkg_manifest = {
        "module": "unit_catalog",
        "schema_version": 1,
        "revision": revision,
        "host": HOST,
        "host_sha256": HOST_SHA256,
        "files": module_hashes,
        "owned_paths": [],
        "resource_overlay": {
            "schema": 1,
            "config": "client/sdgo/mods/unit_catalog/resource-overlay.ini",
            "index": "client/sdgo/mods/unit_catalog/resources.zdx",
            "archive": "client/sdgo/mods/unit_catalog/resources.zpk",
            "index_sha256": zdx_sha,
            "archive_sha256": zpk_sha,
            "entries": len(inv["entries"]),
            "paths": sorted(e["path"] for e in inv["entries"]),
        },
    }
    (pkg_dir / "manifest.json").write_bytes(_json_bytes(pkg_manifest))

    skill_section = {
        "schema": "sdgo.unit-server-dependencies/1",
        "owner": owner_key,
        "revision": "",
        "skills": skill_defs,
    }
    skill_section["revision"] = _sha(_json_bytes({k: v for k, v in skill_section.items() if k != "revision"}))
    funnel_section = {"schema": "sdgo.unit-server-funnels/1", "owner": owner_key, "revision": "", "funnels": []}
    funnel_section["revision"] = _sha(_json_bytes({k: v for k, v in funnel_section.items() if k != "revision"}))

    server_plan = {
        "schema": "sdgo.unit-roster-server-plan/1",
        "owner": owner_key,
        "revision": revision,
        "families": server_families,
        "skills": skill_section,
        "funnels": funnel_section,
        "affiliations": [],
    }
    (target_dir / "server-plan.json").write_bytes(_json_bytes(server_plan))
    for dg in demo_graph_families:
        dg["revision"] = revision
    (target_dir / "form-graph-requests.json").write_bytes(_json_bytes({
        "schema": "sdgo.unit-roster-form-graphs/1",
        "owner": owner_key,
        "revision": revision,
        "requests": demo_graph_families,
    }))
    (target_dir / "registrations.json").write_bytes(_json_bytes({
        "schema_version": 1,
        "provider": "unit_catalog",
        "revision": revision,
        "items": registrations,
    }))

    loaded = batch_server.load_publication(target_dir)
    return {
        "path": str(target_dir),
        "revision": revision,
        "unit_index_range": [hex(min(index_ids)), hex(max(index_ids))],
        "unit_index_count": len(index_ids),
        "zpk_bytes": (mod_dir / "resources.zpk").stat().st_size,
        "summary": loaded.summary(),
    }


def build_sdunit_archives(
    out_dir: Path,
    report: dict,
    blobs_dir: Path,
    baseline: Baseline,
) -> dict:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_bytes = 0
    count = 0
    zip_names: list[str] = []
    for fam in report["families"]:
        members: dict[str, bytes] = {}
        for fm in fam["forms"]:
            uraw = (blobs_dir / f"{fm['record_sha256']}.bin").read_bytes()
            members[f"records/{fm['unit_id']}.bin"] = uraw
            for cw in fm["weapons"]:
                members[f"records/{cw['weapon_id']}.bin"] = (blobs_dir / f"{cw['record_sha256']}.bin").read_bytes()
            for vpath, sha_hex in fm["owned_resources"].items():
                members[vpath] = (blobs_dir / f"{sha_hex}.bin").read_bytes()

        root_fm = next((fm for fm in fam["forms"] if fm["is_root"]), fam["forms"][0])

        def _read_member_or_base(res_name: str) -> bytes:
            norm = res_name.replace("\\", "/").lower()
            return members[norm] if norm in members else baseline.read(norm)

        shop_png = normalize_png(render_portrait(root_fm["sprites"]["shop"], _read_member_or_base))
        cap_png = normalize_png(render_portrait(root_fm["sprites"]["capsule"], _read_member_or_base))
        shop_sha = _sha(shop_png)
        cap_sha = _sha(cap_png)
        proj_assets: list[dict] = []
        for a_sha, a_png, a_fn in ((shop_sha, shop_png, "shop.png"), (cap_sha, cap_png, "capsule.png")):
            a_path = f"assets/{a_sha}.png"
            if a_path not in members:
                members[a_path] = a_png
                proj_assets.append({
                    "sha": a_sha,
                    "path": a_path,
                    "filename": a_fn,
                    "kind": "image",
                    "source": "package-sprite",
                })

        bprof = fam.get("behavior_profile") or ("native-single-form-v1" if len(fam["forms"]) == 1 else "native-linked-forms-v1")
        proj_doc = {
            "protocol": "sdgo.unit-project",
            "schema_version": 2,
            "name": fam["name_cn"][:48],
            "project_key": fam["family_key"],
            "metadata": unit_project.normalize_metadata({
                "english_name": fam["name_en"][:128],
                "declared_unit_id": fam["root_unit_id"],
                "short_description": f"{fam['name_cn']}（SD2样式移植机体）"[:199],
            }),
            "media": {},
            "presentation": {
                "shop": {"asset_sha": shop_sha, "caption": "商城设定售价"},
                "capsule": {"asset_sha": cap_sha, "caption": "由扭蛋模块设定概率"},
            },
            "assets": proj_assets,
            "definitions": {
                "schema_version": 1,
                "root_unit_id": fam["root_unit_id"],
                "behavior_profile": bprof,
                "item_template_id": fam["item_template_id"],
                "item_text": {
                    "description": f"{fam['name_cn']}（SD2客户端资源转换，保留一代战斗机制）。"[:95],
                    "usage": "SD2样式扩展机体；可使用一代强化与涂装。"[:95],
                },
                "units": [fm["server_row"] for fm in fam["forms"]],
                "weapons": [cw["server_row"] for fm in fam["forms"] for cw in fm["weapons"]],
                "blueprints": [],
            },
            "files": {k: _sha(v) for k, v in sorted(members.items())},
            "runtime_installable": False,
            "contains_owner_content": True,
        }
        members["project.json"] = (json.dumps(proj_doc, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for mpath, mbytes in sorted(members.items()):
                zf.writestr(mpath, mbytes)
        raw_zip = buf.getvalue()
        zip_name = f"{fam['root_unit_id']}_{fam['family_key']}.sdunit.zip"
        inspected = archive.inspect_upload(zip_name, raw_zip, baseline)
        if inspected.get("project") is None or inspected["project"].get("schema_version") != 2:
            raise ValueError(f"{zip_name} did not validate as a strict sdgo.unit-project schema_version=2 package")
        if inspected["external_refs"]:
            raise ValueError(f"{zip_name} has unresolved external_refs: {inspected['external_refs'][:5]}")
        (out_dir / zip_name).write_bytes(raw_zip)
        zip_names.append(zip_name)
        max_bytes = max(max_bytes, len(raw_zip))
        count += 1
    return {
        "count": count, "max_zip_bytes": max_bytes, "packages": zip_names,
        "presentation": {
            str(form["unit_id"]): form["presentation"]
            for family in report["families"] for form in family["forms"] if "presentation" in form
        },
    }


def assemble_batch_publication(
    *,
    compile_report: Path,
    blobs_dir: Path,
    deliverables_dir: Path,
    baseline_client: Path,
    server_ini: Path,
    unit_catalog_dir: Path,
) -> dict:
    report = json.loads(compile_report.read_text("utf-8"))
    baseline = Baseline(baseline_client)
    baseline._loose_roots = []
    repo = Repository(server_ini=server_ini)
    rcat = repo.catalog

    def _alloc_contiguous_k85(occupied: set[int], count: int) -> list[int]:
        allocated: list[int] = []
        cursor = 0x375BE1
        while len(allocated) < count:
            if cursor not in occupied:
                allocated.append(cursor)
            cursor += 1
        combined = occupied | set(allocated)
        expected = set(range(0x375BE1, 0x375BE1 + len(combined)))
        if combined != expected:
            missing = sorted(expected - combined)[:5]
            raise ValueError(f"Non-contiguous kind 85 allocation; remaining gaps include {[hex(x) for x in missing]}")
        return allocated

    base_k85 = set(baseline.unit_index())
    batch_ids = _alloc_contiguous_k85(base_k85, len(report["families"]))
    batch_pub = _assemble_publication(
        deliverables_dir / "SD2-Batch-Publication",
        report, blobs_dir, baseline, rcat, unit_catalog_dir,
        index_ids=batch_ids,
    )

    from tempfile import TemporaryDirectory
    with TemporaryDirectory(prefix="sd2-preset-dryrun-") as tmp:
        stub = Path(tmp)
        shutil.copy2(baseline_client / "GOnline.exe", stub / "GOnline.exe")
        stub_mod = stub / "sdgo" / "mods" / "unit_catalog"
        stub_mod.mkdir(parents=True)
        shutil.copy2(unit_catalog_dir / "unit_catalog.dll", stub_mod / "unit_catalog.dll")
        dry_res = preset_install.install(stub, deliverables_dir / "SD2-Batch-Publication", "clean-dry-run", dry_run=True)

    zip_report = build_sdunit_archives(deliverables_dir / "sdunit-packages", report, blobs_dir, baseline)
    receipt = {
        "schema": "sdgo.sdne-deliverables-receipt/1",
        "batch_publication": batch_pub,
        "preset_dry_run": dry_res,
        "sdunit_packages": zip_report,
    }
    (deliverables_dir / "deliverables-receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compile-report", required=True, type=Path)
    parser.add_argument("--blobs-dir", required=True, type=Path)
    parser.add_argument("--deliverables-dir", required=True, type=Path)
    parser.add_argument("--target-client", required=True, type=Path)
    parser.add_argument("--server-ini", required=True, type=Path)
    parser.add_argument("--unit-catalog-dir", required=True, type=Path)
    args = parser.parse_args()
    res = assemble_batch_publication(
        compile_report=args.compile_report,
        blobs_dir=args.blobs_dir,
        deliverables_dir=args.deliverables_dir,
        baseline_client=args.target_client,
        server_ini=args.server_ini,
        unit_catalog_dir=args.unit_catalog_dir,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
