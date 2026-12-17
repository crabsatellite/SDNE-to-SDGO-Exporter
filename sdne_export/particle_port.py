"""Port SD2 beam, ballistic, melee, projectile, and muzzle assets into lossless native formats."""
from __future__ import annotations

from dataclasses import asdict
import io
from hashlib import sha256
from pathlib import Path
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory
import wave

import numpy as np
from PIL import Image

from owner.maps import ani_format, mod_format, txr_format
from owner.units import codec, model_audio_events
from owner.units.assets import Baseline, _image_to_png
from owner.units.effect_resources import inspect_texture, texture_carriers

from .audio_parity import measure_zsd_level, normalize_zsd_level
from .candidate import AXIS, _material_paths, _xml_materials, rest_to_native
from .effects import inspect_particle
from .god_typhoon_effects import fit_mesh
from .model import parse_mesh
from .motion import parse_model_skeleton
from .native_model import emit_rigid_model
from .roster import AssetIndex


COLORS: dict[str, tuple[float, float, float]] = {
    "pink": (1.00, 0.43, 0.84),
    "green": (0.45, 1.00, 0.56),
    "blue": (0.38, 0.78, 1.00),
    "yellow": (1.00, 0.88, 0.36),
    "red": (1.00, 0.34, 0.34),
    "orange": (1.00, 0.62, 0.25),
}

# SD2 DDS particle textures inside AssetIndex
SD2_DDS_SOURCES: dict[str, str] = {
    "beam_bolt": r"textures\fx\beam01.dds",
    "saber_core": r"textures\fx\beam01_pink.dds",
    "beam_streak": r"textures\fx\beam02.dds",
    "beam_rifle": r"textures\fx\beamrifle_01.dds",
    "beam_glow": r"textures\fx\particle_circle03_alpha.dds",
    "glow_soft": r"textures\fx\particle_circle03_alpha.dds",
    "beam_shock": r"textures\fx\direction_shock02_set.dds",
    "beam_hit": r"textures\fx\hit_tex01.dds",
    "mega_noise": r"textures\fx\noise03.dds",
    "flare": r"textures\fx\flare02.dds",
    "flare_clean": r"textures\fx\flare02.dds",
    "flash_clean": r"textures\fx\flash02.dds",
    "ring_wave": r"textures\fx\ringwave07.dds",
    "ring_wave_b": r"textures\fx\ringwave10.dds",
    "slash_line": r"textures\fx\slashline01_red.dds",
    "slash_wave": r"textures\fx\slashwave01.dds",
    "sword_ribbon": r"textures\fx\lighttrail04.dds",
    "spark": r"textures\fx\spark02.dds",
    "muzzle": r"textures\fx\flash01_atlas.dds",
    "smoke": r"textures\fx\smoke_atlas_bright01.dds",
    "boost_blue": r"textures\fx\boost_blue03_atlas.dds",
    "boost_pink": r"textures\fx\boost_pink03_atlas.dds",
    "boost_red": r"textures\fx\boost_red03_atlas.dds",
    "bullet_atlas": r"textures\fx\bullet_atlas01.dds",
    "explosion": r"textures\fx\explosion01_atlas.dds",
    "explosion_b": r"textures\fx\explosion03_atlas.dds",
    "dust": r"textures\fx\direction_dust01_set.dds",
    "dust_cloud": r"textures\fx\clouds_mask1_d.dds",
}

# Authored SD2 UI / state / movement / booster / guard / combat / hit audio sources mapped to mono 44.1kHz PCM16 templates
SD2_SOUNDS: dict[str, tuple[str, str]] = {
    "sdrs/sd2s_beam.zsd": (r"Sound\ms\beam.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_saber.zsd": (r"Sound\ms\saber.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_saber2.zsd": (r"Sound\ms\saber02.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_tonfa.zsd": (r"Sound\ms\Tonfa.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_mg.zsd": (r"Sound\ms\MachineGun.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_bz.zsd": (r"Sound\ms\bazooka.mp3", "sdrs/0157.zsd"),
    "sdrs/sd2s_mega.zsd": (r"Sound\ms\mega_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_kick.zsd": (r"Sound\ms\kick.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_cnt.zsd": (r"Sound\ms\counter.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_ext.zsd": (r"Sound\ms\extra_atk.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_chg1.zsd": (r"Sound\ms\charge.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_chg2.zsd": (r"Sound\ms\charge2.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_ready.zsd": (r"Sound\FX\FX_UI_MSspawn_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_takeoff.zsd": (r"Sound\FX\FX_UI_TakeOff_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_nt.zsd": (r"Sound\ms\weapon\037_newtype_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_transam.zsd": (r"Sound\ms\character\915_transam_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_pose.zsd": (r"Sound\ms\character\916_superarmor_make_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_draw1.zsd": (r"Sound\ms\weapon\028_DTbrandish_01.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_draw2.zsd": (r"Sound\ms\weapon\029_DTbrandish_02.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2s_step1.zsd": (r"Sound\ms\character\905_runground_01.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_step2.zsd": (r"Sound\ms\run02.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_tread1.zsd": (r"Sound\ms\character\909_caterpillar_01.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_tread2.zsd": (r"Sound\ms\character\910_caterpillar_02.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_hover.zsd": (r"Sound\ms\character\911_hover_01.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_hstep.zsd": (r"Sound\ms\destroy_runground_01.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_bst1.zsd": (r"Sound\ms\character\901_booststart_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_bst2.zsd": (r"Sound\ms\character\902_booststart_02.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_bing.zsd": (r"Sound\ms\character\903_boosting_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_bing2.zsd": (r"Sound\ms\character\904_boosting_02.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_gnbst.zsd": (r"Sound\ms\character\914_gnboost_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_quick.zsd": (r"Sound\ms\quick.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_dash.zsd": (r"Sound\ms\dash.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_land.zsd": (r"Sound\ms\character\907_landingground_01.mp3", "sdrs/0064.zsd"),
    "sdrs/sd2s_chg.zsd": (r"Sound\ms\character\912_change_01.mp3", "sdrs/0156.zsd"),
    "sdrs/sd2s_down.zsd": (r"Sound\ms\character\913_down_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_down2.zsd": (r"Sound\ms\down.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_gbr.zsd": (r"Sound\ms\System\1503_Common_guard_break_01.mp3", "sdrs/0054.zsd"),
    "sdrs/sd2s_hit.zsd": (r"Sound\ms\hit.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_br.zsd": (r"Sound\ms\hit\510_hit_beamrifle_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_beam.zsd": (r"Sound\ms\hit_beam.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_bm2.zsd": (r"Sound\ms\hit_beam02.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_sb.zsd": (r"Sound\ms\hit\501_hit_beamsaber_01.mp3", "sdrs/0020.zsd"),
    "sdrs/sd2s_h_swd.zsd": (r"Sound\ms\hit\511_hit_sword_01.mp3", "sdrs/0020.zsd"),
    "sdrs/sd2s_h_mg.zsd": (r"Sound\ms\hit\502_hit_railgun_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_bz.zsd": (r"Sound\ms\hit\504_hit_bazooka_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_bz2.zsd": (r"Sound\ms\hit\505_hit_bazooka_02.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_bz3.zsd": (r"Sound\ms\hit\506_hit_bazooka_03.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_bz4.zsd": (r"Sound\ms\hit\507_hit_bazooka_04.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_mgp.zsd": (r"Sound\ms\hit\503_hit_megaparticlecannon_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_shd.zsd": (r"Sound\ms\hit\508_hit_shieldatk_01.mp3", "sdrs/0054.zsd"),
    "sdrs/sd2s_h_fb.zsd": (r"Sound\ms\hit\512_hit_flashbang_01.mp3", "sdrs/0126.zsd"),
    "sdrs/sd2s_h_pun.zsd": (r"Sound\ms\hit\514_hit_punch_01.mp3", "sdrs/0020.zsd"),
    "sdrs/sd2s_h_tck.zsd": (r"Sound\ms\hit\515_hit_tackle_01.mp3", "sdrs/0020.zsd"),
    "sdrs/sd2s_h_rig.zsd": (r"Sound\ms\hit_rigide.mp3", "sdrs/0064.zsd"),
    # These two previously lazy cues keep their existing source-hash paths.
    "sdrs/sd2u_383707.zsd": (r"Sound\ms\weapon\001_beamsaber_01.mp3", "sdrs/0155.zsd"),
    "sdrs/sd2u_981323.zsd": (r"Sound\ms\weapon\022_beamrifle_01.mp3", "sdrs/0156.zsd"),
}

# Stock counterparts verified in the native model actions or weapon impact fields.
# WAV format donors in SD2_SOUNDS often describe unrelated sounds.
_SOUND_LEVEL_REFERENCES = {
    "sdrs/sd2s_beam.zsd": "sdrs/0003.zsd",
    "sdrs/sd2s_saber.zsd": "sdrs/0030.zsd",
    "sdrs/sd2s_bst1.zsd": "sdrs/0064.zsd",
    "sdrs/sd2s_bst2.zsd": "sdrs/0064.zsd",
    "sdrs/sd2s_land.zsd": "sdrs/0009.zsd",
    "sdrs/sd2s_step1.zsd": "sdrs/0002.zsd",
    "sdrs/sd2s_h_sb.zsd": "sdrs/0020.zsd",
    "sdrs/sd2s_h_br.zsd": "sdrs/0126.zsd",
    "sdrs/sd2u_383707.zsd": "sdrs/0030.zsd",
    "sdrs/sd2u_981323.zsd": "sdrs/0003.zsd",
}

_SOUND_BY_STEM = {
    PurePosixPath_name.lower(): target
    for target, (src_path, _) in SD2_SOUNDS.items()
    for PurePosixPath_name in (src_path.rsplit("\\", 1)[-1],)
}
_SOUND_BY_PATH = {
    src_path.replace("/", "\\").lower(): target
    for target, (src_path, _) in SD2_SOUNDS.items()
}


def ensure_sd2_sound(
    sd2_logical_path: str,
    index: AssetIndex,
    baseline: Baseline,
    overlay: dict[str, bytes],
    ffmpeg_exe: str | None = None,
) -> str | None:
    """Resolve or transcode any SD2 .mp3 sound into a validated 44.1kHz mono PCM16 .zsd in overlay."""
    norm = sd2_logical_path.replace("/", "\\").lower()
    target_vpath = _SOUND_BY_PATH.get(norm) or f"sdrs/sd2u_{sha256(norm.encode('utf-8')).hexdigest()[:6]}.zsd"
    if target_vpath in overlay:
        return target_vpath
    if index.resolve(sd2_logical_path) is None:
        return None
    exe = ffmpeg_exe or shutil.which("ffmpeg")
    if not exe:
        return None
    raw, _ = _convert_sd2_sound(sd2_logical_path, target_vpath, index, baseline, exe)
    overlay[target_vpath] = raw
    return target_vpath

SD2_SLASH_VMESH = r"meshes\fx_mesh\slash02.vmesh"
SD2_BULLET_VMESH = r"meshes\fx_mesh\bullet01.vmesh"


def _dds_to_lossless_png_txr(
    dds_raw: bytes,
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0),
    *,
    crop_box: tuple[int, int, int, int] | None = None,
    rotate_deg: int = 0,
    force_opaque_alpha: bool = False,
    luminance_alpha: bool = False,
    desaturate: bool = False,
) -> bytes:
    """Decode an SD2 DDS sprite at native resolution and encode as lossless RGBA8 PNG TXR."""
    with Image.open(io.BytesIO(dds_raw)) as im:
        rgba = im.convert("RGBA")
        if crop_box is not None:
            w, h = rgba.size
            x0, y0, x1, y1 = crop_box
            if x1 <= w and y1 <= h:
                rgba = rgba.crop(crop_box)
        if rotate_deg == 90:
            rgba = rgba.transpose(Image.Transpose.ROTATE_90)
        elif rotate_deg == 180:
            rgba = rgba.transpose(Image.Transpose.ROTATE_180)
        elif rotate_deg == 270:
            rgba = rgba.transpose(Image.Transpose.ROTATE_270)
        elif rotate_deg:
            raise ValueError(f"Unsupported rotation angle: {rotate_deg}")
        w, h = rgba.size
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
    rgb = arr[..., :3]
    alpha = arr[..., 3:4]
    # Premultiply RGB by alpha when alpha carries the cutout mask so additive emitters never show squares.
    eff_rgb = rgb * alpha if alpha.min() < 0.99 else rgb
    if desaturate:
        eff_rgb = np.repeat(eff_rgb.max(axis=-1, keepdims=True), 3, axis=-1)
    tint_vec = np.asarray(tint, dtype=np.float32).reshape((1, 1, 3))
    out_rgb = np.clip(eff_rgb * tint_vec * 255.0, 0.0, 255.0).astype(np.uint8)
    if luminance_alpha:
        # The native sword trail alpha-blends its ribbon over the scene.
        # Transparent black borders must not dim the entire sweep.
        coverage = eff_rgb.max(axis=-1, keepdims=True)
        out_a = np.rint(coverage * 255.0).astype(np.uint8)
        out_rgb = np.broadcast_to(np.rint(np.clip(tint_vec, 0, 1) * 255).astype(np.uint8), rgb.shape)
    elif force_opaque_alpha:
        out_a = np.full(alpha.shape, 255, dtype=np.uint8)
    else:
        out_a = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    rgba_bytes = np.concatenate((out_rgb, out_a), axis=-1).tobytes()
    data = txr_format.build_png_txr(w, h, rgba_bytes)
    inspect_texture(data)
    return data


def _build_beam_bolt_sheet_txr(
    beam_dds_raw: bytes,
    tint: tuple[float, float, float],
    stock_1467_raw: bytes,
    core_tint: tuple[float, float, float] | None = None,
) -> bytes:
    """Build an 8x8 vertical beam-bolt sprite sheet matching fxrs/0044.zfx UV stepping."""
    ref_png = _image_to_png(stock_1467_raw, require_png=False)
    with Image.open(io.BytesIO(ref_png)) as rim:
        ref_arr = np.asarray(rim.convert("RGB"), dtype=np.float32) / 255.0
    cell_means = np.zeros((8, 8), dtype=np.float32)
    for r in range(8):
        for c in range(8):
            cell_means[r, c] = float(ref_arr[r * 64 : (r + 1) * 64, c * 64 : (c + 1) * 64].max(axis=-1).mean())
    base_mean = max(float(cell_means[0, 0]), 1e-4)

    with Image.open(io.BytesIO(beam_dds_raw)) as bim:
        b_im = bim.convert("RGBA").transpose(Image.Transpose.ROTATE_90).resize((64, 64), Image.Resampling.BILINEAR)
        barr = np.asarray(b_im, dtype=np.float32) / 255.0
    # Center the vertical beam horizontally around x = 32 and soften top/bottom tips
    lum = (barr[..., :3] * barr[..., 3:4]).max(axis=-1)
    xs = np.arange(64, dtype=np.float32)[None, :]
    w_sum = float(lum.sum())
    if w_sum > 1e-4:
        cx = float((lum * xs).sum() / w_sum)
        shift_x = int(round(32.0 - cx))
        if shift_x != 0:
            barr = np.roll(barr, shift_x, axis=1)
            if shift_x > 0:
                barr[:, :shift_x] = 0.0
            else:
                barr[:, shift_x:] = 0.0
    intensity = (barr[..., :3] * barr[..., 3:4]).max(axis=-1)
    taper_top = np.linspace(0.25, 1.0, 6, dtype=np.float32)[:, None]
    taper_bot = np.linspace(1.0, 0.25, 6, dtype=np.float32)[:, None]
    intensity[:6, :] *= taper_top
    intensity[-6:, :] *= taper_bot

    tint_vec = np.asarray(tint, dtype=np.float32).reshape((1, 1, 3))
    # Preserve the native per-frame luminous profile. Thinning and
    # dimming every cell independently attenuates a short bolt twice.
    sheet = np.zeros((512, 512, 4), dtype=np.uint8)
    sheet[..., 3] = 255
    for r in range(8):
        for c in range(8):
            rows = slice(r * 64, (r + 1) * 64)
            cols = slice(c * 64, (c + 1) * 64)
            envelope = ref_arr[rows, cols].max(axis=-1)
            relative = float(np.clip(cell_means[r, c] / base_mean, 0.0, 1.0))
            emission = np.maximum(envelope, intensity * relative)
            core = np.clip((emission - .55) / .45, 0, 1)[..., None]
            peak = np.asarray(core_tint or (1., 1., 1.), dtype=np.float32)
            rgb = emission[..., None] * (tint_vec * (1.0 - core) + peak * core)
            sheet[rows, cols, :3] = np.rint(np.clip(rgb * 255, 0, 255)).astype(np.uint8)
    data = txr_format.build_png_txr(512, 512, sheet.tobytes())
    inspect_texture(data)
    return data


def _build_centered_booster_txr(
    dds_raw: bytes,
    tint: tuple[float, float, float],
    *,
    desaturate: bool = False,
) -> bytes:
    """Extract cell (0,0) from a 2x2 SD2 booster atlas, orient vertically with root at bottom, and center it."""
    with Image.open(io.BytesIO(dds_raw)) as im:
        rgba = im.convert("RGBA")
        if rgba.width >= 512 and rgba.height >= 512:
            rgba = rgba.crop((0, 0, 256, 256))
        rgba = rgba.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4] if arr[..., 3].min() < 0.99 else arr[..., :3]
    lum = rgb.max(axis=-1)
    h_px, w_px = arr.shape[:2]
    ys = np.arange(h_px, dtype=np.float32)[:, None]
    xs = np.arange(w_px, dtype=np.float32)[None, :]
    w_sum = max(float(lum.sum()), 1e-4)
    cx0 = float((lum * xs).sum() / w_sum)
    cy0 = float((lum * ys).sum() / w_sum)
    sx = float(np.sqrt((((xs - cx0) ** 2) * lum).sum() / w_sum))
    sy = float(np.sqrt((((ys - cy0) ** 2) * lum).sum() / w_sum))
    # Rotate horizontal booster flames 90 degrees so cone UVs (corr(z, v) = -0.987) align flame along cone length
    if sx > sy:
        arr = np.rot90(arr, k=3)
        rgb = arr[..., :3] * arr[..., 3:4] if arr[..., 3].min() < 0.99 else arr[..., :3]
        lum = rgb.max(axis=-1)
        w_sum = max(float(lum.sum()), 1e-4)
    # Place the bright nozzle root in the lower half (y > 0.5*H), fading toward the tip (y -> 0) matching txrs/0371.txr
    if float(lum[h_px // 2 :, :].sum()) < float(lum[: h_px // 2, :].sum()):
        arr = arr[::-1, :, :]
        rgb = rgb[::-1, :, :]
        lum = lum[::-1, :]
    cx = float((lum * xs).sum() / w_sum)
    shift_x = int(round(w_px * 0.5 - cx))
    if shift_x != 0:
        rgb = np.roll(rgb, shift_x, axis=1)
        if shift_x > 0:
            rgb[:, :shift_x] = 0.0
        else:
            rgb[:, shift_x:] = 0.0
    taper = np.exp(-(((xs - w_px * 0.5) / (0.34 * w_px)) ** 2))[..., None]
    rgb = rgb * taper * 1.40
    if desaturate:
        rgb = np.repeat(rgb.max(axis=-1, keepdims=True), 3, axis=-1)
    tint_vec = np.asarray(tint, dtype=np.float32).reshape((1, 1, 3))
    core_w = np.clip((lum[..., None] * taper - 0.50) / 0.50, 0.0, 1.0) * 0.45
    out_rgb = np.clip((rgb * tint_vec + core_w) * 255.0, 0.0, 255.0).astype(np.uint8)
    out_a = np.full((h_px, w_px, 1), 255, dtype=np.uint8)
    data = txr_format.build_png_txr(w_px, h_px, np.concatenate((out_rgb, out_a), axis=-1).tobytes())
    inspect_texture(data)
    return data


def _build_cone_booster_txr(
    dds_raw: bytes,
    tint: tuple[float, float, float],
    *,
    use_alpha: bool = False,
    desaturate: bool = False,
) -> bytes:
    """Build a 360-degree UV-wrapped booster flame texture with zero dark horizontal seams for 3D cones."""
    with Image.open(io.BytesIO(dds_raw)) as im:
        rgba = im.convert("RGBA")
        if rgba.width >= 512 and rgba.height >= 512:
            rgba = rgba.crop((0, 0, 256, 256))
        rgba = rgba.resize((128, 128), Image.Resampling.BILINEAR)
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4] if arr[..., 3].min() < 0.99 else arr[..., :3]
    lum = rgb.max(axis=-1)
    h_px, w_px = arr.shape[:2]
    ys = np.arange(h_px, dtype=np.float32)[:, None]
    xs = np.arange(w_px, dtype=np.float32)[None, :]
    w_sum = max(float(lum.sum()), 1e-4)
    cx0 = float((lum * xs).sum() / w_sum)
    cy0 = float((lum * ys).sum() / w_sum)
    sx = float(np.sqrt((((xs - cx0) ** 2) * lum).sum() / w_sum))
    sy = float(np.sqrt((((ys - cy0) ** 2) * lum).sum() / w_sum))
    if sx > sy:
        arr = np.rot90(arr, k=3)
        rgb = arr[..., :3] * arr[..., 3:4] if arr[..., 3].min() < 0.99 else arr[..., :3]
        lum = rgb.max(axis=-1)
    if float(lum[h_px // 2 :, :].sum()) < float(lum[: h_px // 2, :].sum()):
        rgb = rgb[::-1, :, :]
        lum = lum[::-1, :]
    # Extract peak flame silhouette along Y and tile/mirror smoothly across all horizontal U in [0, 1]
    row_profile = np.percentile(lum, 92.0, axis=1).astype(np.float32)
    row_max = max(float(row_profile.max()), 1e-4)
    norm_v = np.clip(row_profile / row_max, 0.0, 1.0)
    # Add smooth helical streak modulation so 360-degree cones look textured without blacking out any angle
    u_phase = 2.0 * np.pi * xs / float(w_px)
    streak = 0.78 + 0.22 * np.cos(u_phase * 2.0) * (0.7 + 0.3 * np.sin(u_phase * 3.0 + ys * 0.12))
    v_frac = ys / max(1.0, float(h_px - 1))
    nozzle_boost = np.clip((v_frac - 0.35) / 0.65, 0.0, 1.0)
    intensity = np.clip(norm_v[:, None] * streak * (0.85 + 0.55 * nozzle_boost), 0.0, 1.0)
    # Guarantee tip fades cleanly at v -> 0 and stays bright at nozzle v -> 1
    tip_fade = np.clip(v_frac / 0.25, 0.0, 1.0)
    intensity = np.clip(intensity * tip_fade, 0.0, 1.0)
    if desaturate:
        base_col = np.repeat(intensity[..., None], 3, axis=-1)
    else:
        # Preserve flame hue from brightest center column while ensuring rich luminance
        col_norm = rgb.max(axis=1, keepdims=True)
        col_norm = np.where(col_norm > 1e-4, col_norm, 1.0)
        hue_row = rgb.mean(axis=1, keepdims=True) / np.maximum(rgb.mean(axis=1, keepdims=True).max(axis=-1, keepdims=True), 1e-4)
        base_col = np.broadcast_to(hue_row, (h_px, w_px, 3)) * intensity[..., None]
    tint_vec = np.asarray(tint, dtype=np.float32).reshape((1, 1, 3))
    white_core = np.clip((intensity * nozzle_boost - 0.42) / 0.58, 0.0, 1.0)[..., None] * 0.72
    out_rgb = np.clip((base_col * tint_vec * 1.15 + white_core) * 255.0, 0.0, 255.0).astype(np.uint8)
    if use_alpha:
        out_a = np.clip(intensity[..., None] * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        out_a = np.full((h_px, w_px, 1), 255, dtype=np.uint8)
    data = txr_format.build_png_txr(w_px, h_px, np.concatenate((out_rgb, out_a), axis=-1).tobytes())
    inspect_texture(data)
    return data


def _build_saber_core_txr(glow_dds_raw: bytes, tint: tuple[float, float, float]) -> bytes:
    """Build a vivid white-hot core + tinted halo texture for Global_Script beam saber emitters."""
    with Image.open(io.BytesIO(glow_dds_raw)) as im:
        rgba = im.convert("RGBA").resize((64, 64), Image.Resampling.BILINEAR)
        arr = np.asarray(rgba, dtype=np.float32) / 255.0
    mask = np.clip((arr[..., :3].max(axis=-1)) * arr[..., 3] * 1.35, 0.0, 1.0)
    tint_vec = np.asarray(tint, dtype=np.float32).reshape((1, 1, 3))
    core = np.clip((mask - 0.45) / 0.55, 0.0, 1.0)[..., None] * 0.70
    out_rgb = np.clip((mask[..., None] * tint_vec + core) * 255.0, 0.0, 255.0).astype(np.uint8)
    out_a = np.full((64, 64, 1), 255, dtype=np.uint8)
    data = txr_format.build_png_txr(64, 64, np.concatenate((out_rgb, out_a), axis=-1).tobytes())
    inspect_texture(data)
    return data


def rewrite_zfx_carriers(
    donor_zfx: bytes,
    txr_map: dict[int, str],
    model_leaf: str | dict[int, str] | None = None,
) -> bytes:
    """Clone a verified native ZFX donor and rewrite its texture and model carrier slots."""
    info = texture_carriers(donor_zfx)
    buf = bytearray(donor_zfx)
    for row in info["textures"]:
        idx = row["emitter"]
        if row["texture"] is None and idx not in txr_map:
            start = row["offset"]
            buf[start:start + row["length"]] = b"\0" * row["length"]
            continue
        leaf = txr_map[idx]
        if not leaf.lower().endswith(".txr") or "/" in leaf or "\\" in leaf:
            raise ValueError(f"Expected bare *.txr leaf, got {leaf!r}")
        encoded = leaf.encode("ascii") + b"\0"
        if len(encoded) > row["length"]:
            raise ValueError(f"ZFX texture leaf too long: {leaf!r}")
        start = row["offset"]
        buf[start:start + row["length"]] = encoded.ljust(row["length"], b"\0")
    for row in info["models"]:
        idx = row["emitter"]
        if isinstance(model_leaf, dict):
            leaf = model_leaf.get(idx) or row["literal"]
        else:
            leaf = model_leaf or row["literal"]
        if not row["literal"] and not leaf:
            start = row["offset"]
            buf[start:start + 32] = b"\0" * 32
            continue
        if not leaf.lower().endswith(".mod") or "/" in leaf or "\\" in leaf:
            raise ValueError(f"Expected bare *.mod leaf, got {leaf!r}")
        encoded = leaf.encode("ascii") + b"\0"
        if len(encoded) > 32:
            raise ValueError(f"ZFX model leaf too long: {leaf!r}")
        start = row["offset"]
        buf[start:start + 32] = encoded.ljust(32, b"\0")
    out = bytes(buf)
    texture_carriers(out)
    return out


def _rebind_mesh_texture(donor_mod_bytes: bytes, texture_virtual_path: str) -> bytes:
    model = mod_format.parse(donor_mod_bytes)
    win_path = texture_virtual_path.replace("/", "\\")
    for mat in model.materials:
        mat.texture = win_path
    for kmat in model.kudiz_materials:
        kmat.textures = [win_path if t else "" for t in kmat.textures]
        if not any(kmat.textures):
            kmat.textures = [win_path, "", "", ""]
    for action in model.animations:
        action.end_offset = None
    encoded = mod_format.serialize(model)
    parsed = mod_format.parse(encoded)
    if problems := mod_format.validate(parsed):
        raise ValueError("Invalid ZFX mesh model: " + "; ".join(problems))
    return encoded


def _mp3_to_zsd(mp3: bytes, reference_wav: bytes, ffmpeg: str) -> bytes:
    with wave.open(io.BytesIO(reference_wav), "rb") as audio:
        channels, rate = audio.getnchannels(), audio.getframerate()
        if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
            raise ValueError("Reference native ZSD does not use PCM16")
    fmt = "wav" if mp3[:4] == b"RIFF" else "mp3"
    with TemporaryDirectory(prefix="sdne-sfx-") as work:
        output = Path(work) / "out.wav"
        res = subprocess.run(
            [
                ffmpeg, "-v", "error", "-nostdin", "-f", fmt, "-i", "pipe:0",
                "-map", "0:a:0", "-ac", str(channels), "-ar", str(rate),
                "-c:a", "pcm_s16le", "-fflags", "+bitexact", "-flags:a", "+bitexact",
                "-f", "wav", str(output),
            ],
            input=mp3, capture_output=True, check=False,
        )
        if res.returncode:
            raise ValueError("Audio conversion failed: " + res.stderr.decode("utf-8", "replace"))
        raw = output.read_bytes()
    with wave.open(io.BytesIO(raw), "rb") as decoded:
        if (decoded.getnchannels(), decoded.getframerate(), decoded.getsampwidth()) != (channels, rate, 2):
            raise ValueError("Converted ZSD format mismatch")
        if decoded.getnframes() == 0:
            raise ValueError("Converted ZSD is empty")
    return raw


def _convert_sd2_sound(
    source: str, target: str, index: AssetIndex, baseline: Baseline, ffmpeg: str,
) -> tuple[bytes, dict]:
    format_template = SD2_SOUNDS.get(target, (source, "sdrs/0156.zsd"))[1]
    level_reference = _SOUND_LEVEL_REFERENCES.get(target)
    try:
        raw = _mp3_to_zsd(index.read(source), baseline.read(format_template), ffmpeg)
        if level_reference:
            raw, adjustment = normalize_zsd_level(raw, baseline.read(level_reference))
            details = asdict(adjustment)
            details["active_rms_residual_db"] = adjustment.output.active_rms_dbfs - adjustment.reference.active_rms_dbfs
        else:
            details = {"output": asdict(measure_zsd_level(raw)), "applied_gain_db": 0.0}
        model_audio_events.validate_zsd_3d_wav(raw)
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Cannot port sound {source}: {exc}") from exc
    return raw, {"source_asset": source, "level_reference": level_reference, **details}


def _compile_unskinned_vmesh_mod(
    index: AssetIndex,
    vmesh_path: str,
    texture_vpath: str,
    texture_bytes: bytes,
    overlay: dict[str, bytes],
    *,
    target_length_z: float | None = None,
    rotate_x_to_z: bool = False,
) -> bytes:
    mesh = parse_mesh(index.read(vmesh_path))
    basis = np.eye(4, dtype=np.float64)
    if rotate_x_to_z:
        # Rotate +90 deg around Y: (x, y, z) -> (z, y, -x), det=+1; aligns SD2 X-axis forward to 1st-gen Z-axis
        rot_y = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
        rot_axis = rot_y @ AXIS
    else:
        rot_axis = AXIS
    pts = np.asarray(mesh.positions, dtype=np.float64) @ rot_axis.T
    cur_z = max(1e-3, float(pts[:, 2].max() - pts[:, 2].min()))
    cur_max = max(1e-3, float(np.ptp(pts, axis=0).max()))
    scale = (target_length_z / cur_z) if target_length_z and cur_z > 0.1 else ((target_length_z / cur_max) if target_length_z else 0.1)
    basis[:3, :3] = rot_axis * scale
    rig = [ani_format.SkeletonBone(name="NULL", parent=-1, translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0))]
    overlay[texture_vpath] = texture_bytes
    n_mats = max(1, len(mesh.materials))
    carrier = emit_rigid_model(mesh, rig, basis, [texture_vpath] * n_mats, ())
    encoded = mod_format.serialize(carrier.carrier, normalize=True)
    parsed = mod_format.parse(encoded)
    if probs := mod_format.validate(parsed):
        raise ValueError(f"Invalid compiled vmesh mod {vmesh_path}: {probs}")
    return encoded


def _compile_authored_projectile_mod(
    index: AssetIndex,
    model_path: str,
    prefix: str,
    target_length_z: float,
    overlay: dict[str, bytes],
) -> bytes:
    raw = index.read(model_path)
    mesh = parse_mesh(raw)
    rig = parse_model_skeleton(raw)
    skel = rest_to_native(rig, 1.0) if rig is not None else [
        ani_format.SkeletonBone(name="NULL", parent=-1, translation=(0.0, 0.0, 0.0), rotation=(0.0, 0.0, 0.0, 1.0)),
    ]
    # Rotate longest SD2 axis onto +Z if needed so shells/missiles fly nose-first
    pts_axis = np.asarray(mesh.positions, dtype=np.float64) @ AXIS.T
    ext_axis = np.ptp(pts_axis, axis=0)
    if ext_axis[0] > ext_axis[2] * 1.25:
        rot = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64) @ AXIS
    else:
        rot = AXIS
    pts_rot = np.asarray(mesh.positions, dtype=np.float64) @ rot.T
    scale = target_length_z / max(1e-3, float(pts_rot[:, 2].max() - pts_rot[:, 2].min()))
    basis = np.eye(4, dtype=np.float64)
    basis[:3, :3] = rot * scale
    if rig is not None:
        skel = rest_to_native(rig, scale)
    xml_path = model_path + "_data\\materials.xml"
    authored = _xml_materials(index, xml_path, use_authored_ambient=True) if index.resolve(xml_path) else {}
    textures, colours = _material_paths(mesh, index, overlay, prefix, authored, bake_tint=False)
    carrier = emit_rigid_model(mesh, skel, basis, textures, (), material_colours=colours)
    encoded = mod_format.serialize(carrier.carrier, normalize=True)
    if probs := mod_format.validate(mod_format.parse(encoded)):
        raise ValueError(f"Invalid projectile mod {model_path}: {probs}")
    return encoded


def _build_projectile_bank(index: AssetIndex, overlay: dict[str, bytes], dds: dict[str, bytes]) -> None:
    """Compile 2nd-gen 3D projectile .mod models covering weapon offset 348."""
    # 1. Linear rifle / energy bolt (matches mdrs/1310, 2096, 3535 ~4.16 length)
    bolt_tex = _dds_to_lossless_png_txr(dds["beam_bolt"], COLORS["blue"])
    overlay["mdrs/sd2pj_lin.mod"] = _compile_unskinned_vmesh_mod(
        index, SD2_BULLET_VMESH, "txrs/sd2pj_lin.txr", bolt_tex, overlay,
        target_length_z=4.16, rotate_x_to_z=True,
    )
    # 2. Railgun / yellow tracer bolt
    rail_tex = _dds_to_lossless_png_txr(dds["beam_bolt"], COLORS["yellow"])
    overlay["mdrs/sd2pj_rail.mod"] = _compile_unskinned_vmesh_mod(
        index, SD2_BULLET_VMESH, "txrs/sd2pj_rail.txr", rail_tex, overlay,
        target_length_z=4.16, rotate_x_to_z=True,
    )
    # 3. Missile / 4-tube rocket (SD2 Jegan red missile)
    overlay["mdrs/sd2pj_msl.mod"] = _compile_authored_projectile_mod(
        index, r"models\character\pc\10800\10805_jegan_type_d\red_missile_bulet.model",
        "sd2pjmsl", 4.16, overlay,
    )
    # 4. Bazooka / grenade shell (SD2 Unicorn bazooka bullet)
    overlay["mdrs/sd2pj_shl.mod"] = _compile_authored_projectile_mod(
        index, r"models\character\pc\10800\10806_unicorn_gundam\unicorn_gundam_bazooka_bullet.model",
        "sd2pjshl", 3.60, overlay,
    )
    # 5. Thrown beam blade / boomerang / axe (SD2 Wing beam saber)
    overlay["mdrs/sd2pj_bld.mod"] = _compile_authored_projectile_mod(
        index, r"models\character\pc\11600\11605_wing_gundam_ma\wing_gundam_beam_saber.model",
        "sd2pjbld", 5.44, overlay,
    )


def _clone_donor_zfx(
    baseline: Baseline,
    donor_path: str,
    overlay: dict[str, bytes],
    color: str,
    tex_prefix: str,
    dds_by_emitter: dict[int, tuple[bytes, tuple[int, int, int, int] | None]],
    model_bytes: tuple[str, bytes] | dict[int, tuple[str, bytes]] | None = None,
    *, layer_tints: tuple[tuple[float, float, float], ...] = (),
) -> bytes:
    donor_raw = baseline.read(donor_path)
    tc = texture_carriers(donor_raw)
    tint = COLORS[color]
    txr_map: dict[int, str] = {}
    for row in tc["textures"]:
        if row["texture"] is None:
            continue
        ei = row["emitter"]
        target_leaf = f"{tex_prefix}_{color}_{ei}.txr"
        target_vpath = f"txrs/{target_leaf}"
        if target_vpath not in overlay:
            dds_raw, crop_box = dds_by_emitter.get(ei) or next(iter(dds_by_emitter.values()))
            applied = layer_tints[min(ei, len(layer_tints) - 1)] if layer_tints else tint
            overlay[target_vpath] = _dds_to_lossless_png_txr(
                dds_raw, applied, crop_box=crop_box,
                desaturate=bool(layer_tints and donor_path in ("fxrs/0199.zfx", "fxrs/0027.zfx")),
            )
        txr_map[ei] = target_leaf
    model_leaf: str | dict[int, str] | None = None
    if isinstance(model_bytes, dict):
        model_leaf = {}
        for ei, (mv, mraw) in model_bytes.items():
            overlay[mv] = mraw
            model_leaf[ei] = mv.split("/", 1)[1]
    elif model_bytes is not None:
        model_vpath, mraw = model_bytes
        overlay[model_vpath] = mraw
        model_leaf = model_vpath.split("/", 1)[1]
    rewritten = rewrite_zfx_carriers(donor_raw, txr_map, model_leaf=model_leaf)
    if layer_tints and donor_path in ("fxrs/0044.zfx", "fxrs/0199.zfx", "fxrs/0027.zfx"):
        rewritten = _neutral_beam_multiplier(rewritten, donor_path)
    if layer_tints and donor_path == "fxrs/0067.zfx":
        # The flash texture already carries the layer colour. The stock
        # emitter multiplies it again by RGB min/max pairs. Keep the native
        # brightness per layer and remove only that second hue.
        rewritten = _neutral_flash_multiplier(rewritten)
    return rewritten


def _neutral_beam_multiplier(raw: bytes, donor_path: str) -> bytes:
    """Avoid multiplying an already tinted beam, impact or flash by a second hue."""
    info = texture_carriers(raw)
    expected = {"fxrs/0044.zfx": 1, "fxrs/0199.zfx": 6, "fxrs/0027.zfx": 4}
    layers = info["textures"]
    if (info["version"] != 5 or len(layers) != expected[donor_path]
            or any(layer["emitter_type"] != 1 for layer in layers)):
        raise ValueError(f"Unexpected beam layer layout in {donor_path}")
    result = bytearray(raw)
    for layer in layers:
        at = layer["offset"] - 4 + 278
        channels = struct.unpack_from("<6f", raw, at)
        if not all(0 <= value <= 1 for value in channels):
            raise ValueError(f"Invalid beam colour range in {donor_path}")
        # Retain the native lower and upper intensity bounds independently.
        limits = (max(channels[::2]), max(channels[1::2]))
        struct.pack_into("<6f", result, at, *(limits * 3))
    return bytes(result)


def _neutral_flash_multiplier(raw: bytes) -> bytes:
    info = texture_carriers(raw)
    layers = info["textures"]
    if info["version"] != 5 or len(layers) != 3 or any(x["emitter_type"] != 1 for x in layers):
        raise ValueError("Unexpected ballistic flash layout")
    result = bytearray(raw)
    for layer, expected in zip(layers, ((.8, .5, .3), (.6, .4, .2), (1., .7, .4)), strict=True):
        at = layer["offset"] - 4 + 278
        values = struct.unpack_from("<6f", raw, at)
        if not all(abs(channel - expected[i // 2]) <= 1e-5 for i, channel in enumerate(values)):
            raise ValueError("Unexpected ballistic flash channel ranges")
        struct.pack_into("<6f", result, at, *([max(expected)] * 6))
    return bytes(result)


def _extract_vpfx_dds_pool(index: AssetIndex, vpfx_paths: list[str]) -> dict[str, bytes]:
    """Read unit-authored .vpfx files to verify all referenced SD2 .dds particle textures decode cleanly."""
    pool: dict[str, bytes] = {}
    for vp in vpfx_paths:
        try:
            info = inspect_particle(index, vp, include_dynamics=False)
        except Exception:
            continue
        for ly in info["layers"]:
            for rr in ly["resource_references"]:
                lp = rr["logical_path"]
                if lp.lower().endswith(".dds") and lp not in pool and index.resolve(lp):
                    pool[lp] = index.read(lp)
    return pool


def _particle_tints(index, name: str) -> tuple[tuple[float, float, float], ...]:
    """Read the RGB channels of enabled Vision layers, preserving authored order."""
    info = inspect_particle(index, name, include_dynamics=True, resolve_resources=False)
    return tuple(
        tuple(((layer["dynamics"]["lighting"]["modcolor_wire_u32"] >> bit) & 255) / 255
              for bit in (0, 8, 16))
        for layer in info["layers"] if layer["enabled"]
    )


def build_particle_and_audio_bank(
    index: AssetIndex,
    baseline: Baseline,
    *,
    ffmpeg: str | None = None,
    unit_vpfx_paths: list[str] | None = None,
) -> tuple[dict[str, bytes], dict]:
    """Generate all lossless SD2 .zfx, PNG .txr, .mod (beam/slash/projectile meshes), and .zsd audio files."""
    ffmpeg_exe = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg not found on PATH")

    dds = {key: index.read(path) for key, path in SD2_DDS_SOURCES.items()}
    if unit_vpfx_paths:
        _extract_vpfx_dds_pool(index, unit_vpfx_paths)
    overlay: dict[str, bytes] = {}
    beam_mesh_donor = baseline.read("mdrs/0322.mod")
    beam_palettes = {
        "green": _particle_tints(index, r"Particles\ms\FreedomGundam\Freedom_Gundam_BeamBullet01.vpfx"),
        "pink": _particle_tints(index, r"Particles\ms\BeamBullet_Pink.vpfx"),
    }
    impact_palettes = {
        "green": _particle_tints(index, r"Particles\Hit_FX\BeamHit_Green.vpfx"),
        "pink": _particle_tints(index, r"Particles\Hit_FX\BeamHit_Pink.vpfx"),
    }

    for color in ("pink", "green", "blue", "yellow", "red"):
        tint = COLORS[color]
        palette = beam_palettes.get(color) or (tint,)
        # 1. Beam Rifle bolt (fxrs/0044.zfx -> 8x8 vertical sprite sheet built from SD2 beam01.dds)
        overlay[f"txrs/sd2fx_b_{color}_0.txr"] = _build_beam_bolt_sheet_txr(
            dds["beam_bolt"], palette[0], baseline.read("txrs/1467.txr"), core_tint=palette[-1],
        )
        overlay[f"fxrs/sd2fx_br_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0044.zfx", overlay, color, "sd2fx_b",
            {0: (dds["beam_bolt"], None)}, layer_tints=palette,
        )
        # 2. Beam Hit (fxrs/0027.zfx -> SD2 glow/streak/flare/hit)
        overlay[f"fxrs/sd2fx_bh_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0027.zfx", overlay, color, "sd2fx_h",
            {
                0: (dds["beam_glow"], None),
                1: (dds["beam_streak"], None),
                2: (dds["flare"], None),
                3: (dds["beam_hit"], None),
            }, layer_tints=impact_palettes.get(color) or palette,
        )
        # 3. Mega / High-output Beam (fxrs/0049.zfx + beam mesh)
        mb_tex = f"txrs/sd2fx_mb_{color}.txr"
        overlay[mb_tex] = _dds_to_lossless_png_txr(dds["mega_noise"], tint)
        mb_mod_path = f"mdrs/sd2fx_bm_{color}.mod"
        mb_mod_bytes = _rebind_mesh_texture(beam_mesh_donor, mb_tex)
        overlay[f"fxrs/sd2fx_mgb_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0049.zfx", overlay, color, "sd2fx_m",
            {}, model_bytes=(mb_mod_path, mb_mod_bytes),
        )
        # 4. Melee Slash / Hit (fxrs/0033.zfx)
        overlay[f"fxrs/sd2fx_sl_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0033.zfx", overlay, color, "sd2fx_s",
            {
                0: (dds["beam_shock"], None),
                1: (dds["beam_hit"], None),
                2: (dds["beam_glow"], None),
                3: (dds["beam_glow"], None),
                4: (dds["flare"], None),
            },
        )
        # 5. Beam Muzzle Flash (fxrs/0199.zfx)
        overlay[f"fxrs/sd2fx_mz_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0199.zfx", overlay, color, "sd2fx_z",
            {
                0: (dds["muzzle"], (0, 0, 64, 64)),
                1: (dds["flare"], None),
                2: (dds["spark"], None),
                3: (dds["beam_glow"], None),
                4: (dds["flare"], None),
                5: (dds["beam_rifle"], None),
            }, layer_tints=palette,
        )

    # Heavy blast / explosions
    for color in ("orange", "pink", "green", "blue"):
        overlay[f"fxrs/sd2fx_ex_{color}.zfx"] = _clone_donor_zfx(
            baseline, "fxrs/0045.zfx", overlay, color, "sd2fx_e",
            {
                0: (dds["explosion"], (0, 0, 256, 256)),
                1: (dds["flare"], None),
                2: (dds["beam_glow"], None),
                3: (dds["spark"], None),
            },
        )

    # Model paint must not tint ballistic flashes. The native emitters
    # provide timing and topology, the source layers provide their colours.
    muzzle_tints = _particle_tints(index, r"Particles\ms\Zaku\MachineGun_Fire01.vpfx")
    bullet_tints = _particle_tints(index, r"Particles\ms\GunTank\GunTank_Vulcan_Bullet01.vpfx")
    shot_tints = _particle_tints(index, r"Particles\ms\Zaku\10004_Zakull_Machinegun_Shot01.vpfx")
    spark_tints = _particle_tints(index, r"Particles\Hit_FX\Eff_Hit_MachineGun_01.vpfx")
    # Ballistic tracer / hit / bazooka smoke / muzzle / solid melee
    overlay["fxrs/sd2fx_mg_tr.zfx"] = _clone_donor_zfx(
        baseline, "fxrs/0549.zfx", overlay, "orange", "sd2fx_gt",
        {0: (dds["bullet_atlas"], None), 1: (dds["spark"], None)},
        layer_tints=(bullet_tints[0], shot_tints[2]),
    )
    overlay["fxrs/sd2fx_mg_hit.zfx"] = _clone_donor_zfx(
        baseline, "fxrs/0026.zfx", overlay, "orange", "sd2fx_gh",
        {0: (dds["spark"], None), 1: (dds["spark"], None), 2: (dds["flare"], None), 3: (dds["spark"], None)},
        layer_tints=spark_tints,
    )
    overlay["fxrs/sd2fx_bz_tr.zfx"] = _clone_donor_zfx(
        baseline, "fxrs/0460.zfx", overlay, "orange", "sd2fx_bz",
        {0: (dds["smoke"], (0, 0, 256, 256))},
    )
    overlay["fxrs/sd2fx_mz_gun.zfx"] = _clone_donor_zfx(
        baseline, "fxrs/0067.zfx", overlay, "orange", "sd2fx_zg",
        {
            0: (dds["muzzle"], (0, 0, 64, 64)),
            1: (dds["flare"], None),
            2: (dds["spark"], None),
        }, layer_tints=muzzle_tints,
    )
    overlay["fxrs/sd2fx_ml_std.zfx"] = _clone_donor_zfx(
        baseline, "fxrs/0081.zfx", overlay, "orange", "sd2fx_mo",
        {0: (dds["beam_hit"], None), 1: (dds["flare"], None), 2: (dds["spark"], None), 3: (dds["spark"], None), 4: (dds["flare"], None)},
    )

    # Sword swing ribbon textures (Unit record @0xF4C, flipped 180 deg to match stock 0767.txr)
    axe_tint, = _particle_tints(index, r"Particles\ms\Zaku\Zaku_Slash01.vpfx")
    for color, tint in {**COLORS, "hawk": axe_tint}.items():
        overlay[f"txrs/sd2swd_{color}.txr"] = _dds_to_lossless_png_txr(
            dds["sword_ribbon"], tint, rotate_deg=180, luminance_alpha=True, desaturate=True,
        )

    # Compiled SD2 slash mesh carrier (single-node unskinned template for mesh emitter fitting)
    slash_tex_base = _dds_to_lossless_png_txr(dds["slash_wave"], (1.0, 1.0, 1.0), force_opaque_alpha=True)
    slash_base_mod = _compile_unskinned_vmesh_mod(
        index, SD2_SLASH_VMESH, "txrs/sd2fx_slbase.txr", slash_tex_base, overlay,
    )
    overlay["mdrs/sd2fx_slbase.mod"] = slash_base_mod

    # 3D Projectiles (weapon offset 348)
    _build_projectile_bank(index, overlay, dds)

    # Convert the source sound bank and record each level decision for the compiler receipt.
    audio_levels = {}
    for target_vpath, (sd2_sound_path, _) in SD2_SOUNDS.items():
        if index.resolve(sd2_sound_path) is None:
            audio_levels[target_vpath] = {"source_asset": sd2_sound_path, "status": "source_unavailable"}
            continue
        zsd_raw, audio_levels[target_vpath] = _convert_sd2_sound(sd2_sound_path, target_vpath, index, baseline, ffmpeg_exe)
        overlay[target_vpath] = zsd_raw

    verify_zfx_closure(overlay)
    report = {
        "zfx_count": sum(1 for p in overlay if p.endswith(".zfx")),
        "txr_count": sum(1 for p in overlay if p.endswith(".txr")),
        "mod_count": sum(1 for p in overlay if p.endswith(".mod")),
        "zsd_count": sum(1 for p in overlay if p.endswith(".zsd")),
        "audio_levels": audio_levels,
        "beam_palettes": beam_palettes,
        "impact_palettes": impact_palettes,
        "total_bytes": sum(len(v) for v in overlay.values()),
    }
    return overlay, report


def verify_zfx_closure(overlay: dict[str, bytes]) -> None:
    """Assert every .zfx in overlay parses cleanly and has all textures & models present."""
    for zp, raw in sorted(overlay.items()):
        if not zp.endswith(".zfx"):
            continue
        tc = texture_carriers(raw)
        for row in tc["textures"]:
            if row["texture"] and row["texture"] not in overlay:
                raise ValueError(f"Generated {zp} missing texture {row['texture']}")
        for m in tc["models"]:
            if m["literal"]:
                mv = "mdrs/" + m["literal"].lower()
                if mv not in overlay:
                    raise ValueError(f"Generated {zp} missing model {mv}")
        for ref in codec.scan_resource_references(raw, ".zfx"):
            if ref not in overlay:
                raise ValueError(f"Scan ref in {zp} missing: {ref}")


def remap_stock_event_zfx(
    stock_zfx_vpath: str,
    color: str,
    action_name: str,
    baseline: Baseline,
    index: AssetIndex,
    overlay: dict[str, bytes],
    *, melee: bool = False,
) -> str:
    """Replace any 1st-gen stock .mod animation event ZFX with a cloned lossless SD2 variant."""
    low = stock_zfx_vpath.replace("\\", "/").lower()
    if "/sd2" in low:
        return low
    stem = Path(low).stem
    c_code = color[0]  # p/g/b/y/r/o
    act_low = action_name.lower()

    donor_raw = baseline.read(low)
    tc = texture_carriers(donor_raw)
    mod_stems = {Path("mdrs/" + r["literal"].lower()).stem for r in tc["models"] if r["literal"]}

    is_dust = stem in {"0028", "0080"} or act_low.startswith(("walk", "run", "land"))
    is_ring = stem in {"0108", "0155"}
    is_booster = (
        stem in {"0024", "0089", "0340"}
        or bool(mod_stems & {"1093", "0398", "1201"})
        or act_low.startswith(("boost", "jump"))
    ) and not is_ring and not is_dust
    is_saber_core = stem in {
        "0020", "0130", "0145", "0146", "0147", "0185", "0228", "0247",
        "0272", "0349", "0490", "1054", "1797", "2154", "2155",
    } or act_low == "global_script"
    is_muzzle = stem in {"0065", "0067", "0103", "0199"}
    if is_muzzle:
        is_dust = is_booster = False
    is_melee_slash = stem in {"0033", "0401"} or melee

    # A donor reused by a jump and a weapon must not serve whichever
    # texture was cached first. Scope the effect and every child resource.
    role = ("d" if is_dust else "b" if is_booster else "r" if is_ring else
            "s" if is_saber_core else "f" if is_muzzle else "m" if is_melee_slash else "a")
    suffix = role + c_code
    target_vpath = f"fxrs/sd2ev_{stem}_{suffix}.zfx"
    if target_vpath in overlay:
        return target_vpath

    tint = COLORS[color]
    dust_tint = (0.92, 0.90, 0.86)

    def _fit_leaf(prefix: str, tag: str, ei: int, max_len: int, ext: str) -> str:
        cand = f"{prefix}{stem}{tag}_{ei}{ext}"
        if len(cand) <= max_len:
            return cand
        cand = f"{prefix}{stem[:6]}{tag}{ei}{ext}"
        if len(cand) <= max_len:
            return cand
        short = f"{stem[:4]}{tag}{ei:x}{ext}"
        if len(short) > max_len:
            raise ValueError("Insufficient texture-name capacity for distinct effect roles")
        return short

    def _donor_uses_opaque_alpha(stock_tex_vpath: str | None) -> bool:
        if not stock_tex_vpath:
            return True
        try:
            png = _image_to_png(baseline.read(stock_tex_vpath), require_png=False)
            with Image.open(io.BytesIO(png)) as sim:
                a_min, _a_max = sim.convert("RGBA").getchannel("A").getextrema()
                return int(a_min) >= 245
        except Exception:
            return True

    def _emitter_txr_bytes(ei: int, stock_tex_vpath: str | None) -> bytes:
        opaque = _donor_uses_opaque_alpha(stock_tex_vpath)
        if is_dust:
            src = index.read(SD2_DDS_SOURCES["dust" if ei == 0 else "dust_cloud"])
            return _dds_to_lossless_png_txr(src, dust_tint, force_opaque_alpha=opaque, desaturate=True)
        if is_booster:
            if ei == 0:
                is_warm = color in ("pink", "red")
                src = index.read(SD2_DDS_SOURCES["boost_pink" if is_warm else "boost_blue"])
                desat = color not in ("blue", "pink", "red")
                return _build_centered_booster_txr(src, tint if desat else (1.0, 1.0, 1.0), desaturate=desat)
            if ei == 1:
                return _build_saber_core_txr(index.read(SD2_DDS_SOURCES["glow_soft"]), tint)
            src = index.read(SD2_DDS_SOURCES["flare_clean"])
            return _dds_to_lossless_png_txr(src, tint, force_opaque_alpha=opaque, desaturate=True)
        if is_ring:
            src = index.read(SD2_DDS_SOURCES["ring_wave" if ei == 0 else "ring_wave_b"])
            return _dds_to_lossless_png_txr(src, tint, force_opaque_alpha=opaque, desaturate=True)
        if is_saber_core:
            if ei == 0:
                return _build_saber_core_txr(index.read(SD2_DDS_SOURCES["glow_soft"]), tint)
            src = index.read(SD2_DDS_SOURCES["flare_clean"])
            return _dds_to_lossless_png_txr(src, tint, force_opaque_alpha=opaque, desaturate=True)
        if is_muzzle:
            src = index.read(SD2_DDS_SOURCES["flash_clean" if ei == 0 else "flare_clean"])
            warm = _particle_tints(index, r"Particles\ms\Zaku\MachineGun_Fire01.vpfx") if color == "orange" else ()
            flash = warm[min(ei, len(warm) - 1)] if warm else tint
            return _dds_to_lossless_png_txr(src, flash, force_opaque_alpha=opaque)
        if is_melee_slash:
            if ei == 0:
                return _dds_to_lossless_png_txr(
                    index.read(SD2_DDS_SOURCES["slash_wave"]), tint, force_opaque_alpha=opaque, desaturate=True,
                )
            if ei == 1:
                return _dds_to_lossless_png_txr(
                    index.read(SD2_DDS_SOURCES["slash_line"]), tint, force_opaque_alpha=opaque, desaturate=True,
                )
            if ei == 2:
                return _dds_to_lossless_png_txr(
                    index.read(SD2_DDS_SOURCES["beam_hit"]), tint, force_opaque_alpha=opaque,
                )
            return _dds_to_lossless_png_txr(
                index.read(SD2_DDS_SOURCES["flare_clean"]), tint, force_opaque_alpha=opaque,
            )
        src = index.read(SD2_DDS_SOURCES["glow_soft" if ei == 0 else ("flare_clean" if ei % 2 == 1 else "spark")])
        return _dds_to_lossless_png_txr(src, tint, force_opaque_alpha=opaque)

    txr_map: dict[int, str] = {}
    for row in tc["textures"]:
        if row["texture"] is None:
            continue
        ei = row["emitter"]
        t_leaf = _fit_leaf("s2e", suffix, ei, min(27, max(12, row["length"] - 1)), ".txr")
        t_vpath = f"txrs/{t_leaf}"
        if t_vpath not in overlay:
            overlay[t_vpath] = _emitter_txr_bytes(ei, row["texture"])
        txr_map[ei] = t_leaf

    model_map: dict[int, str] = {}
    slash_base = overlay.get("mdrs/sd2fx_slbase.mod")
    for row in tc["models"]:
        if not row["literal"]:
            continue
        ei = row["emitter"]
        orig_mod_vpath = "mdrs/" + row["literal"].lower()
        m_stem = Path(orig_mod_vpath).stem
        m_leaf = _fit_leaf("sd2m", f"{m_stem[:6]}{suffix}", ei, 27, ".mod")
        m_vpath = f"mdrs/{m_leaf}"
        if m_vpath not in overlay:
            orig_mod_bytes = baseline.read(orig_mod_vpath)
            mt_leaf = f"sd2mt{m_stem[:8]}{suffix}.txr"[:27]
            if not mt_leaf.endswith(".txr"):
                mt_leaf = mt_leaf[:23] + ".txr"
            mt_vpath = f"txrs/{mt_leaf}"
            if mt_vpath not in overlay:
                if is_booster or m_stem in {"1093", "0398", "1201"}:
                    is_warm = color in ("pink", "red")
                    bsrc = index.read(SD2_DDS_SOURCES["boost_pink" if is_warm else "boost_blue"])
                    desat = color not in ("blue", "pink", "red")
                    use_cone_alpha = False
                    try:
                        donor_cone = mod_format.parse(orig_mod_bytes)
                        cone_tex = next(
                            (mt.texture.replace("\\", "/").lower() for mt in donor_cone.materials if mt.texture),
                            None,
                        )
                        if cone_tex:
                            use_cone_alpha = not _donor_uses_opaque_alpha(cone_tex)
                    except Exception:
                        use_cone_alpha = False
                    overlay[mt_vpath] = _build_cone_booster_txr(
                        bsrc, tint if desat else (1.0, 1.0, 1.0), use_alpha=use_cone_alpha, desaturate=desat,
                    )
                else:
                    overlay[mt_vpath] = _dds_to_lossless_png_txr(
                        index.read(SD2_DDS_SOURCES["slash_wave"]), tint, force_opaque_alpha=True, desaturate=True,
                    )
            # Fit SD2 slash02.vmesh ONLY for melee slash carriers (NEVER booster cones!).
            fitted = None
            if (
                slash_base is not None
                and is_melee_slash
                and not is_booster
                and m_stem not in {"1093", "0398", "1201"}
            ):
                try:
                    orig_parsed = mod_format.parse(orig_mod_bytes)
                    mnodes = [n for n in orig_parsed.nodes if n.mesh is not None]
                    if len(mnodes) == 1 and len(mnodes[0].mesh.groups) == 1 and mnodes[0].vertex_format == mod_format.VF_POS_NORMAL_UV:
                        src_mod = _rebind_mesh_texture(slash_base, mt_vpath)
                        fitted, _ = fit_mesh(src_mod, orig_mod_bytes, slash=True)
                except Exception:
                    fitted = None
            overlay[m_vpath] = fitted if fitted is not None else _rebind_mesh_texture(orig_mod_bytes, mt_vpath)
        model_map[ei] = m_leaf

    rewritten = rewrite_zfx_carriers(donor_raw, txr_map, model_leaf=model_map or None)
    overlay[target_vpath] = rewritten
    return target_vpath


def pick_event_sound(
    action_name: str,
    binding: dict | None,
    overlay: dict[str, bytes],
    *,
    is_hover: bool = False,
    is_tread: bool = False,
    is_gn: bool = False,
) -> str | None:
    """Choose a movement cue or the fire sound of the actual weapon slot."""
    low = action_name.lower()
    if low.startswith("atk") and binding and binding.get("fire_sfx") and binding["fire_sfx"] in overlay:
        return binding["fire_sfx"]
    if low.startswith("change"):
        cand = "sdrs/sd2s_chg.zsd"
    elif low.startswith("swap"):
        cand = "sdrs/sd2s_draw1.zsd"
    elif "hurt_melee" in low or "hurt" in low:
        cand = "sdrs/sd2s_h_sb.zsd"
    elif "guard" in low:
        cand = "sdrs/sd2s_h_shd.zsd"
    elif any(k in low for k in ("knockdown", "down", "crash", "groggy", "dead")):
        cand = "sdrs/sd2s_down.zsd"
    elif low.startswith("run"):
        cand = "sdrs/sd2s_tread1.zsd" if is_tread else ("sdrs/sd2s_hover.zsd" if is_hover else "sdrs/sd2s_step1.zsd")
    elif low.startswith("boost") and low.endswith("_02"):
        cand = "sdrs/sd2s_bing.zsd"
    elif low.startswith("boost") and low.endswith("_03") or (low.startswith("jump") and low.endswith("_03")):
        cand = "sdrs/sd2s_land.zsd"
    elif "boost" in low or "jump" in low:
        cand = "sdrs/sd2s_gnbst.zsd" if is_gn else "sdrs/sd2s_bst1.zsd"
    elif "land" in low:
        cand = "sdrs/sd2s_land.zsd"
    else:
        return None
    return cand if cand in overlay else None


def _unit_theme_color(family_key: str, source_vpfx: list[str]) -> str:
    joined = " ".join(source_vpfx).lower()
    if "green" in joined or any(k in family_key for k in (
        "00", "dynames", "kyrios", "virtue", "nadleeh", "exia", "astraea", "0_gundam",
        "zaku", "tieren", "ginn", "grimoire",
    )):
        return "green"
    if any(k in family_key for k in ("char", "sinanju", "sazabi", "red", "aegis", "shining", "god", "kowloon")):
        return "red" if ("char" in family_key or "sinanju" in family_key or "sazabi" in family_key) else "yellow"
    if "blue" in joined or any(k in family_key for k in ("freedom", "wing", "bd", "blue_destiny", "g_self", "montero")):
        return "blue"
    if "yellow" in joined or any(k in family_key for k in ("guncannon", "guntank", "ball", "apsaras")):
        return "yellow"
    return "pink"


_ARCHETYPE_SOUND_TOKENS: dict[str, tuple[str, ...]] = {
    "melee_beam": ("beamsaber", "saber", "beamsword", "beamaxe", "brandish"),
    "melee_phys": ("tonfa", "punch", "kick", "fight", "god_0", "godfinger", "tackle"),
    "blade": ("sword", "brandish"),
    "shield": ("shieldatk",),
    "mega_beam": ("megaparticle", "mega_", "loofbeam", "apsaras_atk", "chargeshot", "fullburst", "beamrifle_pow"),
    "beam_rifle": ("beamrifle", "beamspray", "gnbeam", "beam.mp3", "001_beam", "002_beam"),
    "railgun": ("railgun", "linear"),
    "cannon": ("cannon", "mortar"),
    "launcher": ("grenade", "missile", "rocket", "launcher", "bazooka"),
    "machine_gun": ("machinegun", "machingun", "vulcan", "gatling", "headvulcan"),
}


def ballistic_class(name: str) -> str:
    """Resolve specific compound names before generic cannon terminology."""
    if any(k in name for k in ("火神", "机枪", "机炮", "机关加农", "指炮")):
        return "machine_gun"
    if any(k in name for k in ("磁轨", "线性")):
        return "railgun"
    if any(k in name for k in ("火箭", "榴弹", "导弹", "飞弹", "发射统", "铁拳")):
        return "launcher"
    if any(k in name for k in ("加农", "炮", "砲", "爆")):
        return "cannon"
    return "native"


_DEFAULT_AUDIO = {
    "melee_beam": ("saber", "h_sb"),
    "melee_phys": ("tonfa", "h_pun"),
    "blade": ("draw1", "h_swd"),
    "shield": ("draw1", "h_shd"),
    "machine_gun": ("mg", "h_mg"),
    "cannon": ("bz", "h_bz"),
    "launcher": ("bz", "h_bz"),
    "mega_beam": ("mega", "h_mgp"),
    "beam_rifle": ("beam", "h_br"),
}


def weapon_sound_class(name: str, range_type: int, hit_type: int) -> str:
    if "火神" in name:
        return "machine_gun"
    if "光束短剑" in name:
        return "melee_beam"
    if range_type == 1 and hit_type == 1:
        if any(k in name for k in ("光束", "GN剑", "等离子")):
            return "melee_beam"
        if "盾" in name:
            return "shield"
        if any(k in name for k in ("刀", "剑", "斧", "刃", "菊一文字", "破甲者")):
            return "blade"
        return "melee_phys"
    if hit_type == 3:
        return "mega_beam" if range_type >= 3 else "beam_rifle"
    return ballistic_class(name)


def matches_fire_sound(path: str, archetype: str) -> bool:
    name = path.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if name.startswith(("5", "9", "15")) or "hit" in name or "guard" in name:
        return False
    if archetype == "beam_rifle" and ("saber" in name or "pow" in name):
        return False
    if archetype == "blade" and "beamsword" in name:
        return False
    return any(tok in name for tok in _ARCHETYPE_SOUND_TOKENS.get(archetype, ()))


def _pick_unit_fire_sound(
    source_sounds: list[str] | None,
    archetype: str,
    fallback: str,
    *,
    index: AssetIndex | None = None,
    baseline: Baseline | None = None,
    overlay: dict[str, bytes] | None = None,
) -> str:
    for s in source_sounds or []:
        leaf = s.replace("/", "\\").rsplit("\\", 1)[-1].lower()
        if not matches_fire_sound(s, archetype):
            continue
        if index is not None and baseline is not None and overlay is not None:
            ported = ensure_sd2_sound(s, index, baseline, overlay)
            if ported:
                return ported
        elif leaf in _SOUND_BY_STEM:
            return _SOUND_BY_STEM[leaf]
    return fallback


def weapon_patch_targets(
    family_key: str,
    source_vpfx: list[str],
    stock_weapon_raw: bytes,
    source_sounds: list[str] | None = None,
    *,
    index: AssetIndex | None = None,
    baseline: Baseline | None = None,
    overlay: dict[str, bytes] | None = None,
) -> dict:
    """Choose lossless ported .zfx, 3D projectile .mod (@348), and .zsd bindings preserving weapon semantics."""
    wd = codec.decode_weapon(stock_weapon_raw)["client"]
    style = wd["AttackStyle"]
    rtype = wd["RangeType"]
    htype = wd["HitType"]
    wname = wd["WeaponName"]
    color = _unit_theme_color(family_key, source_vpfx)

    def _slot_str(off: int, maxlen: int) -> str:
        sub = stock_weapon_raw[off:off + maxlen]
        end = 0
        while end + 1 < len(sub) and (sub[end] != 0 or sub[end + 1] != 0):
            end += 2
        return sub[:end].decode("utf-16-le", "ignore").lower()

    has_164 = bool(_slot_str(164, 60))
    has_224 = bool(_slot_str(224, 60))
    has_348 = bool(_slot_str(348, 60))

    z164 = None
    z224 = None
    m348 = None

    if rtype == 1 and htype == 1:
        is_beam_melee = any(k in wname for k in ("军刀", "剑", "光束", "镰"))
        if has_224:
            z224 = f"fxrs/sd2fx_sl_{color}.zfx" if is_beam_melee else "fxrs/sd2fx_ml_std.zfx"
        if has_348:
            m348 = "mdrs/sd2pj_bld.mod"
        muzzle_fx = None
    elif htype == 3:
        if rtype >= 3:
            if has_164:
                z164 = f"fxrs/sd2fx_mgb_{color}.zfx"
            if has_224:
                ex_col = "pink" if color in ("red", "pink") else ("green" if color == "green" else ("blue" if color == "blue" else "orange"))
                z224 = f"fxrs/sd2fx_ex_{ex_col}.zfx"
        else:
            if has_164:
                z164 = f"fxrs/sd2fx_br_{color}.zfx"
            if has_224:
                z224 = f"fxrs/sd2fx_bh_{color}.zfx"
        if has_348:
            m348 = "mdrs/sd2pj_bld.mod" if any(k in wname for k in ("回旋", "短剑", "斧", "标枪")) else "mdrs/sd2pj_lin.mod"
        muzzle_fx = f"fxrs/sd2fx_mz_{color}.zfx"
    else:
        is_missile = any(k in wname for k in ("飞弹", "导弹"))
        is_heavy = is_missile or any(k in wname for k in ("火箭", "炮", "爆", "加农", "铁拳", "磁轨"))
        is_linear = any(k in wname for k in ("线性", "磁轨"))
        if is_heavy:
            if has_164:
                z164 = f"fxrs/sd2fx_br_{color}.zfx" if is_linear else "fxrs/sd2fx_bz_tr.zfx"
            if has_224:
                z224 = "fxrs/sd2fx_ex_orange.zfx"
            if has_348:
                if any(k in wname for k in ("回旋", "短剑", "斧")):
                    m348 = "mdrs/sd2pj_bld.mod"
                elif is_missile:
                    m348 = "mdrs/sd2pj_msl.mod"
                elif is_linear:
                    m348 = "mdrs/sd2pj_rail.mod"
                else:
                    m348 = "mdrs/sd2pj_shl.mod"
        else:
            if has_164:
                z164 = "fxrs/sd2fx_mg_tr.zfx"
            if has_224:
                z224 = "fxrs/sd2fx_mg_hit.zfx"
            if has_348:
                m348 = "mdrs/sd2pj_lin.mod"
        muzzle_fx = "fxrs/sd2fx_mz_gun.zfx"

    # Select sound independently of the stock projectile geometry.
    arch = weapon_sound_class(wname, rtype, htype)
    # A rail/linear gun and a machine gun have distinct native sounds.
    # Do not synthesize a substitute from another slot if there is no match.
    native_fire = wd["fire_sound"].replace("\\", "/").lower()
    native_hit = wd["hit_sound"].replace("\\", "/").lower()
    if arch in _DEFAULT_AUDIO:
        fire, hit = _DEFAULT_AUDIO[arch]
        default_fire, default_hit = f"sdrs/sd2s_{fire}.zsd", f"sdrs/sd2s_{hit}.zsd"
    else:
        default_fire, default_hit = native_fire, native_hit
    fire_sfx = _pick_unit_fire_sound(
        source_sounds, arch, default_fire, index=index, baseline=baseline, overlay=overlay,
    )
    s288 = default_hit
    if arch in _DEFAULT_AUDIO and index is not None and baseline is not None and overlay is not None:
        # Prefer an available impact variant from the source list for this
        # weapon class. A fire cue must never double as an impact.
        tokens = {
            "melee_beam": ("hit_beamsaber",),
            "melee_phys": ("hit_punch", "hit_tackle"),
            "blade": ("hit_sword",),
            "shield": ("hit_shieldatk",),
            "machine_gun": ("hit_railgun",),
            "launcher": ("hit_bazooka",),
            "cannon": ("hit_bazooka",),
            "beam_rifle": ("hit_beamrifle", "hit_beam.", "hit_beam02"),
            "mega_beam": ("hit_megaparticle", "hit_loopbeam"),
        }[arch]
        for path in source_sounds or []:
            if any(token in path.lower() for token in tokens):
                s288 = ensure_sd2_sound(path, index, baseline, overlay) or default_hit
                break

    return {
        "sound_class": arch,
        "event_color": "orange" if arch in ("launcher", "cannon", "machine_gun", "railgun") else color,
        "preserve_native_audio": arch not in _DEFAULT_AUDIO and fire_sfx == native_fire,
        "color": color,
        "z164": z164,
        "z224": z224,
        "s288": s288,
        "m348": m348,
        "s1465": fire_sfx,
        "muzzle_fx": muzzle_fx,
        "fire_sfx": fire_sfx,
        "weapon_name": wname,
        "style": style,
        "range_type": rtype,
        "hit_type": htype,
    }


def patch_weapon_effects(
    raw: bytes,
    new_weapon_id: int,
    bindings: dict,
) -> bytes:
    """Clone a stock 1871-byte weapon row and apply ported ZFX, 3D projectile MOD, and ZSD paths."""
    fields: dict[str, object] = {"WeaponNo": new_weapon_id}
    for key, fname in (
        ("z164", "bullet_effect"),
        ("z224", "hit_effect"),
        ("s288", "hit_sound"),
        ("m348", "projectile_model"),
        ("s1465", "fire_sound"),
    ):
        val = bindings.get(key)
        if val:
            fields[fname] = val
    return codec.patch_weapon(raw, fields)
