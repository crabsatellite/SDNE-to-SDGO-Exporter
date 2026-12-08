"""Render textured RGBA 3D unit portraits and build validated SPR/TXR assets."""
from __future__ import annotations

import io
import math
import re
from PIL import Image
import numpy as np

from owner.maps import mod_format
from owner.units.assets import normalize_png, render_portrait, sprite_binary
from owner.units.presentation import _index_images


def _sample_textures(mod: mod_format.ModFile, resources: dict[str, bytes]) -> dict[int, tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]]:
    """Decode each material's texture into normalized float RGB + diffuse + emissive."""
    cache: dict[str, np.ndarray] = {}
    out: dict[int, tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]] = {}
    for slot, mat in enumerate(mod.materials):
        tex = mat.texture.replace("\\", "/").lower() if mat.texture else ""
        if tex and tex in resources:
            if tex not in cache:
                raw = resources[tex]
                payload = raw[12:] if raw.startswith(b"ZOATEX1\0") else raw
                with Image.open(io.BytesIO(payload)) as im:
                    cache[tex] = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            arr = cache[tex]
        else:
            arr = np.ones((2, 2, 3), dtype=np.float32)
        kmat = mod.kudiz_materials[slot] if slot < len(mod.kudiz_materials) else None
        diff = tuple(kmat.diffuse[:3]) if kmat else tuple(mat.diffuse[:3])
        emis = tuple(kmat.emissive[:3]) if kmat else tuple(mat.emissive[:3])
        if not any(diff) and not any(emis):
            diff = (0.75, 0.75, 0.75)
        out[slot] = (arr, diff, emis)
    return out


def render_mod_portrait_png(mod_bytes: bytes, resources: dict[str, bytes], size: int = 256) -> bytes:
    """Render a clean hero 3/4 bust/upper-body RGBA PNG directly from a compiled .mod."""
    mod = mod_format.parse(mod_bytes)
    mats = _sample_textures(mod, resources)

    # Collect world-space vertices, normals, UVs, indices per material
    # Rotate slightly (~26 deg yaw, ~8 deg pitch) for iconic 3/4 hangar framing.
    yaw = math.radians(26.0)
    pitch = math.radians(8.0)
    ry = np.array([
        [math.cos(yaw), 0.0, math.sin(yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(yaw), 0.0, math.cos(yaw)],
    ], dtype=np.float32)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(pitch), -math.sin(pitch)],
        [0.0, math.sin(pitch), math.cos(pitch)],
    ], dtype=np.float32)
    rot = rx @ ry
    light_dir = np.array([-0.42, 0.65, 0.63], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)

    tris_v = []
    tris_n = []
    tris_uv = []
    tris_m = []

    for node in mod.nodes:
        if node.mesh is None or re.search(r"_ol\d*$", node.name):
            continue
        verts = node.mesh.vertices(node.vertex_format)
        if not verts:
            continue
        arr = np.asarray(verts, dtype=np.float32)
        pos = arr[:, :3]
        nrm = arr[:, 3:6]
        uvs = arr[:, -2:]
        # Apply node world_tm
        wtm = np.asarray(node.world_tm, dtype=np.float32).reshape((4, 4))
        w_pos = pos @ wtm[:3, :3].T + wtm[:3, 3]
        w_nrm = nrm @ wtm[:3, :3].T
        norms = np.linalg.norm(w_nrm, axis=1, keepdims=True)
        norms[norms < 1e-6] = 1.0
        w_nrm = (w_nrm / norms) @ rot.T
        w_pos = w_pos @ rot.T

        faces = np.frombuffer(node.mesh.index_data, dtype=np.uint16).reshape((-1, 3)).astype(np.int32)
        for grp in node.mesh.groups:
            if grp.face_count <= 0:
                continue
            start = grp.start_index // 3
            end = start + grp.face_count
            tri_idx = faces[start:end]
            tris_v.append(w_pos[tri_idx])
            tris_n.append(w_nrm[tri_idx])
            tris_uv.append(uvs[tri_idx])
            tris_m.append(np.full(len(tri_idx), grp.material, dtype=np.int32))

    if not tris_v:
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    v = np.concatenate(tris_v, axis=0)      # (T, 3, 3)
    n = np.concatenate(tris_n, axis=0)      # (T, 3, 3)
    uv = np.concatenate(tris_uv, axis=0)    # (T, 3, 2)
    m = np.concatenate(tris_m, axis=0)      # (T,)

    # Frame full model with slight upper-body bias when tall
    vmin = v.reshape(-1, 3).min(axis=0)
    vmax = v.reshape(-1, 3).max(axis=0)
    ext = vmax - vmin
    if ext[1] > max(ext[0], ext[2]) * 1.15:
        # Frame upper ~82% for hero bust+legs silhouette while showing chest/head clearly
        vmin_y = vmin[1] + ext[1] * 0.14
        center_y = (vmin_y + vmax[1]) * 0.5
        span_y = (vmax[1] - vmin_y)
    else:
        center_y = (vmin[1] + vmax[1]) * 0.5
        span_y = ext[1]
    cx = (vmin[0] + vmax[0]) * 0.5
    span = max(float(ext[0]), float(span_y), 1e-3)
    scale = (size * 0.86) / span

    sx = (v[:, :, 0] - cx) * scale + size * 0.5
    sy = (center_y - v[:, :, 1]) * scale + size * 0.5
    sz = v[:, :, 2]

    # Screen-space bbox & area per triangle (rasterize at SSAA x1 for speed; smooth downscale if size>=256)
    xmin = np.clip(np.floor(sx.min(axis=1)).astype(np.int32), 0, size - 1)
    xmax = np.clip(np.ceil(sx.max(axis=1)).astype(np.int32), 0, size - 1)
    ymin = np.clip(np.floor(sy.min(axis=1)).astype(np.int32), 0, size - 1)
    ymax = np.clip(np.ceil(sy.max(axis=1)).astype(np.int32), 0, size - 1)

    zbuf = np.full((size, size), -1e9, dtype=np.float32)
    cbuf = np.zeros((size, size, 4), dtype=np.uint8)

    # Sort back-to-front coarse pass isn't needed with zbuf; iterate per triangle vectorized over bbox
    x0, x1, x2 = sx[:, 0], sx[:, 1], sx[:, 2]
    y0, y1, y2 = sy[:, 0], sy[:, 1], sy[:, 2]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)

    valid = np.abs(denom) > 1e-4
    for ti in np.nonzero(valid)[0]:
        bx0, bx1, by0, by1 = int(xmin[ti]), int(xmax[ti]), int(ymin[ti]), int(ymax[ti])
        if bx1 < bx0 or by1 < by0:
            continue
        gx = np.arange(bx0, bx1 + 1, dtype=np.float32) + 0.5
        gy = np.arange(by0, by1 + 1, dtype=np.float32) + 0.5
        px, py = np.meshgrid(gx, gy)
        inv_d = 1.0 / denom[ti]
        w0 = ((y1[ti] - y2[ti]) * (px - x2[ti]) + (x2[ti] - x1[ti]) * (py - y2[ti])) * inv_d
        w1 = ((y2[ti] - y0[ti]) * (px - x2[ti]) + (x0[ti] - x2[ti]) * (py - y2[ti])) * inv_d
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        pz = w0 * sz[ti, 0] + w1 * sz[ti, 1] + w2 * sz[ti, 2]
        sub_z = zbuf[by0:by1 + 1, bx0:bx1 + 1]
        hit = inside & (pz > sub_z)
        if not np.any(hit):
            continue

        # Shade hit pixels
        w0h, w1h, w2h = w0[hit], w1[hit], w2[hit]
        sub_z[hit] = pz[hit]

        nx = w0h * n[ti, 0, 0] + w1h * n[ti, 1, 0] + w2h * n[ti, 2, 0]
        ny = w0h * n[ti, 0, 1] + w1h * n[ti, 1, 1] + w2h * n[ti, 2, 1]
        nz = w0h * n[ti, 0, 2] + w1h * n[ti, 1, 2] + w2h * n[ti, 2, 2]
        nlen = np.sqrt(nx * nx + ny * ny + nz * nz)
        nlen = np.maximum(nlen, 1e-6)
        ndotl = np.maximum(0.0, (nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) / nlen)
        lit = 0.45 + 0.72 * ndotl

        uu = np.mod(w0h * uv[ti, 0, 0] + w1h * uv[ti, 1, 0] + w2h * uv[ti, 2, 0], 1.0)
        vv = np.mod(w0h * uv[ti, 0, 1] + w1h * uv[ti, 1, 1] + w2h * uv[ti, 2, 1], 1.0)

        tex_arr, diff, emis = mats.get(int(m[ti]), (np.ones((2, 2, 3), dtype=np.float32), (0.8, 0.8, 0.8), (0.0, 0.0, 0.0)))
        th, tw = tex_arr.shape[:2]
        tx = np.clip((uu * (tw - 1)).astype(np.int32), 0, tw - 1)
        ty = np.clip((vv * (th - 1)).astype(np.int32), 0, th - 1)
        albedo = tex_arr[ty, tx]

        r = np.clip((albedo[:, 0] * (diff[0] * lit) + emis[0]) * 255.0, 0.0, 255.0).astype(np.uint8)
        g = np.clip((albedo[:, 1] * (diff[1] * lit) + emis[1]) * 255.0, 0.0, 255.0).astype(np.uint8)
        b = np.clip((albedo[:, 2] * (diff[2] * lit) + emis[2]) * 255.0, 0.0, 255.0).astype(np.uint8)
        a = np.full(len(r), 255, dtype=np.uint8)

        sub_c = cbuf[by0:by1 + 1, bx0:bx1 + 1]
        sub_c[hit] = np.stack([r, g, b, a], axis=1)

    opaque = cbuf[..., 3] > 0
    padded = np.pad(opaque, 1, mode="constant", constant_values=False)
    neighbor_opaque = padded[:-2, 1:-1] | padded[2:, 1:-1] | padded[1:-1, :-2] | padded[1:-1, 2:]
    outline_px = (~opaque) & neighbor_opaque
    cbuf[outline_px] = np.array([18, 20, 26, 255], dtype=np.uint8)

    img = Image.fromarray(cbuf, mode="RGBA")
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return normalize_png(buf.getvalue())


def build_unit_portraits(
    short_prefix: str,
    mod_bytes: bytes,
    resources: dict[str, bytes],
) -> tuple[dict[str, bytes], dict[str, str]]:
    """Build shop/capsule/detail/index_owned/index_missing TXR+SPR files for one form."""
    primary_png = render_mod_portrait_png(mod_bytes, resources, size=256)
    with Image.open(io.BytesIO(primary_png)) as im:
        detail_im = im.convert("RGBa").resize((92, 92), Image.Resampling.LANCZOS).convert("RGBA")
        dbuf = io.BytesIO()
        detail_im.save(dbuf, format="PNG", optimize=False)
        detail_png = normalize_png(dbuf.getvalue())

    idx_imgs = _index_images({"unit_primary": primary_png})

    assets: dict[str, bytes] = {}
    sprites: dict[str, str] = {}

    def put(role: str, suffix: str, png_bytes: bytes, w: int, h: int) -> None:
        tex_path = f"txrs/{short_prefix}{suffix}.txr"
        spr_path = f"sprs/{short_prefix}{suffix}.spr"
        assets[tex_path] = png_bytes
        assets[spr_path] = sprite_binary(tex_path, w, h)
        # Validate immediately with the client's portrait decoder
        render_portrait(spr_path, lambda p: assets[p])
        sprites[role] = spr_path

    put("unit_primary", "p", primary_png, 256, 256)
    put("shop", "s", primary_png, 256, 256)
    put("capsule", "c", detail_png, 92, 92)
    put("detail", "d", detail_png, 92, 92)
    put("index_owned", "o", idx_imgs["index_owned"], 122, 122)
    put("index_missing", "g", idx_imgs["index_missing"], 122, 122)
    return assets, sprites
