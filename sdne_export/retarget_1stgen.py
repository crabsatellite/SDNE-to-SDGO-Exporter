"""World-space delta retargeting of 1st-gen SDGO bipedal animations onto SD2 Bip001 skeletons."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
import math

import numpy as np

from owner.maps import ani_format, mod_format
from owner.units.assets import Baseline


# Map SD2 Bip001 (and Bip01 fallback) bone names -> 1st-gen SDGO bipedal bone names.
SD2_TO_STOCK_BONE: dict[str, tuple[str, ...]] = {
    "Bip001 Pelvis": ("Bipcore",),
    "Bip001 Spine": ("Bip03A",),
    "Bip001 Spine1": ("Bip02", "Bip03A"),
    "Bip001 Neck": ("Bip01 Neck",),
    "Bip001 Head": ("Bip01 Head",),
    "Bip001 L Clavicle": ("BipL00",),
    "Bip001 L UpperArm": ("BipL01",),
    "Bip001 L Forearm": ("BipL02",),
    "Bip001 L Hand": ("BipL03",),
    "Bip001 R Clavicle": ("BipR00",),
    "Bip001 R UpperArm": ("BipR01",),
    "Bip001 R Forearm": ("BipR02",),
    "Bip001 R Hand": ("BipR03",),
    "Bip001 L Thigh": ("BipL11",),
    "Bip001 L Calf": ("BipL12",),
    "Bip001 L Foot": ("BipL13",),
    "Bip001 L Toe0": ("Bip01 L Toe0",),
    "Bip001 R Thigh": ("BipR11",),
    "Bip001 R Calf": ("BipR12",),
    "Bip001 R Foot": ("BipR13",),
    "Bip001 R Toe0": ("Bip01 R Toe0",),
    # Bip01 aliases
    "Bip01 Pelvis": ("Bipcore",),
    "Bip01 Spine": ("Bip03A",),
    "Bip01 Spine1": ("Bip02", "Bip03A"),
    "Bip01 Neck": ("Bip01 Neck",),
    "Bip01 Head": ("Bip01 Head",),
    "Bip01 L Clavicle": ("BipL00",),
    "Bip01 L UpperArm": ("BipL01",),
    "Bip01 L Forearm": ("BipL02",),
    "Bip01 L Hand": ("BipL03",),
    "Bip01 R Clavicle": ("BipR00",),
    "Bip01 R UpperArm": ("BipR01",),
    "Bip01 R Forearm": ("BipR02",),
    "Bip01 R Hand": ("BipR03",),
    "Bip01 L Thigh": ("BipL11",),
    "Bip01 L Calf": ("BipL12",),
    "Bip01 L Foot": ("BipL13",),
    "Bip01 L Toe0": ("Bip01 L Toe0",),
    "Bip01 R Thigh": ("BipR11",),
    "Bip01 R Calf": ("BipR12",),
    "Bip01 R Foot": ("BipR13",),
    "Bip01 R Toe0": ("Bip01 R Toe0",),
}

LOWER_BODY_BONES = frozenset({
    "Bip001 L Thigh", "Bip001 L Calf", "Bip001 L Foot", "Bip001 L Toe0",
    "Bip001 R Thigh", "Bip001 R Calf", "Bip001 R Foot", "Bip001 R Toe0",
    "Bip01 L Thigh", "Bip01 L Calf", "Bip01 L Foot", "Bip01 L Toe0",
    "Bip01 R Thigh", "Bip01 R Calf", "Bip01 R Foot", "Bip01 R Toe0",
})

_CANONICAL_REF_ANIS: dict[str, str] = {
    "run_forward": "anrs/0618.ani",
    "run_backward": "anrs/0619.ani",
    "run_left": "anrs/0620.ani",
    "run_right": "anrs/0621.ani",
    "boost_forward_01": "anrs/0644.ani",
    "boost_forward_02": "anrs/0645.ani",
    "boost_forward_03": "anrs/0646.ani",
    "boost_backward_01": "anrs/0647.ani",
    "boost_backward_02": "anrs/0648.ani",
    "boost_backward_03": "anrs/0649.ani",
    "boost_left_01": "anrs/0650.ani",
    "boost_left_02": "anrs/0651.ani",
    "boost_left_03": "anrs/0652.ani",
    "boost_right_01": "anrs/0653.ani",
    "boost_right_02": "anrs/0654.ani",
    "boost_right_03": "anrs/0655.ani",
    "jump_01": "anrs/0622.ani",
    "jump_02": "anrs/0623.ani",
    "jump_03": "anrs/0624.ani",
    "guard_01": "anrs/7315.ani",
    "guard_02": "anrs/7316.ani",
    "guard_03": "anrs/7317.ani",
    "swap01": "anrs/13855.ani",
    "swap": "anrs/13855.ani",
}


def _quat_from_row_matrix(r: np.ndarray) -> tuple[float, float, float, float]:
    """Extract (x, y, z, w) for D3D row-vector matrix r (ani_format.compose layout)."""
    u, _, vt = np.linalg.svd(r)
    ro = u @ vt
    if np.linalg.det(ro) < 0:
        ro[:, -1] *= -1.0
    m = ro.T
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return ani_format.quat_normalize((float(x), float(y), float(z), float(w)))


def _mat3_from_quat(q: tuple[float, float, float, float]) -> np.ndarray:
    return np.asarray(ani_format.compose((1.0, 1.0, 1.0), q, (0.0, 0.0, 0.0)), dtype=np.float64).reshape(4, 4)[:3, :3]


def _slerp(q0: tuple[float, float, float, float], q1: tuple[float, float, float, float], t: float) -> tuple[float, float, float, float]:
    a = np.asarray(ani_format.quat_normalize(q0), dtype=np.float64)
    b = np.asarray(ani_format.quat_normalize(q1), dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        res = a + t * (b - a)
        return ani_format.quat_normalize(tuple(float(v) for v in res))
    theta0 = math.acos(min(1.0, max(-1.0, dot)))
    theta = theta0 * t
    sin0 = math.sin(theta0)
    s0 = math.cos(theta) - dot * math.sin(theta) / sin0
    s1 = math.sin(theta) / sin0
    res = s0 * a + s1 * b
    return ani_format.quat_normalize(tuple(float(v) for v in res))


@lru_cache(maxsize=4)
def _canonical_0209_bundle(baseline_root: str) -> tuple[mod_format.ModFile, dict[str, ani_format.AniFile]]:
    base = Baseline(baseline_root)
    base._loose_roots = []
    ref_mod = mod_format.parse(base.read("mdrs/0209.mod"))
    anis: dict[str, ani_format.AniFile] = {}
    for k, vp in _CANONICAL_REF_ANIS.items():
        try:
            anis[k] = ani_format.parse_ani(base.read(vp))
        except Exception:
            pass
    for anim in ref_mod.animations:
        if anim.anim_file and anim.name.lower() not in anis:
            vp = anim.anim_file.replace("\\", "/").lower()
            try:
                anis[anim.name.lower()] = ani_format.parse_ani(base.read(vp))
            except Exception:
                pass
    return ref_mod, anis


def _stock_mod_is_upright_biped(mod_obj: mod_format.ModFile) -> bool:
    nodes = {n.name: n for n in mod_obj.nodes}
    req = {"Bipcore", "Bip03A", "BipL11", "BipL12", "BipL13", "BipR11", "BipR12"}
    if not req <= nodes.keys():
        return False
    p_l11 = np.asarray(nodes["BipL11"].world_tm, dtype=np.float64).reshape(4, 4)[3, :3]
    p_l12 = np.asarray(nodes["BipL12"].world_tm, dtype=np.float64).reshape(4, 4)[3, :3]
    return abs(float(p_l12[2] - p_l11[2])) < 0.85 and float(p_l11[1] - p_l12[1]) > 0.8


def pick_stock_motion_for_action(
    action_name: str,
    stock_mod: mod_format.ModFile,
    baseline: Baseline,
    *, own_only: bool = False,
) -> tuple[mod_format.ModFile, ani_format.AniFile] | None:
    """Select an eligible reference clip, optionally forbidding the shared donor."""
    low = action_name.lower()

    # Prefer the unit's own stock_mod animation for hit/down/knockdown/boost/run if its skeleton is canonical upright biped.
    if _stock_mod_is_upright_biped(stock_mod):
        sa = next((a for a in stock_mod.animations if a.anim_file and a.name.lower() == low), None)
        if sa is not None:
            vp = sa.anim_file.replace("\\", "/").lower()
            try:
                ao = ani_format.parse_ani(baseline.read(vp))
                bset = {b.name for b in ao.bones}
                if {"Bipcore", "BipL11", "BipR11"} <= bset:
                    return stock_mod, ao
            except Exception:
                pass

    if own_only:
        return None
    ref_0209, anis_0209 = _canonical_0209_bundle(str(baseline.root))
    if low in anis_0209:
        return ref_0209, anis_0209[low]
    if low.startswith("run"):
        if "left" in low:
            return ref_0209, anis_0209["run_left"]
        if "right" in low:
            return ref_0209, anis_0209["run_right"]
        if "back" in low:
            return ref_0209, anis_0209["run_backward"]
        return ref_0209, anis_0209["run_forward"]
    if low.startswith("boost"):
        suf = "_03" if low.endswith("_03") else ("_02" if low.endswith("_02") else "_01")
        if "back" in low:
            return ref_0209, anis_0209["boost_backward" + suf]
        if "left" in low:
            return ref_0209, anis_0209["boost_left" + suf]
        if "right" in low:
            return ref_0209, anis_0209["boost_right" + suf]
        return ref_0209, anis_0209["boost_forward" + suf]
    if "jump" in low:
        key = "jump_03" if (low.endswith("_03") or "down" in low) else ("jump_02" if low.endswith("_02") else "jump_01")
        return ref_0209, anis_0209[key]
    if "guard" in low:
        key = "guard_03" if low.endswith("_03") else ("guard_02" if low.endswith("_02") else "guard_01")
        return ref_0209, anis_0209[key]
    if low.startswith("swap"):
        return ref_0209, anis_0209["swap01"]
    for prefix in ("down", "groggy", "damage", "hit", "hurt", "knockdown", "getup", "standup", "dead"):
        if prefix in low:
            for k, ao in anis_0209.items():
                if prefix in k:
                    return ref_0209, ao
    return None


def sd2_supports_bipedal_retarget(binds: list[ani_format.SkeletonBone]) -> bool:
    names = {b.name for b in binds}
    if not names.intersection({"Bip001 L Foot", "Bip01 L Foot", "Bip001 L Calf", "Bip01 L Calf"}):
        return False
    return (
        {"Bip001 Pelvis", "Bip001 Spine", "Bip001 L Thigh", "Bip001 R Thigh"} <= names
        or {"Bip01 Pelvis", "Bip01 Spine", "Bip01 L Thigh", "Bip01 R Thigh"} <= names
    )


def retarget_stock_ani_to_sd2(
    ref_mod: mod_format.ModFile,
    stock_ani: ani_format.AniFile,
    sd2_binds: list[ani_format.SkeletonBone],
    *,
    wait_tracks: dict[str, ani_format.BoneTrack] | None = None,
) -> dict[str, ani_format.BoneTrack]:
    """Transfer `stock_ani` (authored on `ref_mod`) onto `sd2_binds` via world-space rotation deltas."""
    ref_by_name = {n.name: i for i, n in enumerate(ref_mod.nodes)}
    ani_by_name = {b.name: b for b in stock_ani.bones}
    nf = max(1, stock_ani.num_frames)
    dt = 1.0 / ani_format.FPS

    # Precompute reference bind world matrices (row-vector 4x4)
    ref_rest_worlds = [np.asarray(n.world_tm, dtype=np.float64).reshape(4, 4) for n in ref_mod.nodes]
    ref_rest_rots_inv = [m[:3, :3].T for m in ref_rest_worlds]
    ref_pelvis_idx = ref_by_name["Bipcore"]
    ref_l11_idx = ref_by_name["BipL11"]
    ref_l13_idx = ref_by_name["BipL13"]
    ref_pelvis_rest_pos = ref_rest_worlds[ref_pelvis_idx][3, :3].copy()
    ref_leg_len = max(1.0, float(ref_rest_worlds[ref_l11_idx][3, 1] - ref_rest_worlds[ref_l13_idx][3, 1]))

    # Precompute SD2 bind world matrices
    sd2_idx_by_name = {b.name: i for i, b in enumerate(sd2_binds)}
    sd2_bind_worlds: list[np.ndarray] = []
    for bi, b in enumerate(sd2_binds):
        loc = np.asarray(ani_format.compose(b.scale, b.rotation, b.translation), dtype=np.float64).reshape(4, 4)
        sd2_bind_worlds.append(loc if b.parent < 0 else loc @ sd2_bind_worlds[b.parent])

    pelvis_name = "Bip001 Pelvis" if "Bip001 Pelvis" in sd2_idx_by_name else "Bip01 Pelvis"
    l_thigh_name = "Bip001 L Thigh" if "Bip001 L Thigh" in sd2_idx_by_name else "Bip01 L Thigh"
    r_thigh_name = "Bip001 R Thigh" if "Bip001 R Thigh" in sd2_idx_by_name else "Bip01 R Thigh"
    l_foot_name = next(name for name in (
        "Bip001 L Foot", "Bip01 L Foot", "Bip001 L Calf", "Bip01 L Calf",
    ) if name in sd2_idx_by_name)
    pelvis_idx = sd2_idx_by_name[pelvis_name]
    sd2_leg_len = max(
        1.0,
        float(sd2_bind_worlds[sd2_idx_by_name[l_thigh_name]][3, 1] - sd2_bind_worlds[sd2_idx_by_name[l_foot_name]][3, 1]),
    )
    pos_scale = sd2_leg_len / ref_leg_len

    # Resolve stock bone index for each SD2 bone
    sd2_to_ref: dict[int, int] = {}
    for bi, b in enumerate(sd2_binds):
        cands = SD2_TO_STOCK_BONE.get(b.name)
        if not cands:
            continue
        for c in cands:
            if c in ref_by_name:
                sd2_to_ref[bi] = ref_by_name[c]
                break

    # Resolve closed-fist grip quaternions from idle wait_tracks frame 0 for Finger* bones
    finger_rots: dict[int, tuple[float, float, float, float]] = {}
    if wait_tracks:
        for bi, b in enumerate(sd2_binds):
            if "finger" in b.name.lower() and b.name in wait_tracks and wait_tracks[b.name].rotation:
                finger_rots[bi] = ani_format.quat_normalize(wait_tracks[b.name].rotation[0][1])

    # Resolve skirt bones to partially follow thigh pitch so legs never clip through skirts
    skirt_links: dict[int, int] = {}
    lt_bi = sd2_idx_by_name.get(l_thigh_name)
    rt_bi = sd2_idx_by_name.get(r_thigh_name)
    for bi, b in enumerate(sd2_binds):
        bl = b.name.lower()
        if "skirt" in bl:
            if "_r" in bl or "right" in bl:
                if rt_bi is not None:
                    skirt_links[bi] = rt_bi
            elif lt_bi is not None:
                skirt_links[bi] = lt_bi

    rot_keys: dict[int, list[tuple[float, tuple[float, float, float, float]]]] = {
        bi: [] for bi in range(len(sd2_binds)) if (bi in sd2_to_ref or bi in finger_rots or bi in skirt_links)
    }
    pelvis_trans_keys: list[tuple[float, tuple[float, float, float]]] = []
    prev_quat: dict[int, tuple[float, float, float, float]] = {}

    for fr in range(nf):
        t = fr * dt
        # Evaluate stock frame fr world matrices
        w_ref: list[np.ndarray] = []
        for nd in ref_mod.nodes:
            ab = ani_by_name.get(nd.name)
            loc = np.asarray(ani_format.evaluate_local(ab, fr), dtype=np.float64).reshape(4, 4) if ab is not None else np.asarray(nd.local_tm, dtype=np.float64).reshape(4, 4)
            w_ref.append(loc if nd.parent < 0 else loc @ w_ref[nd.parent])

        # Pelvis world translation delta transferred into SD2 pelvis parent local space
        ref_delta_pos = (w_ref[ref_pelvis_idx][3, :3] - ref_pelvis_rest_pos) * pos_scale
        # Keep pelvis translation bounded so limbs don't sink below floor
        ref_delta_pos[1] = max(-0.45 * sd2_leg_len, min(0.65 * sd2_leg_len, float(ref_delta_pos[1])))

        # Track achieved SD2 world transforms in parent-first order
        w_sd2_rot: list[np.ndarray] = []
        thigh_deltas: dict[int, np.ndarray] = {}

        for bi, b in enumerate(sd2_binds):
            p_world_rot = np.eye(3, dtype=np.float64) if b.parent < 0 else w_sd2_rot[b.parent]
            if bi in sd2_to_ref:
                si = sd2_to_ref[bi]
                omega = ref_rest_rots_inv[si] @ w_ref[si][:3, :3]
                if bi in (lt_bi, rt_bi):
                    thigh_deltas[bi] = omega
                target_world_rot = sd2_bind_worlds[bi][:3, :3] @ omega
                local_rot = target_world_rot @ p_world_rot.T
                q = _quat_from_row_matrix(local_rot)
                if bi in prev_quat and sum(a * c for a, c in zip(prev_quat[bi], q)) < 0.0:
                    q = tuple(-v for v in q)
                prev_quat[bi] = q
                rot_keys[bi].append((t, q))
                w_sd2_rot.append(_mat3_from_quat(q) @ p_world_rot)
            elif bi in finger_rots:
                q = finger_rots[bi]
                rot_keys[bi].append((t, q))
                w_sd2_rot.append(_mat3_from_quat(q) @ p_world_rot)
            elif bi in skirt_links and skirt_links[bi] in thigh_deltas:
                omega_th = thigh_deltas[skirt_links[bi]]
                q_delta = _quat_from_row_matrix(
                    sd2_bind_worlds[bi][:3, :3] @ omega_th @ sd2_bind_worlds[bi][:3, :3].T
                )
                # Blend skirt partially toward thigh motion (local space)
                q_half = _slerp((0.0, 0.0, 0.0, 1.0), q_delta, 0.42)
                local_rot = (_mat3_from_quat(q_half) @ sd2_bind_worlds[bi][:3, :3]) @ p_world_rot.T
                q = _quat_from_row_matrix(local_rot)
                if bi in prev_quat and sum(a * c for a, c in zip(prev_quat[bi], q)) < 0.0:
                    q = tuple(-v for v in q)
                prev_quat[bi] = q
                rot_keys[bi].append((t, q))
                w_sd2_rot.append(_mat3_from_quat(q) @ p_world_rot)
            else:
                local_bind_rot = _mat3_from_quat(b.rotation)
                w_sd2_rot.append(local_bind_rot @ p_world_rot)

            if bi == pelvis_idx:
                p_par_world_rot = np.eye(3, dtype=np.float64) if b.parent < 0 else w_sd2_rot[b.parent]
                target_pelvis_world = sd2_bind_worlds[bi][3, :3] + ref_delta_pos
                par_world_pos = np.zeros(3, dtype=np.float64) if b.parent < 0 else sd2_bind_worlds[b.parent][3, :3]
                local_t = (target_pelvis_world - par_world_pos) @ p_par_world_rot.T
                pelvis_trans_keys.append((t, (float(local_t[0]), float(local_t[1]), float(local_t[2]))))

    tracks: dict[str, ani_format.BoneTrack] = {}
    for bi, b in enumerate(sd2_binds):
        t_keys = pelvis_trans_keys if bi == pelvis_idx else None
        r_keys = rot_keys.get(bi)
        if t_keys is not None or r_keys is not None:
            tracks[b.name] = ani_format.BoneTrack(translation=t_keys, rotation=r_keys, scale=None)
        else:
            tracks[b.name] = ani_format.BoneTrack()
    return tracks


def splice_moving_fire_legs(
    upper_tracks: dict[str, ani_format.BoneTrack],
    leg_tracks: dict[str, ani_format.BoneTrack],
    leg_nf: int,
    sd2_binds: list[ani_format.SkeletonBone],
) -> tuple[dict[str, ani_format.BoneTrack], int]:
    """Splice 1st-gen directional walking leg tracks onto SD2 upper-body aiming tracks for moving fire."""
    target_nf = max(1, leg_nf)
    spliced: dict[str, ani_format.BoneTrack] = {}
    lower_set = set(LOWER_BODY_BONES) | {b.name for b in sd2_binds if "skirt" in b.name.lower()}
    dt = 1.0 / ani_format.FPS
    max_u_t = max(
        (r[-1][0] for tr in upper_tracks.values() for r in (tr.translation, tr.rotation) if r),
        default=0.0,
    )
    leg_dur = (target_nf - 1) * dt if target_nf > 1 else 0.0

    def _resample_track(tr: ani_format.BoneTrack) -> ani_format.BoneTrack:
        if max_u_t <= 1e-5 or leg_dur <= 1e-5:
            return tr
        ratio = leg_dur / max_u_t
        return ani_format.BoneTrack(
            translation=[(t * ratio, v) for t, v in tr.translation] if tr.translation else None,
            rotation=[(t * ratio, v) for t, v in tr.rotation] if tr.rotation else None,
            scale=None,
            interpolation=tr.interpolation,
        )

    for b in sd2_binds:
        bn = b.name
        if bn in lower_set and bn in leg_tracks:
            spliced[bn] = leg_tracks[bn]
        elif bn in upper_tracks:
            spliced[bn] = _resample_track(upper_tracks[bn])
        elif bn in leg_tracks:
            spliced[bn] = leg_tracks[bn]
        else:
            spliced[bn] = ani_format.BoneTrack()
    return spliced, target_nf
