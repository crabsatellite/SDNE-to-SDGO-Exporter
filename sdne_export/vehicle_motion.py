"""Transfer matched native vehicle actions without guessing skill/segment numbers."""
from __future__ import annotations

import numpy as np

from owner.maps import ani_format as ani
from .retarget_1stgen import _quat_from_row_matrix


def joints(family: str, binds) -> dict[str, str]:
    """Physical motion pivots on each rig, in parent-first order."""
    names = {b.name for b in binds}
    if "Dummy Body" in names:
        return {"Dummy Body": "CORE 2", "Dummy Binder L01": "Binder_L",
                "Dummy Binder R01": "Binder_R"}
    if "Bone_CT" in names:
        return {"Bone_CT": "CORE-MOVE"}
    if "Bone_ApsarasII_COM" in names:
        return {"Bone_ApsarasII_COM": "apsarasu", "Bone_Head": "head", "Bone_Eye": "eye"}
    if "ball_k" in family:
        # The arms on this rig descend from its nominal feet, not the hands.
        return {"Bip001 Pelvis": "01", "Bone033": "cannon",
                "Bone001": "L01", "Bone007": "L02", "Bone014": "L03", "Bone015": "L05",
                "Bone042": "R01", "Bone043": "R02", "Bone044": "R03", "Bone046": "R05"}
    if "guntank" in family:
        result = {"Bip001 Pelvis": "BASE 2", "Bip001 Spine": "02", "Bip001 Head": "01",
                  "Bone005": "120mm_L01", "Bone016": "120mm_R01"}
        for side in ("L", "R"):
            for index, part in enumerate(("Clavicle", "UpperArm", "Forearm")):
                result[f"Bip001 {side} {part}"] = f"{side}0{index}"
        return result
    return {"Bip001 Pelvis": "CORE-MOVE"}


def _worlds(nodes, bones, frame):
    result = []
    for node in nodes:
        bone = bones.get(node.name)
        local = ani.evaluate_local(bone, frame) if bone is not None else node.local_tm
        m = np.asarray(local, dtype=float).reshape(4, 4)
        result.append(m if node.parent < 0 else m @ result[node.parent])
    return result


def _rotation(matrix):
    # Remove authored scale, including nonuniform rest scale.
    u, _, vt = np.linalg.svd(matrix[:3, :3])
    return u @ vt


class VehicleRig:
    """Transfer world rotations relative to the two idle poses, retaining the target geometry."""

    def __init__(self, family, stock, baseline, binds, idle):
        self.stock = stock
        self.binds = binds
        self.baseline = baseline
        ref = next(a for a in stock.animations if a.anim_file and a.name.lower().startswith("wait"))
        neutral = self.read(ref)
        native = _worlds(stock.nodes, {b.name: b for b in neutral.bones}, 0)
        base = ani.build_ani(binds, idle, num_frames=1, bones=[b.name for b in binds])
        self.local = {
            b.name: np.asarray(ani.evaluate_local(b, 0), dtype=float).reshape(4, 4) for b in base.bones
        }
        self.idle = []
        self.frozen = {}
        for b in binds:
            loc = self.local[b.name]
            self.idle.append(loc if b.parent < 0 else loc @ self.idle[b.parent])
            track = idle.get(b.name)
            if track:
                self.frozen[b.name] = ani.BoneTrack(**{
                    name: [(0.0, keys[0][1])] if keys else None
                    for name in ("translation", "rotation", "scale") for keys in [getattr(track, name)]
                })
        src = {n.name.casefold(): n.index for n in stock.nodes}
        targets = {b.name: i for i, b in enumerate(binds)}
        self.links = {}
        candidates = joints(family, binds)
        for target, original in candidates.items():
            if target in targets and original.casefold() in src:
                i, j = targets[target], src[original.casefold()]
                self.links[i] = (j, _rotation(self.idle[i]) @ _rotation(native[j]).T)
        root = next(iter(candidates))
        if targets.get(root) not in self.links:
            raise ValueError(f"No matching vehicle pivot for {family} ({root})")
        self.pivot = targets[root]
        self.center = native[self.links[self.pivot][0]][3, :3]
        self.mapping = {binds[i].name: stock.nodes[j].name for i, (j, _) in self.links.items()}

    def read(self, action):
        return ani.parse_ani(self.baseline.read(action.anim_file.replace("\\", "/").lower()))

    def transfer(self, clip):
        native = {b.name: b for b in clip.bones}
        rotations = {i: [] for i in self.links}
        positions = []
        for frame in range(clip.num_frames):
            current = _worlds(self.stock.nodes, native, frame)
            world = []
            t = frame / ani.FPS
            for i, b in enumerate(self.binds):
                parent = world[b.parent] if b.parent >= 0 else np.eye(4)
                mat = self.local[b.name] @ parent
                if i in self.links:
                    j, transform = self.links[i]
                    rot = transform @ _rotation(current[j])
                    q = _quat_from_row_matrix(rot @ _rotation(parent).T)
                    keys = rotations[i]
                    if keys and np.dot(q, keys[-1][1]) < 0:
                        q = tuple(-v for v in q)
                    keys.append((t, q))
                    mat[:3, :3] = rot
                    if i == self.pivot:
                        delta = current[j][3, :3] - self.center
                        target = self.idle[i][3, :3] + delta
                        pos = (target - parent[3, :3]) @ np.linalg.inv(parent[:3, :3])
                        positions.append((t, tuple(pos)))
                        mat[3, :3] = target
                world.append(mat)
        tracks = dict(self.frozen)
        for i, keys in rotations.items():
            name = self.binds[i].name
            pose = tracks.get(name, ani.BoneTrack())
            tracks[name] = ani.BoneTrack(rotation=keys, scale=pose.scale,
                                         translation=positions if i == self.pivot else pose.translation)
        return tracks
