"""Synthetic mechanical rigs and effect reuse across action types."""
import io
import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from owner.maps import ani_format as ani, mod_format as mod
from owner.units.assets import _image_to_png
from sdne_export import particle_port as fx
from sdne_export.beam_binding import RangedSockets, reference_launch_sockets
from sdne_export.vehicle_motion import VehicleRig


def bone(name, parent=-1, xyz=(0., 0., 0.)):
    return ani.SkeletonBone(name, parent, (1., 1., 1.), (0., 0., 0., 1.), xyz)


def node(name, index=0, parent=-1, xyz=(0., 0., 0.)):
    local = ani.compose((1., 1., 1.), (0., 0., 0., 1.), xyz)
    return mod.Node(name=name, index=index, parent=parent, local_tm=local, world_tm=local)


class VehicleTests(unittest.TestCase):
    def test_pivot_relative_to_idle_and_unmapped_parts_kept(self):
        rig = [bone("CORE-MOVE")]
        baseline = SimpleNamespace(read=lambda path: ani.serialize_ani(ani.build_ani(rig, {}, num_frames=2, bones=["CORE-MOVE"])))
        action = mod.Animation(name="wait_01", anim_file="anrs/still.ani")
        ref = mod.ModFile(nodes=[node("CORE-MOVE")], animations=[action])
        target = [bone("Bip001 Pelvis", xyz=(0., 2., 0.)), bone("wing", 0)]
        idle = {"wing": ani.BoneTrack(translation=[(0., (0., 0., 1.)), (.5, (0., 0., 4.))])}
        adapter = VehicleRig("aircraft", ref, baseline, target, idle)
        native = ani.build_ani(rig, {"CORE-MOVE": ani.BoneTrack(translation=[
            (0., (0., 0., 0.)), (1. / ani.FPS, (0., 1., 0.))])}, num_frames=2)
        tracks = adapter.transfer(native)
        np.testing.assert_allclose(tracks["Bip001 Pelvis"].translation[-1][1], (0., 3., 0.), atol=.001)
        self.assertEqual(tracks["wing"].translation, [(0., (0., 0., 1.))])
        with self.assertRaisesRegex(ValueError, "vehicle pivot"):
            VehicleRig("aircraft", ref, baseline, [bone("unknown")], {})

    def test_split_root_and_twinned_native_origins(self):
        stock = mod.ModFile(nodes=[node("CORE-MOVE"),
            node("left", 1, 0, (-1., 0., -1.)), node("right", 2, 0, (1., 0., -1.))])
        target = mod.ModFile(nodes=[node("Bipcore")])
        sockets = RangedSockets({1: []}, {}, {1: "missing"})
        names = {1: ["left", "right"]}
        bounds = reference_launch_sockets(target, stock, names, names, sockets, {"Bip001 Pelvis": "CORE-MOVE"})
        self.assertEqual(sockets.unresolved, {})
        self.assertEqual(sockets.attachments, names)
        self.assertNotEqual(target.nodes[1].position, target.nodes[2].position)
        self.assertEqual(bounds[1]["left"]["target_joint"], "Bipcore")

    def test_unknown_origin_never_borrows_another_weapon(self):
        sockets = RangedSockets({2: ["verified"]}, {}, {3: "missing"})
        names = {3: ["unknown"]}
        reference_launch_sockets(mod.ModFile(), mod.ModFile(), names, names, sockets, {})
        self.assertEqual(sockets.unresolved, {3: "missing"})
        self.assertNotIn(3, sockets.attachments)


class ReusedEffects(unittest.TestCase):
    def test_jump_fire_is_not_boost_and_melee_is_bank_specific(self):
        deps = SimpleNamespace(read=lambda path: b"donor")
        def emit(order):
            result = {}
            cache = {}
            for action, melee in order:
                result[action] = fx.remap_stock_event_zfx(
                    "fxrs/0048.zfx", "green", action, deps, deps, cache, melee=melee)
            return result
        cases = [("jump_03", False), ("atk01_jump", False), ("atk01_stay", False), ("atk05_stay", True)]
        with patch.object(fx, "texture_carriers", return_value={"models": [], "textures": []}), \
             patch.object(fx, "rewrite_zfx_carriers", return_value=b"result"):
            paths = emit(cases)
            self.assertEqual(paths, emit(reversed(cases)))
            self.assertNotEqual(paths["jump_03"], paths["atk01_jump"])
            self.assertEqual(paths["atk01_stay"], paths["atk01_jump"])
            self.assertNotEqual(paths["atk01_stay"], paths["atk05_stay"])

    def test_beam_does_not_inherit_a_second_tint(self):
        texture = {"emitter_type": 1, "offset": 117}
        raw = bytearray(440)
        pos = 117 - 4 + 278
        struct.pack_into("<6f", raw, pos, .75, 1., .36, .48, .65, .9)
        with patch.object(fx, "texture_carriers", return_value={"version": 5, "textures": [texture]}):
            converted = fx._neutral_beam_multiplier(bytes(raw), "fxrs/0044.zfx")
            with self.assertRaisesRegex(ValueError, "layout"):
                fx._neutral_beam_multiplier(bytes(raw), "fxrs/0199.zfx")
        self.assertEqual(struct.unpack_from("<6f", converted, pos), (.75, 1.) * 3)
        self.assertEqual(converted[:pos], raw[:pos])
        self.assertEqual(converted[pos+24:], raw[pos+24:])

    def test_transparent_edge_of_ribbon(self):
        source = Image.new("RGBA", (16, 16), (0, 0, 0, 255))
        source.putpixel((8, 8), (255, 255, 255, 255))
        out = io.BytesIO()
        source.save(out, format="PNG")
        txr = fx._dds_to_lossless_png_txr(out.getvalue(), (1., .4, .2), luminance_alpha=True)
        with Image.open(io.BytesIO(_image_to_png(txr, require_png=False))) as img:
            self.assertEqual(img.getpixel((0, 0))[3], 0)
            self.assertEqual(img.getpixel((8, 8))[3], 255)
