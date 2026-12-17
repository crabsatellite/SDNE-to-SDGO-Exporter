"""Synthetic tests for slot separation and launch-frame muzzle geometry."""

import struct
import unittest
import math

import numpy as np

from owner.maps import ani_format as ani, mod_format as mod
from sdne_export import beam_binding as beam


def node(name, index, parent=-1, position=(0.0, 0.0, 0.0), *, at=None):
    rotation = (0.0, 0.0, 0.0, 1.0)
    local = ani.compose((1.0, 1.0, 1.0), rotation, position)
    world = ani.compose((1.0, 1.0, 1.0), rotation, at or position)
    return mod.Node(name, index=index, parent=parent, position=position, local_tm=local, world_tm=world)


def effect_record(name, *, command=6):
    return struct.pack("<ii", -1, command) + bytes(36) + mod.encode_wstr(name, 128)


def action(name, frame, *names):
    events = mod.FrameEvents(frames=[
        (-1, [effect_record("excluded")]),
        (0, [effect_record("booster_01")]),
        (frame, [effect_record(n) for n in names] + [effect_record("", command=12)]),
    ])
    return mod.Animation(name, "anrs/example.ani", events)


def mesh_node(name, index, parent, points, triangles):
    vertices = b"".join(struct.pack("<8f", *point, 0, 0, -1, 0, 0) for point in points)
    faces = b"".join(struct.pack("<3H", *triangle) for triangle in triangles)
    return mod.Node(name, index=index, parent=parent, kind=mod.NODE_MESH,
                    vertex_format=mod.VF_POS_NORMAL_UV,
                    mesh=mod.Mesh(vertex_count=len(points), vertex_data=vertices, index_data=faces))


def ports(index, parent):
    head_verts = [(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 3.0, 0.0)]
    head_faces = [(0, 1, 2)]
    # Match two independent circular front panels without a model-node name guess.
    for x in (-1.1, 1.1):
        start = len(head_verts)
        for z in (-1.3, -1.05):
            for j in range(12):
                angle = math.tau * j / 12
                head_verts.append((x + 0.19 * math.cos(angle), 1.3 + 0.19 * math.sin(angle), z))
        for j in range(12):
            k = (j + 1) % 12
            head_faces += [(start + j, start + k, start + j + 12),
                           (start + k, start + k + 12, start + j + 12)]
    return mesh_node("helmet geometry", index, parent, head_verts, head_faces)


class RangedBindingsTest(unittest.TestCase):
    def test_integrated_twin_emitters_remain_distinct_from_handheld_slot(self):
        model = mod.ModFile(nodes=[
            node("hand", 0),
            node("grip", 1, parent=0),
            node("physical rifle tip", 2, parent=1, position=(0.0, 0.0, -6.0)),
            node("rail right tip", 3, position=(2.0, 0.0, -2.0)),
            node("rail left tip", 4, position=(-2.0, 0.0, -2.0)),
        ])
        native = mod.ModFile(nodes=[
            node("native rifle", 0),
            node("bazooka_01", 1, position=(-3.0, 0.0, -2.0)),
            node("bazooka_02", 2, position=(3.0, 0.0, -2.0)),
            node("booster_01", 3),
        ], animations=[
            action("atk02_stay", 10, "native rifle"),
            action("atk03_stay", 20, "bazooka_02", "bazooka_01"),
        ])
        sockets = beam.bind_ranged_launch_sockets(
            model, native, {2: ["native rifle"], 3: []}, {2: 2, 3: 3},
            {2: "physical rifle tip"}, {3: ["rail right tip", "rail left tip"]},
        )
        self.assertEqual(sockets.unresolved, {})
        self.assertEqual(sockets.attachments, {2: ["native rifle"], 3: ["bazooka_01", "bazooka_02"]})
        self.assertEqual(sockets.aliases, {
            "native rifle": "physical rifle tip", "bazooka_01": "rail left tip", "bazooka_02": "rail right tip",
        })
        self.assertEqual([n.parent for n in model.nodes[-3:]], [2, 4, 3])

    def test_unresolved_built_in_launch_does_not_inherit_the_rifle(self):
        model = mod.ModFile(nodes=[node("physical rifle tip", 0)])
        native = mod.ModFile(nodes=[node("native rifle", 0), node("cannon", 1)], animations=[
            action("atk02_stay", 10, "native rifle"),
            action("atk03_stay", 20, "cannon"),
        ])
        sockets = beam.bind_ranged_launch_sockets(
            model, native, {}, {2: 2, 3: 3}, {2: "physical rifle tip"}, {},
        )
        self.assertEqual(sockets.attachments, {2: ["physical rifle tip"], 3: []})
        self.assertEqual(sockets.aliases, {"native rifle": "physical rifle tip"})
        self.assertIn(3, sockets.unresolved)

    def test_native_and_output_muzzle_clocks_ignore_booster_and_preload(self):
        native = action("atk02_jump", 10, "native rifle")
        translated = action("atk02_jump", 8, "native rifle")
        self.assertEqual(beam.launch_frame_pairs(translated, native, "Native Rifle"), [(8, 10)])
        self.assertEqual(beam.launch_frame_pairs(translated, native, "missing gun"), [])

    def test_body_muzzle_prefers_adjacent_locator_or_creates_exact_offset(self):
        model = mod.ModFile(nodes=[
            node("gun body L", 0, position=(1.0, 2.0, 3.0)),
            node("gun body R", 1, position=(-1.0, 2.0, 3.0)),
            node("existing tip", 2, parent=0, position=(0.0, 0.0, -2.9), at=(1.0, 2.0, 0.1)),
        ])
        targets = {
            "gun body L": {"index": 0, "position": (0.0, -10.0, 0.0), "quaternion_wire": (0, 0, 0, 1)},
            "gun body R": {"index": 1, "position": (0.0, -10.0, 0.0), "quaternion_wire": (0, 0, 0, 1)},
        }
        result = beam.body_muzzle_nodes(model, targets, 0.3)
        self.assertEqual(result, ["existing tip", "gun body R_fire_1"])
        self.assertEqual(model.nodes[-1].parent, 1)
        self.assertEqual(model.nodes[-1].position, (0.0, 0.0, -3.0))
        self.assertEqual(model.nodes[-1].world_tm[12:15], (-1.0, 2.0, 0.0))
        self.assertEqual(beam.body_muzzle_nodes(model, targets, 0.3), result)

    def test_mounted_mesh_and_muzzle_rotate_together_at_launch(self):
        hand = node("hand", 0, position=(2.0, 0.0, 0.0))
        model = mod.ModFile(nodes=[
            hand, node("gun grip", 1, parent=0, position=(0.0, 0.5, 0.0)),
            node("mounted tip", 2, parent=1, position=(0.0, 4.0, 0.0)),
        ])
        stock = mod.ModFile(nodes=[
            node("native grip", 0), node("native rifle", 1, parent=0, position=(0.0, 0.0, -8.0)),
        ])
        old = ani.AniFile(20, [ani.AniBone(hand.name, local_tm=hand.local_tm)])
        got, angles = beam.align_mounted_launch(model, old, "mounted tip", stock, ani.AniFile(20, []),
                                                "native rifle", [(10, 10)])
        self.assertEqual(angles, {10: 90.0})
        self.assertEqual(got.num_frames, old.num_frames)
        self.assertEqual(got.bones[0], old.bones[0])
        serialized = ani.parse_ani(ani.serialize_ani(got))
        grip_track = serialized.bone("gun grip")
        grip_at_launch = np.asarray(ani.evaluate_local(grip_track, 10)).reshape(4, 4)
        np.testing.assert_allclose(np.asarray([0.0, 4.0, 0.0]) @ grip_at_launch[:3, :3],
                                   [0.0, 0.0, -4.0], atol=1e-6)
        np.testing.assert_allclose(grip_at_launch[3, :3], model.nodes[1].position)
        np.testing.assert_allclose(ani.evaluate_local(grip_track, 3), model.nodes[1].local_tm)
        np.testing.assert_allclose(ani.evaluate_local(grip_track, 17), model.nodes[1].local_tm)

    def test_body_launch_nodes_do_not_include_loops_or_unresolved_weapon_bones(self):
        def text(name):
            data = name.encode()
            return struct.pack("<I", len(data)) + data

        def row(bone, name):
            return struct.pack("<Iii7fB", 0, 1, bone, *([0.0] * 7), 0) + text(name)

        clips = struct.pack("<HI", 3, 1) + text("Rail_Aim") + struct.pack("<I", 1) + text("fire")
        bindings = struct.pack("<I", 4) + b"".join(struct.pack("<9I", 0, index, *([0] * 7)) for index in range(4))
        data = clips + bindings + struct.pack("<I", 4) + b"".join((
            row(0, "Particles/rail_gun_fire01.xml"), row(1, "Particles/rail_gun_fire01.xml"),
            row(2, "Particles/rail_gun_fire_loop01.xml"), row(-1, "Particles/rail_gun_fire01.xml"),
        ))
        names = ["rail left", "rail right", "unrelated"]
        actual = beam.authored_body_launch_nodes(data, names, ("railgunfire",), action_clips=("Rail_Aim",))
        self.assertEqual(list(actual), ["rail left", "rail right"])
        self.assertEqual([target["index"] for target in actual.values()], [0, 1])
        self.assertEqual(actual["rail left"]["used_by"], [{"clip": "Rail_Aim", "event": "fire"}])
        self.assertEqual(beam.authored_body_launch_nodes(data, names, ("railgunfire",),
                                                        action_clips=("Unrelated",)), {})

    def test_head_mount_requires_two_distinct_physical_lips(self):
        head = node("Bip001 Head", 0)
        model = mod.ModFile(nodes=[head, ports(1, 0)])
        native = mod.ModFile(
            nodes=[node("Bip01 Head", 0), node("head machine gun_01", 1, parent=0, position=(-1.1, 1.4, -1.3)),
                   node("head machine gun_02", 2, parent=0, position=(1.1, 1.4, -1.3))],
            animations=[action("atk03_stay", 7, "head machine gun_01", "head machine gun_02")],
        )
        checked = beam.infer_builtin_muzzles(model, native, {3: ["head machine gun_01"]}, {3: 3}, set(),
                                             source_bone_names=[head.name], effect_data=None, scale=1)
        self.assertEqual(set(checked.slots[3]), {"head machine gun_01", "head machine gun_02"})
        bound = beam.bind_ranged_launch_sockets(model, native, {3: ["head machine gun_01"]}, {3: 3}, {}, checked.slots)
        self.assertEqual(bound.attachments[3], ["head machine gun_01"])
        self.assertEqual(set(bound.aliases), set(checked.slots[3]))
        self.assertLess(model.nodes[-2].world_tm[12], 0)
        self.assertGreater(model.nodes[-1].world_tm[12], 0)
        self.assertAlmostEqual(model.nodes[-1].world_tm[14], -1.3)

        empty = mod.ModFile(nodes=[head])
        absent = beam.infer_builtin_muzzles(empty, native, {3: ["head machine gun_01"]}, {3: 3}, set(),
                                            source_bone_names=[head.name], effect_data=None, scale=1)
        self.assertFalse(absent.slots)
        self.assertIn(3, absent.unresolved)
        self.assertEqual(len(empty.nodes), 1)

    def test_grenade_slot_does_not_inherit_head_flash_or_muzzle(self):
        model = mod.ModFile(nodes=[node("Bip001 Head", 0), ports(1, 0)])
        native = mod.ModFile(
            nodes=[node("Bip01 Head", 0), node("head machine gun_01", 1, parent=0, position=(-1.0, 1.3, -1.3)),
                   node("rifle carrier", 2), node("grenad", 3, parent=2, position=(0.0, 0.0, -1.1))],
            animations=[action("atk03_stay", 7, "head machine gun_01", "grenad")],
        )
        match = beam.infer_builtin_muzzles(model, native, {3: ["grenad"]}, {3: 3}, set(),
                                           source_bone_names=["Bip001 Head"], effect_data=None, scale=1)
        self.assertFalse(match.slots)
        self.assertIn(3, match.unresolved)
        self.assertEqual(len(model.nodes), 2)

    def test_two_model_authored_muzzles_on_one_cannon_carrier(self):
        model = mod.ModFile(nodes=[
            node("source cannon hinge", 0),
            node("Dummy_Point_01", 1, parent=0, position=(-1.0, 0.0, -6.0)),
            node("Dummy_Point_02", 2, parent=0, position=(1.0, 0.0, -6.0)),
            mesh_node("cannon casing", 3, 0,
                      [(-1.0, 0.2, -6.0), (1.0, 0.2, -6.0), (0.0, 0.2, -3.0)], [(0, 1, 2)]),
        ])
        stock = mod.ModFile(
            nodes=[node("cannon", 0), node("cannon_01", 1, parent=0, position=(-1.0, 0.0, -5.0)),
                   node("cannon_02", 2, parent=0, position=(1.0, 0.0, -5.0))],
            animations=[action("atk02_stay", 10, "cannon_01", "cannon_02")],
        )
        matches = beam.infer_builtin_muzzles(model, stock, {2: ["cannon_01"]}, {2: 2}, set(),
                                              source_bone_names=[n.name for n in model.nodes[:3]],
                                              effect_data=None, scale=1)
        self.assertEqual(matches.slots[2], {"cannon_01": "Dummy_Point_01", "cannon_02": "Dummy_Point_02"})
        bound = beam.bind_ranged_launch_sockets(model, stock, {2: ["cannon_01"]}, {2: 2}, {}, matches.slots)
        self.assertEqual(bound.attachments, {2: ["cannon_01"]})
        self.assertEqual(bound.aliases, matches.slots[2])
