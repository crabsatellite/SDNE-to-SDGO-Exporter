"""Synthetic regression tests. Run through python -B -m tests.smoke --framework ..."""
from __future__ import annotations

from types import SimpleNamespace
import struct
import unittest
from unittest.mock import patch

from owner.maps import ani_format as ani, mod_format as mod
from owner.units import model_audio_events as audio
from sdne_export import animation_events as source
from sdne_export import full_roster_compiler as compiler
from sdne_export import particle_port as sounds
from sdne_export import retarget_1stgen as stock
from sdne_export.model import Mesh, Submesh
from sdne_export.weapons import _filter_weapon_submeshes


def text(s):
    raw = s.encode()
    return struct.pack("<I", len(raw)) + raw


def transition(bank, times):
    lib = text(bank + ".anim")
    events = b"".join(struct.pack("<fB", t, 1) + text("tick") + b"\0" for t in times)
    return (
        struct.pack("<I4sBIB", 31, b"VTRA", 4, 1, 4) + lib + b"\1"
        + struct.pack("<IB", 1, 4) + lib + text("Victory_01")
        + struct.pack("<BII", 0, 0, len(times)) + events
    )


def binding(version=3):
    words = (4, 0) if version == 3 else (0, 1)
    return (
        struct.pack("<HI", version, 1) + text("Victory_01") + struct.pack("<I", 1)
        + text("Tick") + struct.pack("<I9I", 1, *words, *([0] * 7))
        + struct.pack("<IIii7f", 1, 2, 0, 0, *([0] * 7))
        + (b"\0" if version == 3 else b"") + text("Sound/test.mp3") + bytes(13)
    )


def index(files):
    return SimpleNamespace(resolve=lambda path: path if path in files else None, read=files.__getitem__)


def timeline(path, frames, length=40):
    return audio.ensure_action_sound_events(None, path, frames, length)


def plays(events):
    anim = mod.Animation(name="test", anim_file=r"anrs\test.ani", events=events, events_flag=1)
    model = mod.ModFile(animations=[anim])
    return audio.inspect_mod_sound_events(model).get("test", [])


class SourceClocks(unittest.TestCase):
    def test_selected_clock_all_occurrences_and_case(self):
        for version in (2, 3):
            files = {
                "a.vtransition": transition("a", [0.5, 0.25, 0.5, 1.0]),
                "b.vtransition": transition("b", [0.75]),
                "a.event": binding(version),
                "Sound/test.mp3": b"",
            }
            out = source.extract_unit_clip_sounds(
                index(files), "A.model", ["b.anim", "A.anim"], clip_sources={"Victory_01": "A.anim"},
            )
            self.assertEqual([t for t, name in out["victory_01"]], [0.25, 0.5, 1.0])

    def test_unresolved_clock_has_no_invented_timestamp(self):
        files = {"a.event": binding(), "Sound/test.mp3": b""}
        out = source.extract_unit_clip_sounds(index(files), "a.model", ["a.anim"])
        self.assertEqual(out["victory_01"], [(None, "Sound/test.mp3")])
        result = compiler._ensure_sd2_action_audio(
            None, "win", 40, {}, src_clip_name="Victory_01", clip_sound_map=out,
            index=index(files), baseline=object(), overlay={"sdrs/sd2s_ready.zsd": b""},
        )
        self.assertIsNone(result)

    def test_corrupt_or_unverified_input_stops_export(self):
        with self.assertRaisesRegex(ValueError, "Unsupported transition"):
            source.extract_unit_clip_sounds(index({"a.vtransition": bytes(30)}), "a.model", [])
        with self.assertRaises(FileNotFoundError):
            source.extract_unit_clip_sounds(index({"a.event": binding()}), "a.model", [])

    def test_wrong_library_does_not_supply_time(self):
        files = {"a.event": binding(), "a.vtransition": transition("b", [1]), "Sound/test.mp3": b""}
        out = source.extract_unit_clip_sounds(index(files), "a.model", ["a.anim"])
        self.assertIsNone(out["victory_01"][0][0])


class Presentation(unittest.TestCase):
    def test_explicit_win_and_safe_state_fallback(self):
        clips = dict.fromkeys(("GetUp_Back", "Skill_02", "Guard_01", "NewType_01", "Atk_12", "Idle_01"))
        roles = compiler._pick_state_clips_for_unit(clips)
        self.assertEqual(set(roles.values()), {"Idle_01"})
        clips.update(dict.fromkeys(("Victory_01", "Ready_01", "Pose_02", "Mission_Start")))
        self.assertEqual(compiler._pick_clip_for_action("win", clips), "Victory_01")
        self.assertEqual(compiler._pick_clip_for_action("choice_01", clips), "Ready_01")
        with self.assertRaises(ValueError):
            compiler._pick_state_clips_for_unit({"Skill_01": None})

    def test_reference_eligibility_and_priority(self):
        states = {"win": "Victory_01", "choice": "Idle_02"}
        with patch.object(compiler, "pick_stock_motion_for_action", return_value="own") as pick:
            self.assertIsNone(compiler._presentation_motion("win", states, 1, 2, True))
            self.assertIsNone(compiler._presentation_motion("choice_01", states, 1, 2, False))
            self.assertEqual(compiler._presentation_motion("choice_01", states, 1, 2, True), "own")
            pick.assert_called_once_with("choice_01", 1, 2, own_only=True)
        with patch.object(stock, "_canonical_0209_bundle", side_effect=AssertionError("generic donor")):
            self.assertIsNone(stock.pick_stock_motion_for_action("win", mod.ModFile(), object(), own_only=True))

    def test_synthetic_reference_motion_preserves_length_and_direction(self):
        src = [ani.SkeletonBone(name, -1) for name in ("Bipcore", "BipL11", "BipL13", "BipR11")]
        target = [ani.SkeletonBone("Bip01 " + name, -1) for name in
                  ("Pelvis", "L Thigh", "L Foot", "R Thigh", "Spine")]
        self.assertTrue(stock.sd2_supports_bipedal_retarget(target))
        ref = mod.ModFile(nodes=[mod.Node(name=bone.name, index=i, parent=-1)
                                 for i, bone in enumerate(src)])
        turns = [(0, (0., 0., 0., 1.)), (0.4, (0., 0.6, 0., 0.8))]
        original = ani.build_ani(src, {"Bipcore": ani.BoneTrack(rotation=turns)}, num_frames=40)
        tracks = stock.retarget_stock_ani_to_sd2(ref, original, target)
        baked = ani.build_ani(target, tracks, num_frames=original.num_frames)
        decoded = ani.parse_ani(ani.serialize_ani(baked))
        self.assertEqual(decoded.num_frames, 40)
        for frame in (0, 6, 12, 39):
            source_matrix = ani.evaluate_local(original.bone("Bipcore"), frame)
            actual = ani.evaluate_local(decoded.bone("Bip01 Pelvis"), frame)
            for a, b in zip(actual, source_matrix, strict=True):
                self.assertAlmostEqual(a, b, places=5)

    def test_ready_keeps_mechanical_track(self):
        mechanical = "sdrs/rig.zsd"
        orig = timeline(mechanical, [10, 24, 38])
        overlay = {"sdrs/sd2s_ready.zsd": b"", "sdrs/sd2s_draw1.zsd": b""}
        events = compiler._retarget_events(orig, "choice_01", 40, {}, stock_num_frames=40, overlay=overlay)
        events = compiler._ensure_sd2_action_audio(events, "choice_01", 40, {}, overlay=overlay)
        self.assertEqual(plays(events), [(i, mechanical) for i in (10, 24, 38)])

    def test_short_target_does_not_stack_plays(self):
        orig = timeline("sdrs/rig.zsd", [10, 24, 36, 38])
        out = compiler._retarget_events(orig, "choice_01", 10, {}, stock_num_frames=40, overlay={})
        frames = [f for f, path in plays(out)]
        self.assertEqual(frames, sorted(set(frames)))
        self.assertGreater(len(frames), 1)
        self.assertLessEqual(max(frames), 8)

    def test_final_model_guard_checks_ani_duration_and_mechanical_sound(self):
        def motion(n):
            return ani.serialize_ani(ani.AniFile(n, [ani.AniBone("root")]))

        def model(path, sound):
            action = mod.Animation(name="choice_01", anim_file=path, events=timeline(sound, [3, 12]), events_flag=1)
            return mod.parse(mod.serialize(mod.ModFile(animations=[action])))

        ref = model("anrs/ref.ani", "sdrs/mech.zsd")
        result = model("anrs/new.ani", "sdrs/mech.zsd")
        base = index({"anrs/ref.ani": motion(40)})
        packed = {"anrs/new.ani": motion(40)}
        report = compiler._check_presentation(ref, result, packed, base, {})
        self.assertEqual(report["room_audio"], [(3, "sdrs/mech.zsd"), (12, "sdrs/mech.zsd")])
        with self.assertRaisesRegex(ValueError, "duration"):
            compiler._check_presentation(ref, result, {"anrs/new.ani": motion(10)}, base, {})
        with self.assertRaisesRegex(ValueError, "sound cues"):
            compiler._check_presentation(ref, model("anrs/new.ani", "sdrs/ui.zsd"), packed, base, {})

    def test_missing_attack_prefers_own_reference_to_idle(self):
        clips = {"Idle_01": None}
        states = compiler._pick_state_clips_for_unit(clips)
        with patch.object(compiler, "pick_stock_motion_for_action", return_value="own"):
            self.assertEqual(compiler._action_source(
                "atk01_stay1", clips, states, {}, 1, 2, True,
            ), ("own", None))
        clips.update({"Skill_01_01": None, "Skill_01_02": None})
        self.assertEqual(compiler._action_source(
            "atk01_dash02", clips, states, {}, 1, 2, False,
        ), (None, "Skill_01_02"))

    def test_layered_victory_replaces_stock_and_preserves_commands(self):
        events = timeline("sdrs/old.zsd", [4, 11])
        control = struct.pack("<ii", -1, 15) + bytes(164)
        events.frames.append((17, [control]))
        mp = {"victory_01": [(0.4, "one"), (0.4, "two"), (0.8, "one"), (0.8, "one")]}
        with patch.object(compiler, "ensure_sd2_sound", side_effect=lambda name, *args: f"sdrs/{name}.zsd"):
            out = compiler._ensure_sd2_action_audio(
                events, "win", 40, {}, src_clip_name="Victory_01", clip_sound_map=mp,
                time_scale=0.5, index=object(), baseline=object(), overlay={},
            )
        self.assertEqual(plays(out), [(6, "sdrs/one.zsd"), (6, "sdrs/two.zsd"), (12, "sdrs/one.zsd")])
        self.assertEqual(dict(out.frames)[17], [control])
        self.assertEqual(len(dict(out.frames)[-1]), 2)
        self.assertEqual(plays(events), [(4, "sdrs/old.zsd"), (11, "sdrs/old.zsd")])


class WeaponAudio(unittest.TestCase):
    def test_native_railgun_does_not_acquire_machine_gun_sound(self):
        record = {"WeaponName": "磁轨炮", "RangeType": 2, "HitType": 2, "AttackStyle": 1,
                  "fire_sound": "sdrs/rail.zsd", "hit_sound": "sdrs/impact.zsd"}
        with patch.object(compiler.codec, "decode_weapon", return_value={"client": record}):
            binding = sounds.weapon_patch_targets("fixture", [], bytes(1871), ["Sound/machinegun.mp3"])
        self.assertEqual(binding["sound_class"], "railgun")
        self.assertTrue(binding["preserve_native_audio"])
        self.assertEqual((binding["s1465"], binding["s288"]), ("sdrs/rail.zsd", "sdrs/impact.zsd"))

    def test_specific_names_beat_generic_cannon(self):
        for name, kind in [("自动火神炮", "machine_gun"), ("磁轨炮", "railgun"), ("线性步枪", "railgun"),
                           ("榴弹发射器", "launcher"), ("加农炮", "cannon"), ("火箭炮", "launcher")]:
            self.assertEqual(sounds.weapon_sound_class(name, 2, 2), kind)
        self.assertEqual(sounds.weapon_sound_class("火神炮", 1, 1), "machine_gun")
        self.assertFalse(sounds.matches_fire_sound("beamrifle.mp3", "machine_gun"))
        self.assertFalse(sounds.matches_fire_sound("hit_beamsaber.mp3", "melee_beam"))
        self.assertEqual(sounds.weapon_sound_class("热能斧", 1, 1), "blade")
        self.assertTrue(sounds.matches_fire_sound("sword.mp3", "blade"))
        self.assertFalse(sounds.matches_fire_sound("punch.mp3", "blade"))
        self.assertFalse(sounds.matches_fire_sound("beamsword.mp3", "blade"))

    def test_shared_rifle_clip_keeps_burst_and_correct_slot(self):
        fire = "sdrs/burst.zsd"
        bindings = {3: {"sound_class": "machine_gun", "fire_sfx": fire}}
        overlay = {fire: b""}
        inherited = timeline("sdrs/ref.zsd", [2, 5, 8, 11, 14])
        ev = compiler._retarget_events(inherited, "atk03_stay", 26, bindings, overlay=overlay)
        for leaf in ("beamrifle", "machinegun"):
            with patch.object(compiler, "ensure_sd2_sound", return_value=fire):
                out = compiler._ensure_sd2_action_audio(
                    ev, "atk03_stay", 26, bindings,
                    src_clip_name="Shared", clip_sound_map={"shared": [(0.2, f"Sound/weapon/{leaf}.mp3")]},
                    index=object(), baseline=object(), overlay=overlay,
                )
            self.assertEqual(plays(out), [(i, fire) for i in (2, 5, 8, 11, 14)])

    def test_special_does_not_borrow_or_wrap_slot(self):
        slots = {1: {}, 2: {}, 3: {}, 4: {}}
        self.assertIsNone(compiler._attack_binding("atk0_stay01", slots))
        self.assertIs(compiler._attack_binding("atk04_jump", slots), slots[4])
        clips = dict.fromkeys(("Idle_01", "Skill_01", "Skill_02_01", "Skill_05"))
        self.assertEqual(compiler._pick_clip_for_action("atk0_stay02_1", clips), "Skill_02_01")
        self.assertEqual(compiler._pick_clip_for_action("atk0_stay05", clips), "Skill_05")

    def test_same_frame_different_sounds_round_trip(self):
        events = compiler._replace_audio(None, {"sdrs/a.zsd": {5, 10}, "sdrs/b.zsd": {5}})
        anim = mod.Animation(name="win", anim_file=r"anrs\pose.ani", events=events, events_flag=1)
        node = mod.Node(name="fixture", kind=mod.NODE_DUMMY, index=0, parent=-1,
                        local_tm=mod.IDENTITY, world_tm=mod.IDENTITY, offset_tm=mod.IDENTITY)
        model = mod.ModFile(nodes=[node], animations=[anim])
        restored = mod.parse(mod.serialize(model))
        mod.validate(restored)
        self.assertEqual(audio.inspect_mod_sound_events(restored)["win"], plays(events))


class EquipmentPresentation(unittest.TestCase):
    def test_physical_edge_support_is_kept_but_folded_geometry_is_not(self):
        names = ["tool/grip_stick", "tool/blade", "tool/blade_hold", "tool/folded"]
        mesh = Mesh([], None, None, (0, 1, 2) * 4,
                    [Submesh(i * 3, 3, 0, 3, i, None) for i in range(4)],
                    None, (), 0, [()] * 4, names)
        active = _filter_weapon_submeshes(mesh, "melee")
        self.assertEqual([s.material for s in active.submeshes], [0, 1, 2])
        self.assertEqual([s.material for s in _filter_weapon_submeshes(mesh, "stowed_saber").submeshes],
                         [0, 2, 3])

    def test_material_tint_preserves_hue_and_emission(self):
        colour = (0.4, 0.6, 0.3, 1.0)
        glow = (1., 0.85, 0.2, 1.)
        def mats(cls):
            return [cls(diffuse=colour, ambient=(.43, .43, .43, 1.)), cls(emissive=glow)]
        model = mod.ModFile(materials=mats(mod.Material), kudiz_materials=mats(mod.KudizMaterial))
        compiler._apply_cel_armor_lighting(model)
        for body, edge in (model.materials, model.kudiz_materials):
            self.assertEqual(body.diffuse, colour)
            self.assertAlmostEqual(body.ambient[1] / body.ambient[2], 2.)
            self.assertEqual(edge.emissive, glow)

    def test_extra_bank_matches_attachment_and_jump_keeps_attack(self):
        slot3 = {"range_type": 2, "sound_class": "launcher"}
        rec = struct.pack("<iif8i", -1, 6, 0., *([0] * 8)) + mod.encode_wstr("Launcher", 128)
        events = mod.FrameEvents(resources=[], frames=[(5, [rec])])
        anim = mod.Animation(name="atk05_stay", anim_file="test.ani", events=events, events_flag=1)
        unit = bytearray(4976)
        unit[0x902+400:0x902+600] = mod.encode_wstr("launcher", 200)
        bindings = compiler._bind_attack_variants(mod.ModFile(animations=[anim]), bytes(unit), {3: slot3})
        self.assertEqual(bindings[5]["source_slot"], 3)
        clips = dict.fromkeys(("Idle_01", "Jump_Up", "RangeAtk_01_Front"))
        self.assertEqual(compiler._pick_clip_for_action("atk05_jump", clips, bindings), "RangeAtk_01_Front")
        unit[0x902+200:0x902+400] = mod.encode_wstr("launcher", 200)
        self.assertNotIn(5, compiler._bind_attack_variants(
            mod.ModFile(animations=[anim]), bytes(unit), {2: {}, 3: slot3},
        ))

    def test_source_particle_channel_order(self):
        fields = {"lighting": {"modcolor_wire_u32": 0xFF8ACDFF}}
        layers = [{"dynamics": fields, "enabled": b} for b in (False, True)]
        with patch.object(sounds, "inspect_particle", return_value={"layers": layers}):
            self.assertEqual(sounds._particle_tints(None, "fixture.vpfx"), ((1., 205/255, 138/255),))

    def test_muzzle_removes_second_tint_only_on_the_known_layout(self):
        raw = bytearray(1800)
        layers = [{"offset": 4 + 600*i, "emitter_type": 1} for i in range(3)]
        for row, (r, g, b) in zip(layers, ((.8, .5, .3), (.6, .4, .2), (1., .7, .4)), strict=True):
            struct.pack_into("<6f", raw, row["offset"]+274, r, r, g, g, b, b)
        with patch.object(sounds, "texture_carriers", return_value={"version": 5, "textures": layers}):
            out = sounds._neutral_flash_multiplier(bytes(raw))
            for row in layers:
                self.assertEqual(len(set(struct.unpack_from("<6f", out, row["offset"]+274))), 1)
            struct.pack_into("<f", raw, 278, .1)
            with self.assertRaises(ValueError):
                sounds._neutral_flash_multiplier(bytes(raw))
