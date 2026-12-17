"""Synthetic native gameplay, combo and presentation boundary checks."""
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from owner.maps import mod_format as mod
from sdne_export import combat_contract as bank
from sdne_export import full_roster_compiler as compiler


def weapon(labels, entry="atk01_dash03", chase="atk01_dash01"):
    raw = bytearray(1871)
    raw[106] = 1
    raw[0x264] = len(labels)
    struct.pack_into("<f", raw, 118, 1.25)
    for pos, name in [(0x19C, entry), (0x200, chase)] + [
        (0x265 + 100 * i, value) for i, value in enumerate(labels)
    ]:
        raw[pos:pos + 100] = mod.encode_wstr(name, 100)
    return raw


def event(code, param, slot=0):
    return struct.pack("<iif", slot, code, param).ljust(mod.ANIM_EVENT_SIZE, b"\0")


def model(events, path="anrs/reference.ani"):
    anim = mod.Animation(name="atk01_stay", anim_file=path, events=events, events_flag=1)
    return mod.ModFile(animations=[anim])


class WeaponBanks(unittest.TestCase):
    def test_uses_explicit_order_and_repeated_stages(self):
        names = ["atk01_stay01", "atk01_stay05", "atk01_stay05", "atk01_stay07"]
        data = bank.weapon_actions(weapon(names))
        self.assertEqual(data["combo"], names)
        self.assertEqual(data["entry"], ["atk01_dash03", "atk01_dash01"])
        self.assertEqual(data["attack_speed"], 1.25)

    def test_banks_belong_to_weapon_not_suffix(self):
        labels = ["atk05_stay03", "atk05_stay01"]
        data = bank.weapon_actions(weapon(labels, "atk05_dash01", "atk05_dash04"))
        slots = {2: {"native_actions": data}}
        self.assertIs(compiler._attack_binding("AtK05_run", slots), slots[2])
        self.assertIsNone(compiler._attack_binding("atk02_run", slots))
        self.assertIsNone(compiler._attack_binding("atk0_stay0", slots))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            bank.bind_banks({**slots, 1: slots[2]})

    def test_only_identity_and_presentation_can_change(self):
        original = weapon(["atk01_stay"])
        raw = bytearray(original)
        struct.pack_into("<I", raw, 0, 9)
        raw[164:224] = mod.encode_wstr("fxrs/test.zfx", 60)
        self.assertEqual(bank.verify_weapon(original, raw, 9)["combo"], ["atk01_stay"])
        for offset in [118, 284, 412, 612, 613, 1565]:
            modified = bytearray(raw)
            modified[offset] ^= 1
            with self.assertRaisesRegex(ValueError, "gameplay"):
                bank.verify_weapon(original, modified, 9)

    def test_rejects_broken_combo(self):
        for raw in (weapon(["", "atk01_stay02"]), weapon([])[:-1]):
            with self.assertRaises(ValueError):
                bank.weapon_actions(raw)

    def test_biped_missing_reference_never_splices_other_skills(self):
        with patch.object(compiler, "pick_stock_motion_for_action", return_value=None):
            with self.assertRaisesRegex(ValueError, "Partial reference"):
                compiler._action_source("atk01_stay02", {"Skill_01": 1}, {"wait": "Idle"}, {}, model(None), object(), True)


class FunnelTimeline(unittest.TestCase):
    def test_preserves_ordered_launcher_entries_and_rack(self):
        original = bytearray(4976)
        original[0x57E:0x6AA] = mod.encode_wstr("left;right", 300)
        original[0xE7A:0xF42] = mod.encode_wstr("left;right", 200)
        original[0xB5A:0xC22] = mod.encode_wstr("left", 200)
        raw = bytearray(1871)
        raw[106] = 6
        struct.pack_into("<H", raw, 124, 2)
        model = mod.ModFile(nodes=[mod.Node(name="right"), mod.Node(name="left")])
        unit = bytearray(4976)
        self.assertEqual(bank.restore_funnel_nodes(unit, original, model, {3: raw}), {3: ["left", "right"]})
        self.assertEqual(unit, original)
        with self.assertRaisesRegex(ValueError, "Missing funnel"):
            bank.restore_funnel_nodes(unit, original, mod.ModFile(), {3: raw})
        struct.pack_into("<H", raw, 124, 3)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            bank.restore_funnel_nodes(unit, original, model, {3: raw})

    def test_no_funnel_preserves_ordinary_setup(self):
        unit = bytearray(4976)
        self.assertEqual(bank.restore_funnel_nodes(unit, b" " * 4976, mod.ModFile(), {2: weapon([])}), {})
        self.assertFalse(any(unit))


class NativeTimeline(unittest.TestCase):
    def test_replacing_sound_preserves_dispatch_and_terminal_frames(self):
        events = mod.FrameEvents(
            resources=[(compiler.SOUND_TYPE, mod.encode_wstr("sdrs/old.zsd", mod.RESOURCE_PATH_SIZE))],
            frames=[(-1, [event(14, 0)]), (1, [event(17, 1.5)]),
                    (10, [event(11, 0), event(12, 1), event(12, 1)]),
                    (15, [event(12, 2)]), (16, [event(12, 3)])],
        )
        rewritten = compiler._replace_audio(events, {"sdrs/new.zsd": {10, 12}})
        result = compiler._retarget_events(rewritten, "atk01_stay", 16, {}, stock_num_frames=16)
        self.assertEqual(bank.gameplay_clock(events), bank.gameplay_clock(result))
        self.assertEqual(bank.describe_clock(result)["dispatch"], [[10, 1], [10, 1], [15, 2], [16, 3]])
        self.assertEqual(bank.describe_clock(result)["speed"], [[1, 1.5]])

    def test_long_motion_is_not_clamped_to_visual_end(self):
        events = mod.FrameEvents(resources=[], frames=[(i, [event(15, float(i))]) for i in range(0, 301, 10)])
        actual = compiler._retarget_events(events, "atk01_dash02_1", 31, {}, stock_num_frames=300)
        self.assertEqual(bank.gameplay_clock(actual), bank.gameplay_clock(events))
        self.assertEqual(len(actual.frames), 31)

    def test_keep_simultaneous_flash_on_two_different_emitters(self):
        effects = [event(6, 0, i) for i in (1, 2)]
        src = mod.FrameEvents(resources=[(compiler.ZFX_TYPE, mod.encode_wstr("zfxs/test.zfx", 64))],
                              frames=[(10, effects + [event(12, 1)])])
        dst = compiler._retarget_events(src, "atk03_stay", 16, {}, stock_num_frames=16)
        self.assertEqual(src.frames, dst.frames)

    def test_readback_rejects_lost_events_and_shortened_animation(self):
        source = mod.FrameEvents(resources=[], frames=[(10, [event(12, 1)])])
        ref = model(source)
        baseline = SimpleNamespace(read=lambda path: b"original")
        with self.assertRaisesRegex(ValueError, "event"):
            bank.verify_clocks(ref, model(None), {}, baseline, {})
        with patch.object(bank.ani_format, "parse_ani",
                          side_effect=lambda b: SimpleNamespace(num_frames=300 if b == b"original" else 31)):
            with self.assertRaisesRegex(ValueError, "duration"):
                bank.verify_clocks(ref, model(source, "converted"), {"converted": b"short"}, baseline, {})
            checked = bank.verify_clocks(ref, ref, {}, baseline, {})
            self.assertEqual(checked["atk01_stay"]["frames"], 300)
