import io
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

import numpy as np

from sdne_export.audio_parity import (
    ACTIVE_WINDOW_FRAMES,
    PCM_FULL_SCALE,
    PEAK_LIMIT,
    SAMPLE_RATE,
    measure_zsd_level,
    normalize_zsd_level,
)


def make_wav(samples, *, channels=1, rate=SAMPLE_RATE, width=2):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        wav.writeframes(np.asarray(samples, dtype="<i2" if width == 2 else "u1").tobytes())
    return output.getvalue()


def read_pcm(raw):
    with wave.open(io.BytesIO(raw), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


class AudioParityTests(unittest.TestCase):
    def test_active_window_measures_a_burst_straddling_fixed_windows(self):
        samples = np.zeros(ACTIVE_WINDOW_FRAMES * 3, dtype=np.int16)
        start = ACTIVE_WINDOW_FRAMES // 2
        samples[start:start + ACTIVE_WINDOW_FRAMES] = 8192
        level = measure_zsd_level(make_wav(samples))
        self.assertAlmostEqual(level.active_rms_dbfs, 20 * math.log10(0.25))
        self.assertEqual(level.frames, len(samples))

    def test_short_clip_uses_its_own_length(self):
        level = measure_zsd_level(make_wav([4096, -4096]))
        self.assertAlmostEqual(level.peak_dbfs, level.active_rms_dbfs)

    def test_boost_preserves_timing_and_loudness_profile(self):
        samples = np.repeat([0, -500, 2000, 750, 0], ACTIVE_WINDOW_FRAMES)
        raw = make_wav(samples)
        reference = make_wav([6000, -6000] * (ACTIVE_WINDOW_FRAMES // 2))
        adjusted, receipt = normalize_zsd_level(raw, reference)
        self.assertAlmostEqual(receipt.applied_gain_db, 20 * math.log10(3))
        self.assertAlmostEqual(receipt.output.active_rms_dbfs, receipt.reference.active_rms_dbfs)
        self.assertFalse(receipt.peak_limited)
        np.testing.assert_array_equal(read_pcm(adjusted), samples * 3)
        repeated, repeat_receipt = normalize_zsd_level(adjusted, reference)
        self.assertEqual(repeated, adjusted)
        self.assertEqual(repeat_receipt.applied_gain_db, 0)

    def test_attenuates_loud_source_to_matching_reference(self):
        samples = np.array([16000, -16000, 8000, -8000])
        reference = make_wav(samples // 2)
        result, receipt = normalize_zsd_level(make_wav(samples), reference)
        self.assertAlmostEqual(receipt.applied_gain_db, 20 * math.log10(0.5))
        self.assertFalse(receipt.peak_limited)
        np.testing.assert_array_equal(read_pcm(result), samples // 2)

    def test_crest_factor_limits_gain_without_flattening_the_transient(self):
        samples = np.full(ACTIVE_WINDOW_FRAMES, 1024, dtype=np.int16)
        samples[12] = -16000
        raw = make_wav(samples)
        reference = make_wav(np.full(ACTIVE_WINDOW_FRAMES, 8000))
        result, receipt = normalize_zsd_level(raw, reference)
        self.assertTrue(receipt.peak_limited)
        self.assertEqual(read_pcm(result)[12], -PEAK_LIMIT)
        self.assertLess(receipt.output.active_rms_dbfs, receipt.reference.active_rms_dbfs)
        np.testing.assert_array_equal(read_pcm(result), np.rint(samples * (PEAK_LIMIT / 16000)))
        self.assertEqual(normalize_zsd_level(result, reference)[0], result)

    def test_negative_full_scale_uses_absolute_pcm_peak(self):
        raw = make_wav([-PCM_FULL_SCALE, 1000, 0, 0])
        self.assertEqual(measure_zsd_level(raw).peak_dbfs, 0.0)
        result, receipt = normalize_zsd_level(raw, raw)
        self.assertTrue(receipt.peak_limited)
        self.assertEqual(read_pcm(result)[0], -PEAK_LIMIT)

    def test_validates_malformed_and_silent_audio_on_both_inputs(self):
        good = make_wav([1000, -1000])
        bad_inputs = (
            (b"RIFF", "valid WAV"),
            (make_wav([1, -1], channels=2), "44.1 kHz mono PCM16"),
            (make_wav([1, -1], rate=48_000), "44.1 kHz mono PCM16"),
            (make_wav([1, 1], width=1), "44.1 kHz mono PCM16"),
            (make_wav([]), "empty or truncated"),
            (good[:-2], "empty or truncated"),
            (make_wav([0, 0]), "silent PCM"),
        )
        for bad, message in bad_inputs:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    measure_zsd_level(bad)
                with self.assertRaisesRegex(ValueError, f"Imported.*{message}"):
                    normalize_zsd_level(bad, good)
                with self.assertRaisesRegex(ValueError, f"Reference.*{message}"):
                    normalize_zsd_level(good, bad)


class SoundPortTests(unittest.TestCase):
    def test_matched_sound_uses_separate_level_reference_once(self):
        from sdne_export import particle_port

        source = r"Sound\ms\beam.mp3"
        target = "sdrs/sd2s_beam.zsd"
        format_ref = make_wav([2000, -2000])
        level_ref = make_wav([6000, -6000])
        decoded = make_wav([1000, -1000])
        index = SimpleNamespace(resolve={source: True}.get, read={source: decoded}.__getitem__)
        baseline = SimpleNamespace(read={
            "sdrs/0156.zsd": format_ref,
            "sdrs/0003.zsd": level_ref,
        }.__getitem__)
        overlay = {}
        with patch.object(particle_port, "_mp3_to_zsd", return_value=decoded) as convert:
            self.assertEqual(particle_port.ensure_sd2_sound(source, index, baseline, overlay, "ffmpeg"), target)
            adjusted = overlay[target]
            self.assertEqual(particle_port.ensure_sd2_sound(source, index, baseline, overlay, "ffmpeg"), target)
            self.assertIs(overlay[target], adjusted)
            convert.assert_called_once_with(decoded, format_ref, "ffmpeg")
        np.testing.assert_array_equal(read_pcm(adjusted), [6000, -6000])

    def test_unmatched_source_with_same_leaf_retains_its_level(self):
        from sdne_export import particle_port

        source = r"Sound\other\beam.mp3"
        decoded = make_wav([1000, -1000])
        index = SimpleNamespace(resolve={source: True}.get, read={source: decoded}.__getitem__)
        baseline = SimpleNamespace(read={"sdrs/0156.zsd": decoded}.__getitem__)
        overlay = {"sdrs/sd2s_beam.zsd": make_wav([6000, -6000])}
        with patch.object(particle_port, "_mp3_to_zsd", return_value=decoded):
            target = particle_port.ensure_sd2_sound(source, index, baseline, overlay, "ffmpeg")
        self.assertTrue(target.startswith("sdrs/sd2u_"))
        self.assertEqual(overlay[target], decoded)

    def test_conversion_receipt_reports_peak_limit_and_residual(self):
        from sdne_export import particle_port

        source = r"Sound\ms\character\901_booststart_01.mp3"
        target = "sdrs/sd2s_bst1.zsd"
        decoded = make_wav([25000] + [1024] * (ACTIVE_WINDOW_FRAMES - 1))
        level_ref = make_wav([12000] * ACTIVE_WINDOW_FRAMES)
        index = SimpleNamespace(read={source: decoded}.__getitem__)
        baseline = SimpleNamespace(read={
            "sdrs/0156.zsd": decoded,
            "sdrs/0064.zsd": level_ref,
        }.__getitem__)
        with patch.object(particle_port, "_mp3_to_zsd", return_value=decoded):
            raw, receipt = particle_port._convert_sd2_sound(source, target, index, baseline, "ffmpeg")
        self.assertTrue(receipt["peak_limited"])
        self.assertEqual(receipt["source_asset"], source)
        self.assertEqual(receipt["source"]["frames"], ACTIVE_WINDOW_FRAMES)
        self.assertEqual(receipt["level_reference"], "sdrs/0064.zsd")
        self.assertEqual(read_pcm(raw)[0], PEAK_LIMIT)
        self.assertLess(receipt["active_rms_residual_db"], 0.0)


if __name__ == "__main__":
    unittest.main()
