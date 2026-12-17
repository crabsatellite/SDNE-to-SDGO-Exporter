"""Measure and match imported 3D sound levels in the native PCM format."""
from __future__ import annotations

from dataclasses import dataclass
import io
import math
import wave

import numpy as np


SAMPLE_RATE = 44_100
PCM_FULL_SCALE = 32_768
ACTIVE_WINDOW_FRAMES = SAMPLE_RATE // 20  # 50 ms
PEAK_LIMIT_DBFS = -1.0
PEAK_LIMIT = math.floor(PCM_FULL_SCALE * 10 ** (PEAK_LIMIT_DBFS / 20))
GAIN_TOLERANCE_DB = 0.1


@dataclass(frozen=True)
class AudioLevel:
    frames: int
    peak_dbfs: float
    active_rms_dbfs: float  # Loudest 50 ms, or the whole clip when shorter


@dataclass(frozen=True)
class AudioAdjustment:
    source: AudioLevel
    reference: AudioLevel
    output: AudioLevel
    applied_gain_db: float
    peak_limited: bool


def _read_pcm(raw: bytes, label: str) -> np.ndarray:
    try:
        with wave.open(io.BytesIO(raw), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getcomptype()) != (
                1, 2, SAMPLE_RATE, "NONE",
            ):
                raise ValueError(f"{label} must be a 44.1 kHz mono PCM16 WAV")
            frames = wav.getnframes()
            pcm = wav.readframes(frames)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"{label} is not a valid WAV") from exc
    if frames == 0 or len(pcm) != frames * 2:
        raise ValueError(f"{label} contains empty or truncated PCM data")
    return np.frombuffer(pcm, dtype="<i2")


def _measure(samples: np.ndarray, label: str) -> AudioLevel:
    values = samples.astype(np.float64)
    peak = float(np.max(np.abs(values)))
    if peak == 0:
        raise ValueError(f"{label} contains silent PCM data")
    window = min(len(values), ACTIVE_WINDOW_FRAMES)
    squared_prefix = np.empty(len(values) + 1, dtype=np.float64)
    squared_prefix[0] = 0
    np.cumsum(values * values, out=squared_prefix[1:])
    max_energy = float(np.max(squared_prefix[window:] - squared_prefix[:-window]))
    return AudioLevel(
        frames=len(values),
        peak_dbfs=20 * math.log10(peak / PCM_FULL_SCALE),
        active_rms_dbfs=10 * math.log10(max_energy / (window * PCM_FULL_SCALE**2)),
    )


def measure_zsd_level(raw: bytes) -> AudioLevel:
    """Validate the PCM payload and measure its peak and loudest short window."""
    return _measure(_read_pcm(raw, "ZSD audio"), "ZSD audio")


def normalize_zsd_level(raw: bytes, reference_wav: bytes) -> tuple[bytes, AudioAdjustment]:
    """Match a corresponding stock cue with a constant gain and peak headroom.

    Match the active part of the cue so leading silence and decay do not bias
    the level. A peak-limited cue may remain quieter than the stock cue. The
    operation preserves sample count, timing and envelope, and applying it
    again with the same reference leaves the adjusted WAV intact.
    """
    samples = _read_pcm(raw, "Imported ZSD audio")
    source = _measure(samples, "Imported ZSD audio")
    reference = _measure(_read_pcm(reference_wav, "Reference ZSD audio"), "Reference ZSD audio")
    wanted_gain_db = reference.active_rms_dbfs - source.active_rms_dbfs
    headroom_gain_db = 20 * math.log10(PEAK_LIMIT / PCM_FULL_SCALE) - source.peak_dbfs
    gain_db = min(wanted_gain_db, headroom_gain_db)
    peak_limited = headroom_gain_db < wanted_gain_db
    if abs(gain_db) < GAIN_TOLERANCE_DB and headroom_gain_db >= 0:
        return raw, AudioAdjustment(source, reference, source, 0.0, peak_limited)

    adjusted = np.rint(samples.astype(np.float64) * 10 ** (gain_db / 20)).astype("<i2")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(adjusted.tobytes())
    written_level = _measure(adjusted, "Adjusted ZSD audio")
    return output.getvalue(), AudioAdjustment(source, reference, written_level, gain_db, peak_limited)
