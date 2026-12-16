"""Beat-aligned audio splicing, equal-power crossfading, mixing, and metrics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .schema import TrackMix


def ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected mono or stereo audio, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def fit_to_samples(audio: np.ndarray, target_samples: int) -> np.ndarray:
    arr = ensure_stereo_f32(audio)
    if target_samples <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if len(arr) == target_samples:
        return arr
    if len(arr) > target_samples:
        return np.ascontiguousarray(arr[:target_samples])
    out = np.zeros((target_samples, 2), dtype=np.float32)
    out[: len(arr)] = arr
    return out


def equal_power_crossfade(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Equal-power (cosine/sine) crossfade between two equal-length stereo arrays."""
    a = ensure_stereo_f32(a)
    b = ensure_stereo_f32(b)
    if len(a) != len(b):
        raise ValueError("Crossfade segments must have equal length")
    n = len(a)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    t = np.linspace(0.0, 0.5 * math.pi, num=n, dtype=np.float32)[:, None]
    return (a * np.cos(t) + b * np.sin(t)).astype(np.float32)


def splice_region(
    base_audio: np.ndarray,
    patch_audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    *,
    crossfade_samples: int = 0,
) -> np.ndarray:
    """Replace [start_sample, end_sample) inside base_audio with patch_audio.

    Samples strictly outside [start_sample, end_sample) remain bit-identical to base_audio.
    Crossfades (when > 0) occur inside the inner boundary edges of the patched region so
    pinned audio outside the edit window is never mutated.
    """
    base = ensure_stereo_f32(base_audio).copy()
    region_len = end_sample - start_sample
    if start_sample < 0 or end_sample <= start_sample or end_sample > len(base):
        raise ValueError(f"Invalid splice range [{start_sample}, {end_sample}) for base length {len(base)}")
    patch = fit_to_samples(patch_audio, region_len)
    xf = min(max(0, int(crossfade_samples)), region_len // 2)

    if xf > 0 and start_sample > 0:
        patch[:xf] = equal_power_crossfade(base[start_sample : start_sample + xf], patch[:xf])
    if xf > 0 and end_sample < len(base):
        patch[region_len - xf :] = equal_power_crossfade(
            patch[region_len - xf :], base[end_sample - xf : end_sample]
        )
    base[start_sample:end_sample] = patch
    return base


def apply_gain_pan(audio: np.ndarray, mix: TrackMix) -> np.ndarray:
    arr = ensure_stereo_f32(audio)
    gain = float(10.0 ** (mix.gain_db / 20.0))
    # Constant-power pan law: pan in [-1, 1] -> angle in [0, pi/2]
    angle = (mix.pan + 1.0) * 0.25 * math.pi
    left_gain = gain * math.cos(angle) * math.sqrt(2.0)
    right_gain = gain * math.sin(angle) * math.sqrt(2.0)
    out = np.empty_like(arr)
    out[:, 0] = arr[:, 0] * left_gain
    out[:, 1] = arr[:, 1] * right_gain
    return out


def compute_metrics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    arr = ensure_stereo_f32(audio)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    rms = float(np.sqrt(np.mean(arr * arr))) if len(arr) else 0.0
    peak_dbfs = round(20.0 * math.log10(peak), 2) if peak > 1e-12 else -120.0
    rms_dbfs = round(20.0 * math.log10(rms), 2) if rms > 1e-12 else -120.0
    return {
        "samples": int(len(arr)),
        "duration_sec": round(len(arr) / sample_rate, 4),
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipped": bool(peak >= 0.9999),
    }


def bounce_tracks(
    tracks_audio: list[tuple[np.ndarray, TrackMix]],
    total_samples: int,
    *,
    ceiling_db: float | None = -0.3,
) -> np.ndarray:
    """Sum active tracks with solo/mute, gain, pan, and optional peak ceiling limiting."""
    mix_buf = np.zeros((total_samples, 2), dtype=np.float32)
    any_solo = any(mix.solo for _, mix in tracks_audio)
    for audio, mix in tracks_audio:
        if mix.mute or (any_solo and not mix.solo):
            continue
        fitted = fit_to_samples(audio, total_samples)
        mix_buf += apply_gain_pan(fitted, mix)
    if ceiling_db is not None and len(mix_buf):
        peak = float(np.max(np.abs(mix_buf)))
        ceiling = 10.0 ** (ceiling_db / 20.0)
        if peak > ceiling:
            mix_buf *= ceiling / peak
    return np.clip(mix_buf, -1.0, 1.0).astype(np.float32)
