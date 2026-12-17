"""Beat-aligned audio splicing, equal-power crossfading, beat-warping, mixing, and metrics."""
from __future__ import annotations

import math
import shutil
import subprocess
from typing import Any

import numpy as np

from .schema import TrackMix

try:
    import pyrubberband as _pyrb  # type: ignore
except ImportError:
    _pyrb = None

_FFMPEG_HAS_RUBBERBAND: bool | None = None


def _ffmpeg_supports_rubberband() -> bool:
    global _FFMPEG_HAS_RUBBERBAND
    if _FFMPEG_HAS_RUBBERBAND is not None:
        return _FFMPEG_HAS_RUBBERBAND
    if not shutil.which("ffmpeg"):
        _FFMPEG_HAS_RUBBERBAND = False
        return False
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    _FFMPEG_HAS_RUBBERBAND = proc.returncode == 0 and " rubberband " in proc.stdout
    return _FFMPEG_HAS_RUBBERBAND


def _atempo_filter_chain(rate: float) -> str:
    """Decompose any positive tempo ratio into chained ffmpeg atempo filters in [0.5, 2.0]."""
    factors: list[float] = []
    remaining = float(rate)
    while remaining > 2.0:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5:
        factors.append(0.5)
        remaining /= 0.5
    factors.append(remaining)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def _stretch_linear(arr: np.ndarray, target_samples: int) -> np.ndarray:
    if len(arr) == 0 or target_samples <= 0:
        return np.zeros((max(0, target_samples), 2), dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_samples, endpoint=False)
    out = np.empty((target_samples, 2), dtype=np.float32)
    for ch in range(2):
        out[:, ch] = np.interp(x_new, x_old, arr[:, ch]).astype(np.float32)
    return out


def _stretch_ffmpeg(arr: np.ndarray, sample_rate: int, filter_expr: str) -> np.ndarray:
    raw_in = np.ascontiguousarray(arr, dtype="<f4").tobytes()
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "f32le",
        "-ar",
        str(sample_rate),
        "-ac",
        "2",
        "-i",
        "pipe:0",
        "-af",
        filter_expr,
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(sample_rate),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=raw_in, capture_output=True, check=True)
    if not proc.stdout:
        return np.zeros((0, 2), dtype=np.float32)
    out = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy()
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def time_stretch(
    audio: np.ndarray,
    sample_rate: int,
    rate: float,
    *,
    backend: str = "auto",
) -> np.ndarray:
    """Pitch-preserving time stretch where `rate > 1.0` speeds up (shortens) audio.

    Backends: 'auto' (pyrubberband -> ffmpeg rubberband -> ffmpeg atempo -> linear),
    'pyrubberband', 'ffmpeg_rubberband', 'ffmpeg_atempo', 'linear'.
    """
    if rate <= 0 or not math.isfinite(rate):
        raise ValueError(f"time_stretch rate must be finite and > 0, got {rate}")
    arr = ensure_stereo_f32(audio)
    if len(arr) == 0:
        return arr
    target_samples = max(1, int(round(len(arr) / rate)))
    if abs(rate - 1.0) < 1e-4 or target_samples == len(arr):
        return arr

    chosen = backend
    if chosen == "auto":
        if _pyrb is not None:
            chosen = "pyrubberband"
        elif _ffmpeg_supports_rubberband():
            chosen = "ffmpeg_rubberband"
        elif shutil.which("ffmpeg"):
            chosen = "ffmpeg_atempo"
        else:
            chosen = "linear"

    if chosen == "pyrubberband":
        if _pyrb is None:
            raise RuntimeError("pyrubberband is not installed")
        stretched = _pyrb.time_stretch(arr, sample_rate, float(rate))
        return fit_to_samples(stretched, target_samples)
    if chosen == "ffmpeg_rubberband":
        if not _ffmpeg_supports_rubberband():
            raise RuntimeError("ffmpeg rubberband filter is not available")
        stretched = _stretch_ffmpeg(arr, sample_rate, f"rubberband=tempo={float(rate):.6f}")
        return fit_to_samples(stretched, target_samples)
    if chosen == "ffmpeg_atempo":
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg is not installed")
        stretched = _stretch_ffmpeg(arr, sample_rate, _atempo_filter_chain(float(rate)))
        return fit_to_samples(stretched, target_samples)
    if chosen == "linear":
        return _stretch_linear(arr, target_samples)
    raise ValueError(f"Unknown time_stretch backend: {backend!r}")


def warp_to_beat_map(
    audio: np.ndarray,
    sample_rate: int,
    source_beats_sec: list[float],
    target_beats_sec: list[float],
    *,
    crossfade_ms: float = 10.0,
    backend: str = "auto",
) -> np.ndarray:
    """Piecewise-warp stereo audio so each source beat timestamp lands on its target beat timestamp."""
    arr = ensure_stereo_f32(audio)
    if len(source_beats_sec) != len(target_beats_sec) or len(source_beats_sec) < 2:
        raise ValueError("source_beats_sec and target_beats_sec must have equal length >= 2")
    if any(b <= a for a, b in zip(source_beats_sec, source_beats_sec[1:])):
        raise ValueError("source_beats_sec must be strictly increasing")
    if any(b <= a for a, b in zip(target_beats_sec, target_beats_sec[1:])):
        raise ValueError("target_beats_sec must be strictly increasing")

    src_pts = [int(round(t * sample_rate)) for t in source_beats_sec]
    dst_pts = [int(round(t * sample_rate)) for t in target_beats_sec]

    # Include leading segment if first beat is after t=0, then coalesce adjacent
    # segments with nearly identical local stretch rates (avoids redundant stretches and seams).
    raw_segments: list[tuple[int, int, int, int]] = []
    if dst_pts[0] > 0 and src_pts[0] > 0:
        raw_segments.append((0, min(src_pts[0], len(arr)), 0, dst_pts[0]))
    for i in range(len(src_pts) - 1):
        s0 = max(0, min(src_pts[i], len(arr)))
        s1 = max(s0, min(src_pts[i + 1], len(arr)))
        d0, d1 = dst_pts[i], dst_pts[i + 1]
        if d1 > d0:
            raw_segments.append((s0, s1, d0, d1))

    segments: list[tuple[int, int, int, int]] = []
    for seg in raw_segments:
        s0, s1, d0, d1 = seg
        if segments:
            ps0, ps1, pd0, pd1 = segments[-1]
            if ps1 == s0 and pd1 == d0 and ps1 > ps0 and s1 > s0:
                prev_rate = (ps1 - ps0) / float(pd1 - pd0)
                cur_rate = (s1 - s0) / float(d1 - d0)
                if abs(cur_rate - prev_rate) <= 0.01 * max(prev_rate, 1e-6):
                    segments[-1] = (ps0, s1, pd0, d1)
                    continue
        segments.append(seg)

    total_dst = max(dst_pts[-1], 1)
    out = np.zeros((total_dst, 2), dtype=np.float32)
    xf_base = max(0, int(round((crossfade_ms / 1000.0) * sample_rate)))

    for seg_idx, (s0, s1, d0, d1) in enumerate(segments):
        dst_len = d1 - d0
        src_seg = arr[s0:s1]
        if len(src_seg) == 0:
            continue
        rate = len(src_seg) / float(dst_len)
        warped = time_stretch(src_seg, sample_rate, rate, backend=backend)
        warped = fit_to_samples(warped, dst_len)
        if seg_idx > 0 and xf_base > 0 and d0 > 0:
            xf = min(xf_base, dst_len // 2, d0)
            if xf > 0:
                warped[:xf] = equal_power_crossfade(out[d0 - xf : d0], warped[:xf])
        out[d0:d1] = warped
    return out


def warp_to_grid(
    audio: np.ndarray,
    sample_rate: int,
    *,
    source_bpm: float | None = None,
    target_bpm: float | None = None,
    target_samples: int | None = None,
    source_beats_sec: list[float] | None = None,
    target_beats_sec: list[float] | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """Align audio to a target beat map, target BPM, or exact target sample length."""
    arr = ensure_stereo_f32(audio)
    if len(arr) == 0:
        return np.zeros((target_samples or 0, 2), dtype=np.float32)

    if source_beats_sec and target_beats_sec and len(source_beats_sec) >= 2 and len(source_beats_sec) == len(target_beats_sec):
        warped = warp_to_beat_map(arr, sample_rate, source_beats_sec, target_beats_sec, backend=backend)
        return fit_to_samples(warped, target_samples) if target_samples is not None else warped

    if source_bpm is not None and target_bpm is not None and source_bpm > 0 and target_bpm > 0:
        ratio = float(target_bpm) / float(source_bpm)
        warped = time_stretch(arr, sample_rate, ratio, backend=backend) if abs(ratio - 1.0) >= 1e-4 else arr
        return fit_to_samples(warped, target_samples) if target_samples is not None else warped

    if target_samples is not None and target_samples > 0:
        ratio = len(arr) / float(target_samples)
        if abs(ratio - 1.0) >= 1e-3:
            warped = time_stretch(arr, sample_rate, ratio, backend=backend)
            return fit_to_samples(warped, target_samples)
        return fit_to_samples(arr, target_samples)

    return arr


def extract_timbre_anchor(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_sec: float = 9.0,
    min_sec: float = 4.0,
    max_sec: float = 10.0,
    hop_sec: float = 0.5,
) -> tuple[np.ndarray, float, float]:
    """Select the cleanest high-energy window (~8-10 s, clamped to audio length) as a timbre anchor."""
    arr = ensure_stereo_f32(audio)
    n = len(arr)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), 0.0, 0.0

    dur_sec = n / float(sample_rate)
    win_sec = min(dur_sec, max(min_sec, min(target_sec, max_sec)))
    win_samples = max(1, min(n, int(round(win_sec * sample_rate))))
    if win_samples >= n:
        return arr.copy(), 0.0, dur_sec

    hop_samples = max(1, int(round(hop_sec * sample_rate)))
    mono_sq = np.mean(arr * arr, axis=1, dtype=np.float64)
    # Prefix sum for O(1) RMS per candidate window
    csum = np.concatenate(([0.0], np.cumsum(mono_sq)))

    best_start = 0
    best_score = -1.0
    for start in range(0, n - win_samples + 1, hop_samples):
        end = start + win_samples
        rms = math.sqrt(max(0.0, (csum[end] - csum[start]) / win_samples))
        if rms > best_score:
            best_score = rms
            best_start = start
    # Always evaluate the final aligned window too
    last_start = n - win_samples
    last_rms = math.sqrt(max(0.0, (csum[n] - csum[last_start]) / win_samples))
    if last_rms > best_score:
        best_start = last_start

    best_end = best_start + win_samples
    return arr[best_start:best_end].copy(), best_start / float(sample_rate), best_end / float(sample_rate)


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


def trim_collar(
    audio: np.ndarray,
    target_samples: int,
    *,
    pre_collar: int = 0,
    post_collar: int = 0,
) -> np.ndarray:
    """Trim pre/post render collars when an adapter returned collared audio; otherwise fit cleanly."""
    arr = ensure_stereo_f32(audio)
    pre = max(0, int(pre_collar))
    post = max(0, int(post_collar))
    if (pre > 0 or post > 0) and len(arr) >= target_samples + pre + post:
        return np.ascontiguousarray(arr[pre : pre + target_samples])
    return fit_to_samples(arr, target_samples)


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
