"""Deterministic neutral guide-audio synthesizer (Input 2: exact pitch, timing, dynamics).

The exact same synthesizer is used both when preparing training pairs (Modal) and at local
inference time (daw-core / Intel Arc XPU), so ACE-Step 1.5's Oobleck VAE receives an identical
25 Hz control latent distribution in training and production.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Soft 4-harmonic waveform weights (richer for Oobleck VAE encoding than a pure sine wave,
# while staying completely neutral and instrument-agnostic).
_HARMONICS: tuple[tuple[float, float], ...] = (
    (1.0, 1.00),
    (2.0, 0.40),
    (3.0, 0.18),
    (4.0, 0.08),
)
_HARMONIC_NORM = 1.0 / sum(w for _, w in _HARMONICS)


@dataclass(frozen=True)
class GuideNote:
    """Time-domain note event for neutral guide synthesis."""

    start_sec: float
    end_sec: float
    pitch: int  # MIDI note number (0..127)
    velocity: float = 0.8  # Normalized 0..1


def midi_pitch_to_hz(pitch: float) -> float:
    return 440.0 * (2.0 ** ((float(pitch) - 69.0) / 12.0))


def _read_vlq(data: bytes, pos: int) -> tuple[int, int]:
    val = 0
    while True:
        if pos >= len(data):
            raise ValueError("Truncated MIDI variable-length quantity")
        b = data[pos]
        pos += 1
        val = (val << 7) | (b & 0x7F)
        if not (b & 0x80):
            return val, pos


def parse_midi_file(
    path: Path | str,
    *,
    apply_sustain_pedal: bool = True,
    max_sustain_sec: float = 8.0,
) -> list[GuideNote]:
    """Parse a Standard MIDI File (Type 0 or Type 1) into time-domain GuideNotes with tempo-map & CC64 sustain."""
    raw = Path(path).read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError(f"Not a valid MIDI file: {path}")
    hdr_len = struct.unpack(">I", raw[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE MIDI time division is not supported")
    tpq = max(1, int(division))

    pos = 8 + hdr_len
    tempo_events: list[tuple[int, int]] = [(0, 500_000)]  # (tick, us_per_quarter) default 120 BPM
    # (tick, order, channel, kind, d1, d2) where kind: 0=note_off, 1=cc64, 2=note_on
    raw_events: list[tuple[int, int, int, int, int, int]] = []

    for _ in range(n_tracks):
        if pos + 8 > len(raw) or raw[pos : pos + 4] != b"MTrk":
            break
        trk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        trk_end = min(len(raw), pos + 8 + trk_len)
        p = pos + 8
        tick = 0
        running_status = 0

        while p < trk_end:
            delta, p = _read_vlq(raw, p)
            tick += delta
            if p >= trk_end:
                break
            b = raw[p]
            if b & 0x80:
                status = b
                p += 1
                if status < 0xF0:
                    running_status = status
            else:
                status = running_status

            if status == 0xFF:
                if p >= trk_end:
                    break
                meta_type = raw[p]
                p += 1
                mlen, p = _read_vlq(raw, p)
                meta_data = raw[p : p + mlen]
                p += mlen
                if meta_type == 0x51 and len(meta_data) == 3:
                    us_per_q = (meta_data[0] << 16) | (meta_data[1] << 8) | meta_data[2]
                    tempo_events.append((tick, max(1, us_per_q)))
                elif meta_type == 0x2F:
                    break
            elif status in (0xF0, 0xF7):
                slen, p = _read_vlq(raw, p)
                p += slen
            else:
                ev_type = status & 0xF0
                channel = status & 0x0F
                if ev_type in (0xC0, 0xD0):
                    p += 1
                elif ev_type in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                    if p + 2 > trk_end:
                        break
                    d1, d2 = raw[p], raw[p + 1]
                    p += 2
                    if ev_type == 0x90 and d2 > 0:
                        raw_events.append((tick, 2, channel, 2, d1, d2))
                    elif ev_type == 0x80 or (ev_type == 0x90 and d2 == 0):
                        raw_events.append((tick, 0, channel, 0, d1, 0))
                    elif ev_type == 0xB0 and d1 == 64 and apply_sustain_pedal:
                        raw_events.append((tick, 1, channel, 1, d1, d2))
                else:
                    break
        pos = trk_end

    # Build monotonic piecewise-linear tick -> seconds map
    tempo_events.sort(key=lambda x: x[0])
    dedup_tempo: list[tuple[int, int]] = []
    for t_tick, us in tempo_events:
        if dedup_tempo and dedup_tempo[-1][0] == t_tick:
            dedup_tempo[-1] = (t_tick, us)
        else:
            dedup_tempo.append((t_tick, us))

    seg_ticks = [dedup_tempo[0][0]]
    seg_secs = [0.0]
    seg_us = [dedup_tempo[0][1]]
    for t_tick, us in dedup_tempo[1:]:
        dt = t_tick - seg_ticks[-1]
        seg_secs.append(seg_secs[-1] + (dt / float(tpq)) * (seg_us[-1] / 1_000_000.0))
        seg_ticks.append(t_tick)
        seg_us.append(us)

    def tick_to_sec(t_tick: int) -> float:
        idx = 0
        for i in range(len(seg_ticks) - 1, -1, -1):
            if t_tick >= seg_ticks[i]:
                idx = i
                break
        return seg_secs[idx] + ((t_tick - seg_ticks[idx]) / float(tpq)) * (seg_us[idx] / 1_000_000.0)

    # Sort events so Note Off precedes CC64 which precedes Note On at identical ticks
    raw_events.sort(key=lambda x: (x[0], x[1]))
    active: dict[tuple[int, int], list[tuple[int, int]]] = {}
    sustained: dict[tuple[int, int], list[tuple[int, int]]] = {}
    pedal_down: dict[int, bool] = {}
    notes: list[GuideNote] = []

    def _emit_note(start_tick: int, end_tick: int, pitch: int, vel: int, cap_sec: float | None = None) -> None:
        s0 = tick_to_sec(start_tick)
        s1 = tick_to_sec(end_tick)
        if cap_sec is not None:
            s1 = min(s1, s0 + cap_sec)
        if s1 > s0 + 1e-4:
            notes.append(
                GuideNote(
                    start_sec=s0,
                    end_sec=s1,
                    pitch=pitch,
                    velocity=max(0.05, min(1.0, vel / 127.0)),
                )
            )

    last_tick = 0
    for tick, _ord, ch, kind, d1, d2 in raw_events:
        last_tick = max(last_tick, tick)
        if kind == 2:  # Note On
            key = (ch, d1)
            # Re-striking a sustained pitch ends the previous sustained ring cleanly
            if key in sustained:
                for st_tick, st_vel in sustained.pop(key):
                    _emit_note(st_tick, tick, d1, st_vel, cap_sec=max_sustain_sec)
            active.setdefault(key, []).append((tick, d2))
        elif kind == 0:  # Note Off
            key = (ch, d1)
            stack = active.get(key)
            if stack:
                start_tick, start_vel = stack.pop(0)
                if apply_sustain_pedal and pedal_down.get(ch, False):
                    sustained.setdefault(key, []).append((start_tick, start_vel))
                else:
                    _emit_note(start_tick, tick, d1, start_vel)
        elif kind == 1:  # CC 64 Sustain Pedal
            is_down = d2 >= 64
            was_down = pedal_down.get(ch, False)
            if was_down and not is_down:
                for key in [k for k in sustained if k[0] == ch]:
                    pitch = key[1]
                    for st_tick, st_vel in sustained.pop(key):
                        _emit_note(st_tick, tick, pitch, st_vel, cap_sec=max_sustain_sec)
            pedal_down[ch] = is_down

    # Flush any notes still held by sustain pedal at end-of-track
    for (_ch, pitch), items in sustained.items():
        for st_tick, st_vel in items:
            _emit_note(st_tick, last_tick, pitch, st_vel, cap_sec=max_sustain_sec)

    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return notes


def measure_polyphony(
    notes: Sequence[GuideNote],
    start_sec: float,
    end_sec: float,
    *,
    step_sec: float = 0.05,
) -> tuple[float, int]:
    """Return `(poly_fraction, max_simultaneous_notes)` over `[start_sec, end_sec)`."""
    if end_sec <= start_sec or not notes:
        return 0.0, 0
    window_notes = [n for n in notes if n.end_sec > start_sec and n.start_sec < end_sec]
    if not window_notes:
        return 0.0, 0
    n_steps = max(1, int(round((end_sec - start_sec) / max(1e-3, step_sec))))
    times = start_sec + (np.arange(n_steps, dtype=np.float64) + 0.5) * step_sec
    counts = np.zeros(n_steps, dtype=np.int32)
    for n in window_notes:
        mask = (times >= n.start_sec) & (times < n.end_sec)
        counts[mask] += 1
    active_frames = int(np.sum(counts > 0))
    if active_frames == 0:
        return 0.0, 0
    poly_frames = int(np.sum(counts >= 2))
    return float(poly_frames) / float(active_frames), int(np.max(counts))


def notes_from_daw_events(
    notes: Sequence[Any],
    beat_grid: Any,
    *,
    offset_tick: int = 0,
) -> list[GuideNote]:
    """Convert `daw_core.schema.NoteEvent` items using `BeatGrid` into relative `GuideNote` objects."""
    offset_sec = float(beat_grid.tick_to_seconds(offset_tick)) if offset_tick > 0 else 0.0
    out: list[GuideNote] = []
    for n in notes:
        s0 = float(beat_grid.tick_to_seconds(int(n.start_tick))) - offset_sec
        s1 = float(beat_grid.tick_to_seconds(int(n.start_tick) + int(n.duration_ticks))) - offset_sec
        if s1 <= 0.0:
            continue
        out.append(
            GuideNote(
                start_sec=max(0.0, s0),
                end_sec=max(max(0.0, s0) + 1e-3, s1),
                pitch=int(n.pitch),
                velocity=max(0.05, min(1.0, float(getattr(n, "velocity", 96)) / 127.0)),
            )
        )
    out.sort(key=lambda x: (x.start_sec, x.pitch))
    return out


def render_notes_to_guide(
    notes: Sequence[GuideNote],
    duration_sec: float,
    *,
    sample_rate: int = 48000,
    attack_ms: float = 5.0,
    release_ms: float = 10.0,
    base_gain: float = 0.42,
) -> np.ndarray:
    """Render GuideNotes into a deterministic, neutral, reverb-free 48 kHz stereo float32 guide signal."""
    n_samples = max(1, int(round(float(duration_sec) * sample_rate)))
    mono = np.zeros(n_samples, dtype=np.float64)
    nyquist = 0.48 * float(sample_rate)

    att_n = max(1, int(round((attack_ms / 1000.0) * sample_rate)))
    rel_n = max(1, int(round((release_ms / 1000.0) * sample_rate)))

    for note in notes:
        s0 = int(round(note.start_sec * sample_rate))
        s1 = int(round(note.end_sec * sample_rate))
        if s1 <= 0 or s0 >= n_samples:
            continue
        c0 = max(0, s0)
        c1 = min(n_samples, s1)
        seg_len = c1 - c0
        if seg_len <= 1:
            continue

        f0 = midi_pitch_to_hz(note.pitch)
        if f0 >= nyquist:
            continue

        # Local time starting at actual note onset (even if clipped at window start)
        t = (np.arange(c0 - s0, c1 - s0, dtype=np.float64)) / float(sample_rate)
        sig = np.zeros(seg_len, dtype=np.float64)
        for mult, weight in _HARMONICS:
            fh = f0 * mult
            if fh < nyquist:
                sig += weight * np.sin(2.0 * math.pi * fh * t)
        sig *= _HARMONIC_NORM

        # Crisp onset/release envelope so note boundaries are crystal-clear at 25 Hz latent rate
        full_len = max(1, s1 - s0)
        env = np.ones(seg_len, dtype=np.float64)
        a_eff = min(att_n, full_len // 2)
        r_eff = min(rel_n, full_len - a_eff)

        idx_in_note = np.arange(c0 - s0, c1 - s0, dtype=np.int64)
        if a_eff > 0:
            att_mask = idx_in_note < a_eff
            env[att_mask] *= idx_in_note[att_mask] / float(a_eff)
        if r_eff > 0:
            rel_start = full_len - r_eff
            rel_mask = idx_in_note >= rel_start
            env[rel_mask] *= np.clip((full_len - idx_in_note[rel_mask]) / float(r_eff), 0.0, 1.0)

        amp = base_gain * (0.15 + 0.85 * max(0.0, min(1.0, float(note.velocity))))
        mono[c0:c1] += amp * sig * env

    # Gentle soft-limiting only if dense chords exceed headroom (preserves linear dynamics below 0.85)
    peak = float(np.max(np.abs(mono)))
    if peak > 0.85:
        mono = 0.85 * np.tanh(mono / 0.85)

    out_f32 = mono.astype(np.float32)
    return np.stack([out_f32, out_f32], axis=-1)


def render_midi_file_to_guide(
    midi_path: Path | str,
    duration_sec: float | None = None,
    *,
    start_sec: float = 0.0,
    sample_rate: int = 48000,
) -> np.ndarray:
    """Parse a MIDI file and render the `[start_sec, start_sec + duration_sec)` slice as neutral guide audio."""
    notes = parse_midi_file(midi_path)
    if duration_sec is None:
        max_end = max((n.end_sec for n in notes), default=1.0)
        duration_sec = max(0.5, max_end - start_sec)

    shifted = [
        GuideNote(
            start_sec=n.start_sec - start_sec,
            end_sec=n.end_sec - start_sec,
            pitch=n.pitch,
            velocity=n.velocity,
        )
        for n in notes
        if n.end_sec > start_sec and n.start_sec < start_sec + duration_sec
    ]
    return render_notes_to_guide(shifted, duration_sec, sample_rate=sample_rate)


def render_f0_rms_to_guide(
    f0_hz: np.ndarray,
    rms: np.ndarray,
    hop_sec: float,
    duration_sec: float,
    *,
    sample_rate: int = 48000,
    base_gain: float = 0.48,
) -> np.ndarray:
    """Continuous-phase neutral harmonic guide synthesis from frame-level F0 (Hz) and RMS curves."""
    n_samples = max(1, int(round(float(duration_sec) * sample_rate)))
    if len(f0_hz) == 0:
        return np.zeros((n_samples, 2), dtype=np.float32)

    t_frames = np.arange(len(f0_hz), dtype=np.float64) * float(hop_sec)
    t_samp = np.arange(n_samples, dtype=np.float64) / float(sample_rate)

    f0_arr = np.asarray(f0_hz, dtype=np.float64)
    rms_arr = np.asarray(rms, dtype=np.float64)
    voiced = (f0_arr > 20.0).astype(np.float64)

    # Interpolate F0 across voiced frames cleanly without sweeping through 0 Hz
    f0_clean = f0_arr.copy()
    v_idx = np.where(f0_clean > 20.0)[0]
    if len(v_idx) > 0:
        f0_clean = np.interp(np.arange(len(f0_clean)), v_idx, f0_clean[v_idx])
    else:
        return np.zeros((n_samples, 2), dtype=np.float32)

    f0_s = np.interp(t_samp, t_frames, f0_clean)
    v_s = np.interp(t_samp, t_frames, voiced)
    rms_s = np.interp(t_samp, t_frames, rms_arr)
    max_rms = float(np.max(rms_s)) + 1e-8
    env = np.clip(rms_s / max_rms, 0.0, 1.0) * np.clip(v_s, 0.0, 1.0)

    phase = 2.0 * math.pi * np.cumsum(f0_s) / float(sample_rate)
    sig = np.zeros(n_samples, dtype=np.float64)
    for mult, weight in _HARMONICS:
        sig += weight * np.sin(mult * phase)
    sig *= _HARMONIC_NORM * base_gain * env

    out_f32 = np.clip(sig, -0.95, 0.95).astype(np.float32)
    return np.stack([out_f32, out_f32], axis=-1)


def extract_f0_rms(
    audio: np.ndarray,
    sample_rate: int = 48000,
    *,
    hop_sec: float = 0.02,
    frame_sec: float = 0.06,
    fmin: float = 65.0,
    fmax: float = 1400.0,
    voicing_threshold: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight, zero-dependency autocorrelation F0 (Hz) + RMS tracker for pitch evaluation & vocal guides."""
    arr = np.asarray(audio, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    hop = max(1, int(round(hop_sec * sample_rate)))
    win = max(hop, int(round(frame_sec * sample_rate)))
    n_frames = max(1, 1 + max(0, len(mono) - win) // hop)

    lag_min = max(1, int(math.floor(sample_rate / fmax)))
    lag_max = min(win - 1, int(math.ceil(sample_rate / fmin)))
    hann = np.hanning(win).astype(np.float64)

    f0 = np.zeros(n_frames, dtype=np.float32)
    rms = np.zeros(n_frames, dtype=np.float32)
    n_fft = 1 << int(math.ceil(math.log2(2 * win)))

    for i in range(n_frames):
        s0 = i * hop
        seg = mono[s0 : s0 + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        seg64 = seg.astype(np.float64)
        frame_rms = float(np.sqrt(np.mean(seg64 * seg64)))
        rms[i] = frame_rms
        if frame_rms < 1e-3 or lag_max <= lag_min:
            continue

        w = (seg64 - np.mean(seg64)) * hann
        spec = np.fft.rfft(w, n=n_fft)
        ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: win]
        if ac[0] <= 1e-12:
            continue
        ac /= ac[0]

        search = ac[lag_min : lag_max + 1]
        best_rel = int(np.argmax(search))
        best_val = float(search[best_rel])
        if best_val >= voicing_threshold:
            lag = lag_min + best_rel
            # Parabolic peak refinement
            if 0 < lag < len(ac) - 1:
                y0, y1, y2 = ac[lag - 1], ac[lag], ac[lag + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if abs(denom) > 1e-12:
                    lag = lag + 0.5 * (y0 - y2) / denom
            f0[i] = float(sample_rate / max(1.0, lag))

    return f0, rms


def f0_rms_to_quantized_notes(
    f0_hz: np.ndarray,
    rms: np.ndarray,
    hop_sec: float = 0.02,
    *,
    min_note_sec: float = 0.08,
    smooth_frames: int = 5,
) -> list[GuideNote]:
    """Quantize a frame-level F0/RMS curve into clean stepped discrete GuideNotes (like Piano Roll input)."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    rv = np.asarray(rms, dtype=np.float64)
    n = len(f0)
    if n == 0:
        return []

    max_rms = float(np.max(rv)) + 1e-9
    pitches = np.full(n, -1, dtype=np.int32)
    voiced_mask = (f0 > 20.0) & (rv >= 0.05 * max_rms)
    if not np.any(voiced_mask):
        return []
    pitches[voiced_mask] = np.clip(np.rint(69.0 + 12.0 * np.log2(f0[voiced_mask] / 440.0)), 24, 108).astype(np.int32)

    # Median-smooth voiced pitches inside a small window to avoid single-frame pitch jitter
    half = max(1, smooth_frames // 2)
    smoothed = pitches.copy()
    for i in range(n):
        if pitches[i] < 0:
            continue
        win = pitches[max(0, i - half) : min(n, i + half + 1)]
        v = win[win >= 0]
        if len(v) > 0:
            smoothed[i] = int(np.median(v))

    notes: list[GuideNote] = []
    i = 0
    while i < n:
        p = int(smoothed[i])
        if p < 0:
            i += 1
            continue
        j = i + 1
        while j < n and int(smoothed[j]) == p:
            j += 1
        dur = (j - i) * hop_sec
        if dur >= min_note_sec:
            vel = float(np.clip(np.mean(rv[i:j]) / max_rms, 0.25, 1.0))
            notes.append(
                GuideNote(
                    start_sec=round(i * hop_sec, 4),
                    end_sec=round(j * hop_sec, 4),
                    pitch=p,
                    velocity=round(vel, 3),
                )
            )
        i = j
    return notes
