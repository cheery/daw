"""Deterministic zero-dependency polyphonic synthesizer adapter (pure NumPy)."""
from __future__ import annotations

import math
import re

import numpy as np

from daw_core.grid import BeatGrid
from daw_core.protocols import GenerateRequest, RenderResult

_ROOT_SEMITONES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_CHORD_RE = re.compile(r"^([A-G])([#b]?)(.*)$")


def _midi_to_hz(pitch: int) -> float:
    return 440.0 * (2.0 ** ((pitch - 69) / 12.0))


def _chord_to_pitches(symbol: str, base_octave: int = 3) -> list[int]:
    """Parse common chord symbols (C, Am7, Gmaj7, D7, F#m7/C#) into MIDI voicings."""
    core = symbol.split("/", 1)[0].strip()
    m = _CHORD_RE.match(core)
    if not m:
        return [60, 64, 67]
    letter, acc, qual = m.group(1), m.group(2), m.group(3)
    pc = _ROOT_SEMITONES[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
    root = 12 * (base_octave + 1) + (pc % 12)
    if qual.startswith("m(maj7)"):
        intervals = (0, 3, 7, 11)
    elif qual.startswith("maj7"):
        intervals = (0, 4, 7, 11)
    elif qual.startswith("m7b5"):
        intervals = (0, 3, 6, 10)
    elif qual.startswith("dim7"):
        intervals = (0, 3, 6, 9)
    elif qual.startswith("dim"):
        intervals = (0, 3, 6)
    elif qual.startswith("aug"):
        intervals = (0, 4, 8)
    elif qual.startswith("m7"):
        intervals = (0, 3, 7, 10)
    elif qual.startswith("m6"):
        intervals = (0, 3, 7, 9)
    elif qual.startswith("m"):
        intervals = (0, 3, 7)
    elif qual.startswith("7sus4"):
        intervals = (0, 5, 7, 10)
    elif qual.startswith("sus4"):
        intervals = (0, 5, 7)
    elif qual.startswith("sus2"):
        intervals = (0, 2, 7)
    elif qual.startswith("7"):
        intervals = (0, 4, 7, 10)
    elif qual.startswith("6"):
        intervals = (0, 4, 7, 9)
    else:
        intervals = (0, 4, 7)
    return [root + iv for iv in intervals]


def _oscillator(phase: np.ndarray, waveform: str) -> np.ndarray:
    if waveform == "triangle":
        return (2.0 / math.pi) * np.arcsin(np.sin(phase))
    if waveform == "saw":
        # Band-limited-ish 5-harmonic soft sawtooth
        out = np.zeros_like(phase)
        for k in range(1, 6):
            out += ((-1) ** (k + 1)) * np.sin(k * phase) / k
        return out * (2.0 / math.pi)
    if waveform == "warm":
        return 0.72 * np.sin(phase) + 0.22 * np.sin(2.0 * phase) + 0.06 * np.sin(3.0 * phase)
    return np.sin(phase)


def _adsr_envelope(n: int, sr: int, attack: float = 0.012, release: float = 0.04) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    env = np.ones(n, dtype=np.float32)
    a = min(n // 2, max(1, int(round(attack * sr))))
    r = min(n - a, max(1, int(round(release * sr))))
    env[:a] = np.linspace(0.0, 1.0, num=a, dtype=np.float32)
    if r > 0:
        env[n - r :] *= np.linspace(1.0, 0.0, num=r, dtype=np.float32)
    return env


class BuiltinSynthAdapter:
    """Fast deterministic synthesizer for symbolic lanes and chord-track previews."""

    name = "builtin_synth"
    requires_gpu = False

    def generate(self, req: GenerateRequest) -> RenderResult:
        sr = req.sample_rate
        beat_grid = BeatGrid(req.grid, req.ppq, sr)
        t0, t1 = beat_grid.bar_range_to_ticks(req.start_bar, req.end_bar)
        s0 = beat_grid.tick_to_sample(t0)
        total = req.duration_samples
        buf = np.zeros(total, dtype=np.float32)

        default_wave = {
            "bass": "triangle",
            "keys": "warm",
            "guitar": "saw",
            "synth": "saw",
            "lead_vocal": "warm",
        }.get(req.role, "warm")
        waveform = str(req.params.get("waveform", default_wave))
        gain = float(req.params.get("gain", 0.22))

        def add_tone(start_sample: int, end_sample: int, pitch: int, vel_scale: float) -> None:
            a = max(0, start_sample)
            b = min(total, end_sample)
            if b <= a:
                return
            length = b - a
            t = np.arange(length, dtype=np.float32) / float(sr)
            freq = _midi_to_hz(pitch)
            phase = 2.0 * math.pi * freq * t
            sig = _oscillator(phase, waveform).astype(np.float32) * _adsr_envelope(length, sr)
            buf[a:b] += sig * (gain * vel_scale)

        if req.notes:
            for note in req.notes:
                ns0 = beat_grid.tick_to_sample(max(t0, note.start_tick)) - s0
                ns1 = beat_grid.tick_to_sample(min(t1, note.end_tick)) - s0
                add_tone(ns0, ns1, note.pitch, note.velocity / 127.0)
        elif req.chords:
            # Render chord pads from master chord track when track has no explicit notes
            base_oct = 2 if req.role == "bass" else 3
            for idx, ch in enumerate(req.chords):
                cs_tick = max(t0, ch.tick)
                ce_tick = min(t1, req.chords[idx + 1].tick) if idx + 1 < len(req.chords) else t1
                cs0 = beat_grid.tick_to_sample(cs_tick) - s0
                cs1 = beat_grid.tick_to_sample(ce_tick) - s0
                pitches = _chord_to_pitches(ch.symbol, base_octave=base_oct)
                if req.role == "bass":
                    pitches = pitches[:1]
                for p in pitches:
                    add_tone(cs0, cs1, p, 0.7 / max(1, len(pitches)))

        peak = float(np.max(np.abs(buf))) if len(buf) else 0.0
        if peak > 0.95:
            buf *= 0.95 / peak
        stereo = np.stack([buf, buf], axis=-1).astype(np.float32)
        return RenderResult(
            audio=stereo,
            sample_rate=sr,
            adapter=self.name,
            params={"waveform": waveform, "gain": gain},
            seed=req.seed,
        )
