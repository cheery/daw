#!/usr/bin/env python3
"""Isolated subprocess worker for beat tracking, note transcription, and chord estimation.

Supports Basic Pitch, YourMT3+, SheetSage2 (with librosa beat tracking) and a deterministic
zero-ML DSP backend (`backend="dsp"`) for fast CPU verification.

Protocol: reads one JSON line from stdin, writes one JSON line to stdout.
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

_PITCH_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

# 12-bin chroma templates for major, minor, dom7, maj7, min7
_CHORD_TEMPLATES: list[tuple[str, np.ndarray]] = []
for _root in range(12):
    for _suffix, _intervals in (
        ("", (0, 4, 7)),
        ("m", (0, 3, 7)),
        ("7", (0, 4, 7, 10)),
        ("maj7", (0, 4, 7, 11)),
        ("m7", (0, 3, 7, 10)),
    ):
        _vec = np.zeros(12, dtype=np.float32)
        for _iv in _intervals:
            _vec[(_root + _iv) % 12] = 1.0
        _vec /= float(np.linalg.norm(_vec))
        _CHORD_TEMPLATES.append((f"{_PITCH_NAMES[_root]}{_suffix}", _vec))


def _read_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return np.mean(data, axis=1, dtype=np.float32), int(sr)
    if path.suffix.lower() == ".wav":
        with wave.open(str(path), "rb") as wf:
            nch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 3:
            raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            padded = np.zeros((len(raw), 4), dtype=np.uint8)
            padded[:, :3] = raw
            padded[:, 3] = np.where(raw[:, 2] >= 128, 255, 0)
            arr = padded.view("<i4").reshape(-1).astype(np.float32) / 8388608.0
        elif sw == 4:
            arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        arr = arr.reshape(-1, nch)
        return np.mean(arr, axis=1, dtype=np.float32), int(sr)
    if shutil.which("ffmpeg"):
        sr = 48000
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr), "pipe:1"],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(proc.stdout, dtype="<f4").copy(), sr
    raise RuntimeError(f"Cannot decode {path.name}; install soundfile or ffmpeg")


def _track_beats_dsp(mono: np.ndarray, sr: int, min_bpm: float = 60.0, max_bpm: float = 180.0) -> tuple[float, list[float]]:
    """Pure-numpy spectral-flux onset autocorrelation beat tracker."""
    if len(mono) < sr // 4:
        return 120.0, [0.0]

    hop = max(1, sr // 100)  # 10 ms frames -> 100 Hz onset envelope
    win = 2048 if sr >= 22050 else 1024
    if len(mono) < win:
        return 120.0, [0.0]

    n_frames = 1 + (len(mono) - win) // hop
    hann = np.hanning(win).astype(np.float32)
    idx = np.arange(win)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = mono[idx] * hann[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=1))
    diff = np.maximum(0.0, mag[1:] - mag[:-1])
    flux = np.mean(diff, axis=1)
    if len(flux) < 10 or float(np.max(flux)) <= 1e-9:
        dur = len(mono) / float(sr)
        return 120.0, [round(t, 4) for t in np.arange(0.0, dur, 0.5).tolist()]

    flux = flux - float(np.mean(flux))
    fps = float(sr) / float(hop)
    min_lag = max(1, int(round(fps * 60.0 / max_bpm)))
    max_lag = min(len(flux) - 1, int(round(fps * 60.0 / min_bpm)))
    if max_lag <= min_lag:
        return 120.0, [0.0]

    ac = np.correlate(flux, flux, mode="full")[len(flux) - 1 :]
    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * fps / lags
    # Mild log-normal tempo prior centered near 115 BPM to avoid double/half-time ambiguity
    prior = np.exp(-0.5 * (np.log2(bpms / 115.0) / 0.8) ** 2)
    scores = ac[lags] * prior
    best_lag = int(lags[int(np.argmax(scores))])
    bpm = float(60.0 * fps / best_lag)

    # Find best beat phase maximizing onset alignment
    env = np.maximum(0.0, flux)
    best_phase = 0
    best_phase_score = -1.0
    for phase in range(best_lag):
        s = float(np.sum(env[phase::best_lag]))
        if s > best_phase_score:
            best_phase_score = s
            best_phase = phase

    period_sec = 60.0 / bpm
    start_sec = best_phase / fps
    dur_sec = len(mono) / float(sr)
    beats: list[float] = []
    t = start_sec
    while t < dur_sec - 1e-4:
        beats.append(round(t, 4))
        t += period_sec
    return round(bpm, 2), beats or [0.0]


def _track_beats(
    audio_path: Path,
    mono: np.ndarray,
    sr: int,
    min_bpm: float,
    max_bpm: float,
    *,
    prefer_librosa: bool = True,
) -> tuple[float, list[float], str]:
    if prefer_librosa and importlib.util.find_spec("librosa") is not None:
        import librosa  # type: ignore

        tempo, beat_frames = librosa.beat.beat_track(y=mono, sr=sr)
        bpm_val = float(np.asarray(tempo).reshape(-1)[0])
        beats_sec = librosa.frames_to_time(beat_frames, sr=sr).tolist()
        if bpm_val > 0.0 and len(beats_sec) >= 2:
            return round(bpm_val, 2), [round(float(t), 4) for t in beats_sec], "librosa"
    bpm, beats = _track_beats_dsp(mono, sr, min_bpm=min_bpm, max_bpm=max_bpm)
    return bpm, beats, "dsp"


def _estimate_pitch_autocorr(frame: np.ndarray, sr: int, fmin: float = 40.0, fmax: float = 1800.0) -> int | None:
    rms = float(np.sqrt(np.mean(frame * frame)))
    if rms < 0.015:
        return None
    x = frame - float(np.mean(frame))
    n = len(x)
    # Fast FFT autocorrelation
    nfft = 1 << (2 * n - 1).bit_length()
    spec = np.fft.rfft(x, n=nfft)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft)[:n]
    if ac[0] <= 1e-12:
        return None
    ac = ac / ac[0]

    min_lag = max(2, int(sr / fmax))
    max_lag = min(n - 2, int(sr / fmin))
    if max_lag <= min_lag:
        return None

    seg = ac[min_lag : max_lag + 1]
    # Find local maxima above harmonic clarity threshold; pick first strong peak (fundamental)
    peaks = np.where((seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & (seg[1:-1] > 0.35))[0] + 1
    if len(peaks) == 0:
        return None
    best_peak = int(peaks[0])
    best_val = float(seg[best_peak])
    # Allow a substantially stronger peak later (avoids sub-octave/overtone misfires)
    max_idx = int(peaks[int(np.argmax(seg[peaks]))])
    if float(seg[max_idx]) > best_val * 1.15:
        best_peak = max_idx
    lag = float(min_lag + best_peak)
    # Parabolic interpolation around peak
    if 0 < best_peak < len(seg) - 1:
        y0, y1, y2 = float(seg[best_peak - 1]), float(seg[best_peak]), float(seg[best_peak + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            lag += 0.5 * (y0 - y2) / denom
    freq = float(sr) / lag
    midi = int(round(69.0 + 12.0 * math.log2(freq / 440.0)))
    return midi if 21 <= midi <= 108 else None


def _transcribe_notes_dsp(mono: np.ndarray, sr: int) -> list[dict[str, Any]]:
    """Pure-numpy monophonic pitch tracker -> list of note dicts in seconds."""
    win = max(512, int(round(0.05 * sr)))  # 50 ms
    hop = max(256, int(round(0.025 * sr)))  # 25 ms
    if len(mono) < win:
        return []
    n_frames = 1 + (len(mono) - win) // hop
    raw_pitches: list[int | None] = []
    frame_rms: list[float] = []
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + win]
        raw_pitches.append(_estimate_pitch_autocorr(seg, sr))
        frame_rms.append(float(np.sqrt(np.mean(seg * seg))))

    # 3-frame median smoothing to suppress 1-frame pitch glitches
    pitches: list[int | None] = list(raw_pitches)
    for i in range(1, n_frames - 1):
        a, b, c = raw_pitches[i - 1], raw_pitches[i], raw_pitches[i + 1]
        if a is not None and c is not None and a == c and b != a:
            pitches[i] = a

    notes: list[dict[str, Any]] = []
    i = 0
    min_dur_sec = 0.06
    while i < n_frames:
        p = pitches[i]
        if p is None:
            i += 1
            continue
        j = i + 1
        while j < n_frames and pitches[j] == p:
            j += 1
        start_sec = (i * hop) / float(sr)
        end_sec = min(len(mono) / float(sr), (j * hop + win // 2) / float(sr))
        if end_sec - start_sec >= min_dur_sec:
            peak_rms = max(frame_rms[i:j]) if j > i else 0.2
            vel = int(max(32, min(127, round(40.0 + 260.0 * peak_rms))))
            notes.append(
                {
                    "start_sec": round(start_sec, 4),
                    "end_sec": round(end_sec, 4),
                    "pitch": int(p),
                    "velocity": vel,
                }
            )
        i = j
    return notes


def _transcribe_chords_dsp(mono: np.ndarray, sr: int, beats_sec: list[float]) -> list[dict[str, Any]]:
    """Estimate chord symbols per bar/window via 12-bin FFT chroma template matching."""
    dur_sec = len(mono) / float(sr)
    if dur_sec <= 0.1:
        return []

    # Group beats into 4-beat bars (or 2-second windows if few beats)
    if len(beats_sec) >= 4:
        boundaries = beats_sec[::4]
        if boundaries[-1] < dur_sec - 0.25:
            boundaries = list(boundaries) + [dur_sec]
    else:
        step = 2.0
        boundaries = list(np.arange(0.0, dur_sec, step)) + [dur_sec]

    chords: list[dict[str, Any]] = []
    for t0, t1 in zip(boundaries[:-1], boundaries[1:]):
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(len(mono), int(round(t1 * sr)))
        seg = mono[s0:s1]
        if len(seg) < 256 or float(np.sqrt(np.mean(seg * seg))) < 0.01:
            continue
        spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)).astype(np.float32)))
        freqs = np.fft.rfftfreq(len(seg), d=1.0 / float(sr))
        valid = (freqs >= 65.0) & (freqs <= 2100.0)
        f_v = freqs[valid]
        m_v = spec[valid]
        chroma = np.zeros(12, dtype=np.float32)
        midi_bins = np.round(69.0 + 12.0 * np.log2(f_v / 440.0)).astype(int) % 12
        np.add.at(chroma, midi_bins, m_v)
        norm = float(np.linalg.norm(chroma))
        if norm <= 1e-9:
            continue
        chroma /= norm
        best_sym = "C"
        best_score = -1.0
        for sym, tmpl in _CHORD_TEMPLATES:
            score = float(np.dot(chroma, tmpl))
            if score > best_score:
                best_score = score
                best_sym = sym
        if not chords or chords[-1]["symbol"] != best_sym:
            chords.append({"time_sec": round(float(t0), 4), "symbol": best_sym})
    return chords


def _transcribe_basic_pitch(audio_path: Path) -> list[dict[str, Any]]:
    from basic_pitch import ICASSP_2022_MODEL_PATH  # type: ignore
    from basic_pitch.inference import predict  # type: ignore

    with contextlib.redirect_stdout(sys.stderr):
        _, _, note_events = predict(str(audio_path), ICASSP_2022_MODEL_PATH)
    notes: list[dict[str, Any]] = []
    for start_t, end_t, pitch_midi, amplitude, *_ in note_events:
        vel = int(max(1, min(127, round(float(amplitude) * 127.0))))
        notes.append(
            {
                "start_sec": round(float(start_t), 4),
                "end_sec": round(float(end_t), 4),
                "pitch": int(round(float(pitch_midi))),
                "velocity": vel,
            }
        )
    notes.sort(key=lambda n: (n["start_sec"], n["pitch"]))
    return notes


def _transcribe_sheetsage(audio_path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float | None, list[float]]:
    import sheetsage.infer  # type: ignore

    lead_sheet, _ = sheetsage.infer.sheetsage(str(audio_path))
    notes: list[dict[str, Any]] = []
    chords: list[dict[str, Any]] = []
    bpm: float | None = None
    beats_sec: list[float] = []
    if hasattr(lead_sheet, "tempo") and lead_sheet.tempo:
        bpm = float(lead_sheet.tempo)
    if hasattr(lead_sheet, "notes"):
        for n in lead_sheet.notes:
            notes.append(
                {
                    "start_sec": round(float(getattr(n, "start_time", 0.0)), 4),
                    "end_sec": round(float(getattr(n, "end_time", 0.25)), 4),
                    "pitch": int(getattr(n, "pitch", 60)),
                    "velocity": 96,
                }
            )
    if hasattr(lead_sheet, "chords"):
        for c in lead_sheet.chords:
            chords.append(
                {
                    "time_sec": round(float(getattr(c, "start_time", 0.0)), 4),
                    "symbol": str(getattr(c, "symbol", c)),
                }
            )
    return notes, chords, bpm, beats_sec


def _transcribe_yourmt3(audio_path: Path) -> list[dict[str, Any]]:
    import yourmt3  # type: ignore

    if hasattr(yourmt3, "transcribe"):
        raw = yourmt3.transcribe(str(audio_path))
        return [
            {
                "start_sec": round(float(n["start_sec"]), 4),
                "end_sec": round(float(n["end_sec"]), 4),
                "pitch": int(n["pitch"]),
                "velocity": int(n.get("velocity", 96)),
            }
            for n in raw
        ]
    raise RuntimeError("Installed yourmt3 package does not expose expected transcribe() API")


def _cleanup_gpu() -> None:
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    gc.collect()


def main() -> int:
    raw = sys.stdin.readline()
    if not raw.strip():
        print(json.dumps({"ok": False, "error": "Empty request on stdin"}))
        return 1
    try:
        job = json.loads(raw)
        audio_path = Path(job["audio_path"])
        if not audio_path.is_file():
            raise FileNotFoundError(f"Input audio not found: {audio_path}")

        tasks = list(job.get("tasks") or ["beats", "notes", "chords"])
        backend = str(job.get("backend", "auto"))
        role = str(job.get("role", "other"))
        allow_dsp_fallback = bool(job.get("allow_dsp_fallback", False))
        min_bpm = float(job.get("min_bpm", 60.0))
        max_bpm = float(job.get("max_bpm", 180.0))

        mono, sr = _read_mono_f32(audio_path)

        bpm: float | None = None
        beats_sec: list[float] = []
        notes: list[dict[str, Any]] = []
        chords: list[dict[str, Any]] = []
        beat_backend: str | None = None
        note_backend: str | None = None

        need_notes = "notes" in tasks
        need_chords = "chords" in tasks
        need_beats = "beats" in tasks or need_chords

        if need_beats:
            bpm, beats_sec, beat_backend = _track_beats(
                audio_path,
                mono,
                sr,
                min_bpm=min_bpm,
                max_bpm=max_bpm,
                prefer_librosa=(backend != "dsp"),
            )

        if need_notes or need_chords:
            chosen = backend
            if chosen == "auto":
                has_sheetsage = importlib.util.find_spec("sheetsage") is not None
                has_basic_pitch = importlib.util.find_spec("basic_pitch") is not None
                has_yourmt3 = importlib.util.find_spec("yourmt3") is not None
                if has_sheetsage and (need_chords or role in {"lead_vocal", "backing_vocal"}):
                    chosen = "sheetsage"
                elif has_basic_pitch:
                    chosen = "basic_pitch"
                elif has_yourmt3:
                    chosen = "yourmt3"
                elif allow_dsp_fallback:
                    chosen = "dsp"
                else:
                    raise RuntimeError(
                        "No ML transcription backend installed in this worker environment. "
                        "Install `basic-pitch`, `yourmt3`, or `sheetsage` in a dedicated venv "
                        "and set TRANSCRIBER_PYTHON, or pass backend='dsp' for zero-ML testing."
                    )

            note_backend = chosen
            if chosen == "sheetsage":
                s_notes, s_chords, s_bpm, s_beats = _transcribe_sheetsage(audio_path)
                if need_notes:
                    notes = s_notes
                if need_chords:
                    chords = s_chords
                if s_bpm is not None:
                    bpm = s_bpm
                if s_beats:
                    beats_sec = s_beats
            elif chosen == "basic_pitch":
                if need_notes:
                    notes = _transcribe_basic_pitch(audio_path)
                if need_chords:
                    chords = _transcribe_chords_dsp(mono, sr, beats_sec)
            elif chosen == "yourmt3":
                if need_notes:
                    notes = _transcribe_yourmt3(audio_path)
                if need_chords:
                    chords = _transcribe_chords_dsp(mono, sr, beats_sec)
            elif chosen == "dsp":
                if need_notes:
                    notes = _transcribe_notes_dsp(mono, sr)
                if need_chords:
                    chords = _transcribe_chords_dsp(mono, sr, beats_sec)
            else:
                raise ValueError(f"Unsupported transcriber backend: {chosen!r}")

        _cleanup_gpu()
        print(
            json.dumps(
                {
                    "ok": True,
                    "bpm": bpm,
                    "beats_sec": beats_sec,
                    "notes": notes,
                    "chords": chords,
                    "metadata": {
                        "beat_backend": beat_backend,
                        "note_backend": note_backend,
                        "sample_rate": sr,
                        "duration_sec": round(len(mono) / float(sr), 4),
                    },
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
