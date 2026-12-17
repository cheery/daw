#!/usr/bin/env python3
"""Isolated subprocess worker for stem separation (BS-RoFormer / audio-separator, Demucs, or DSP).

Protocol: reads one JSON line from stdin, writes one JSON line to stdout.
Logs/progress remain on stderr.
"""
from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np

_STEM_ALIASES: dict[str, str] = {
    "vocals": "lead_vocal",
    "vocal": "lead_vocal",
    "lead_vocal": "lead_vocal",
    "lead_vocals": "lead_vocal",
    "backing_vocals": "backing_vocal",
    "drums": "drums",
    "drum": "drums",
    "bass": "bass",
    "guitar": "guitar",
    "piano": "keys",
    "keys": "keys",
    "keyboard": "keys",
    "other": "other",
    "instrumental": "other",
    "no_vocals": "other",
    "accompaniment": "other",
}


def _normalize_role(raw_name: str) -> str:
    cleaned = raw_name.strip().lower()
    if cleaned in _STEM_ALIASES:
        return _STEM_ALIASES[cleaned]
    for token, role in _STEM_ALIASES.items():
        if f"({token})" in cleaned or f"_{token}" in cleaned or cleaned.endswith(token):
            return role
    return "other"


def _read_stereo_f32(path: Path) -> tuple[np.ndarray, int]:
    if importlib.util.find_spec("soundfile") is not None:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.shape[1] == 1:
            data = np.repeat(data, 2, axis=1)
        return np.ascontiguousarray(data[:, :2], dtype=np.float32), int(sr)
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
        if nch == 1:
            arr = np.repeat(arr, 2, axis=1)
        return np.ascontiguousarray(arr[:, :2], dtype=np.float32), int(sr)
    if shutil.which("ffmpeg"):
        sr = 48000
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "pipe:1"],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2).copy(), sr
    raise RuntimeError(f"Cannot decode {path.name}; install soundfile or ffmpeg")


def _write_wav_pcm24(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    scaled = np.clip(np.round(arr.astype(np.float64) * 8388608.0), -8388608, 8388607).astype(np.int32)
    raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def _smooth_band_mask(freqs: np.ndarray, lo: float | None, hi: float | None, width: float = 40.0) -> np.ndarray:
    mask = np.ones_like(freqs, dtype=np.float32)
    if lo is not None:
        w = max(10.0, min(width, lo * 0.4))
        t = np.clip((freqs - (lo - w)) / (2.0 * w), 0.0, 1.0)
        mask *= (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    if hi is not None:
        w = max(10.0, min(width, hi * 0.25))
        t = np.clip(((hi + w) - freqs) / (2.0 * w), 0.0, 1.0)
        mask *= (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)
    return mask


def _separate_dsp(audio_path: Path, output_dir: Path, requested_stems: list[str] | None) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministic zero-ML spectral/mid-side splitter with exact sum reconstruction."""
    audio, sr = _read_stereo_f32(audio_path)
    n = len(audio)
    if n == 0:
        raise ValueError("Input audio is empty")

    # FFT per channel for zero-phase linear crossover splitting
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr))
    L_spec = np.fft.rfft(audio[:, 0])
    R_spec = np.fft.rfft(audio[:, 1])
    M_spec = 0.5 * (L_spec + R_spec)
    S_spec = 0.5 * (L_spec - R_spec)

    bass_m = _smooth_band_mask(freqs, None, 200.0, width=35.0)
    vocal_m = _smooth_band_mask(freqs, 260.0, 3400.0, width=60.0)
    high_m = _smooth_band_mask(freqs, 3400.0, None, width=150.0)

    def _to_stereo(ls: np.ndarray, rs: np.ndarray) -> np.ndarray:
        l_t = np.fft.irfft(ls, n=n).astype(np.float32)
        r_t = np.fft.irfft(rs, n=n).astype(np.float32)
        return np.stack([l_t, r_t], axis=-1)

    bass = _to_stereo(L_spec * bass_m, R_spec * bass_m)
    # Center-panned mid band -> lead_vocal; non-vocal mid energy -> keys
    vocal_band_m = M_spec * vocal_m * (1.0 - bass_m)
    lead_vocal = _to_stereo(vocal_band_m, vocal_band_m)
    drums = _to_stereo(L_spec * high_m, R_spec * high_m)
    keys = _to_stereo(S_spec * vocal_m * (1.0 - bass_m), -S_spec * vocal_m * (1.0 - bass_m))
    other = (audio - bass - lead_vocal - drums - keys).astype(np.float32)

    all_stems = {
        "lead_vocal": lead_vocal,
        "drums": drums,
        "bass": bass,
        "keys": keys,
        "other": other,
    }
    wanted = set(requested_stems) if requested_stems else set(all_stems.keys())
    out_paths: dict[str, str] = {}
    for role, stem_audio in all_stems.items():
        if role not in wanted:
            continue
        dest = output_dir / f"{role}.wav"
        _write_wav_pcm24(dest, stem_audio, sr)
        out_paths[role] = str(dest)
    return out_paths, {"backend": "dsp", "sample_rate": sr, "stems_count": len(out_paths)}


def _separate_audio_separator(
    audio_path: Path,
    output_dir: Path,
    model_name: str | None,
    requested_stems: list[str] | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    from audio_separator.separator import Separator  # type: ignore

    chosen_model = model_name or "htdemucs_6s.yaml"
    model_cache = Path.home() / ".cache" / "audio-separator-models"
    model_cache.mkdir(parents=True, exist_ok=True)
    with contextlib.redirect_stdout(sys.stderr):
        sep = Separator(
            model_file_dir=str(model_cache),
            output_dir=str(output_dir),
            output_format="FLAC",
            sample_rate=48000,
            use_soundfile=True,
        )
        sep.load_model(model_filename=chosen_model)
        produced = sep.separate(str(audio_path))
    wanted = set(requested_stems) if requested_stems else None
    out_paths: dict[str, str] = {}
    for item in produced:
        p = Path(item)
        if not p.is_absolute():
            p = output_dir / p
        role = _normalize_role(p.stem)
        if wanted is not None and role not in wanted:
            continue
        # Avoid silent overwrite if two outputs collapse to 'other'
        key = role if role not in out_paths else f"{role}_{len(out_paths)}"
        out_paths[key] = str(p)
    return out_paths, {"backend": "audio_separator", "model": chosen_model, "stems_count": len(out_paths)}


def _resolve_torch_device(device: str) -> str:
    if device != "auto":
        return device
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    import torch  # type: ignore

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _separate_demucs(
    audio_path: Path,
    output_dir: Path,
    model_name: str | None,
    device: str,
    requested_stems: list[str] | None,
) -> tuple[dict[str, str], dict[str, Any]]:
    import demucs.separate  # type: ignore

    chosen_model = model_name or "htdemucs_6s"
    resolved_dev = _resolve_torch_device(device)
    args = ["-n", chosen_model, "-d", resolved_dev, "-o", str(output_dir), str(audio_path)]
    demucs.separate.main(args)

    stem_dir = output_dir / chosen_model / audio_path.stem
    if not stem_dir.is_dir():
        candidates = [p for p in (output_dir / chosen_model).glob("*") if p.is_dir()]
        if not candidates:
            raise FileNotFoundError(f"Demucs produced no stem directory under {output_dir / chosen_model}")
        stem_dir = candidates[0]

    wanted = set(requested_stems) if requested_stems else None
    out_paths: dict[str, str] = {}
    for file in sorted(stem_dir.iterdir()):
        if file.suffix.lower() not in {".wav", ".flac", ".mp3"}:
            continue
        role = _normalize_role(file.stem)
        if wanted is not None and role not in wanted:
            continue
        out_paths[role] = str(file)
    return out_paths, {"backend": "demucs", "model": chosen_model, "device": resolved_dev, "stems_count": len(out_paths)}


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
        output_dir = Path(job["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        backend = str(job.get("backend", "auto"))
        model_name = job.get("model")
        device = str(job.get("device", "auto"))
        requested_stems = job.get("stems")
        allow_dsp_fallback = bool(job.get("allow_dsp_fallback", False))

        if backend == "auto":
            if importlib.util.find_spec("audio_separator") is not None:
                backend = "audio_separator"
            elif importlib.util.find_spec("demucs") is not None:
                backend = "demucs"
            elif allow_dsp_fallback:
                backend = "dsp"
            else:
                raise RuntimeError(
                    "No ML stem separator installed in this worker environment. "
                    "Install `audio-separator` (BS-RoFormer/HTDemucs) or `demucs` in a dedicated venv "
                    "and set SEPARATOR_PYTHON, or pass backend='dsp' for zero-ML testing."
                )

        if backend == "audio_separator":
            stems, meta = _separate_audio_separator(audio_path, output_dir, model_name, requested_stems)
        elif backend == "demucs":
            stems, meta = _separate_demucs(audio_path, output_dir, model_name, device, requested_stems)
        elif backend == "dsp":
            stems, meta = _separate_dsp(audio_path, output_dir, requested_stems)
        else:
            raise ValueError(f"Unsupported separator backend: {backend!r}")

        _cleanup_gpu()
        print(json.dumps({"ok": True, "stems": stems, "metadata": meta}, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
