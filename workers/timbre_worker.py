#!/usr/bin/env python3
"""Isolated subprocess worker for singer/instrument timbre locking (Seed-VC, RVC, or DSP).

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


def _mean_log_envelope(mono: np.ndarray, n_fft: int = 2048, hop: int = 512, cepstral_order: int = 36) -> np.ndarray:
    """Compute smooth cepstral log-magnitude spectral envelope across active frames."""
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(mono) - n_fft) // hop
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + n_fft]
        if float(np.sqrt(np.mean(seg * seg))) < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(seg * win)) + 1e-6
        acc += np.log(mag)
        count += 1
    if count == 0:
        return np.zeros(n_fft // 2 + 1, dtype=np.float32)
    mean_log = acc / float(count)
    # Low-pass in cepstral domain for smooth formant/timbre envelope
    cep = np.fft.irfft(mean_log, n=n_fft)
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1:cepstral_order] = 1.0
    lifter[n_fft - cepstral_order + 1 :] = 1.0
    smooth_log = np.fft.rfft(cep * lifter, n=n_fft).real
    return smooth_log.astype(np.float32)


def _match_timbre_dsp(source_path: Path, anchor_path: Path, output_path: Path, *, strength: float = 0.85) -> dict[str, Any]:
    """Zero-ML cepstral spectral-envelope (formant/timbre) transfer from anchor onto source."""
    src, sr_src = _read_stereo_f32(source_path)
    anc, _ = _read_stereo_f32(anchor_path)
    n = len(src)
    if n == 0:
        _write_wav_pcm24(output_path, src, sr_src)
        return {"backend": "dsp", "sample_rate": sr_src}

    n_fft = 2048
    hop = 512
    src_env = _mean_log_envelope(np.mean(src, axis=1), n_fft=n_fft, hop=hop)
    anc_env = _mean_log_envelope(np.mean(anc, axis=1), n_fft=n_fft, hop=hop)

    # Bounded transfer curve (prevents extreme boosting of silent noise bins)
    log_gain = np.clip((anc_env - src_env) * float(strength), -2.5, 2.5)
    transfer = np.exp(log_gain).astype(np.float32)

    win = np.hanning(n_fft).astype(np.float32)
    pad = n_fft
    out = np.zeros((n, 2), dtype=np.float32)
    for ch in range(2):
        x = np.pad(src[:, ch], (pad, pad))
        y = np.zeros_like(x)
        wsum = np.zeros_like(x)
        for pos in range(0, len(x) - n_fft + 1, hop):
            frame = x[pos : pos + n_fft] * win
            spec = np.fft.rfft(frame)
            y_frame = np.fft.irfft(spec * transfer, n=n_fft).astype(np.float32) * win
            y[pos : pos + n_fft] += y_frame
            wsum[pos : pos + n_fft] += win * win
        valid = wsum > 1e-8
        y[valid] /= wsum[valid]
        out[:, ch] = y[pad : pad + n]

    # Match overall RMS loudness toward anchor (gently blended) while preventing clipping
    src_rms = float(np.sqrt(np.mean(src * src)))
    anc_rms = float(np.sqrt(np.mean(anc * anc)))
    out_rms = float(np.sqrt(np.mean(out * out)))
    target_rms = 0.5 * src_rms + 0.5 * anc_rms if anc_rms > 1e-4 else src_rms
    if out_rms > 1e-6 and target_rms > 1e-6:
        out *= target_rms / out_rms
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out *= 0.98 / peak

    _write_wav_pcm24(output_path, out, sr_src)
    return {"backend": "dsp", "sample_rate": sr_src, "strength": float(strength)}


def _match_timbre_seed_vc(
    source_path: Path,
    anchor_path: Path,
    output_path: Path,
    *,
    role: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    import torch  # type: ignore

    # PyTorch 2.16+ removed torch.jit.script; seed-vc uses it as an optional decorator
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn  # type: ignore[attr-defined]

    from seed_vc_wrapper import SeedVCWrapper  # type: ignore

    req_dev = str(params.get("device", "auto"))
    if req_dev == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            dev = torch.device("xpu")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        dev = torch.device(req_dev)

    f0_condition = bool(params.get("f0_condition", role in {"lead_vocal", "backing_vocal"}))
    diffusion_steps = int(params.get("diffusion_steps", 25))
    pitch_shift = int(params.get("pitch_shift", params.get("semi_tone_shift", 0)))
    auto_f0_adjust = bool(params.get("auto_f0_adjust", True))
    sr_out = 44100 if f0_condition else 22050

    with contextlib.redirect_stdout(sys.stderr):
        wrapper = SeedVCWrapper(device=dev)
        res = wrapper.convert_voice(
            source=str(source_path),
            target=str(anchor_path),
            diffusion_steps=diffusion_steps,
            f0_condition=f0_condition,
            auto_f0_adjust=auto_f0_adjust,
            pitch_shift=pitch_shift,
            stream_output=False,
        )
        # SeedVCWrapper.convert_voice is a generator function even when stream_output=False
        final_audio = None
        if hasattr(res, "__next__"):
            try:
                while True:
                    yielded = next(res)
                    if isinstance(yielded, tuple) and len(yielded) == 2 and yielded[1] is not None:
                        final_audio = yielded[1]
            except StopIteration as stop:
                if stop.value is not None:
                    final_audio = stop.value
        else:
            final_audio = res

    if isinstance(final_audio, tuple) and len(final_audio) == 2:
        sr_out, arr = int(final_audio[0]), np.asarray(final_audio[1], dtype=np.float32)
        _write_wav_pcm24(output_path, arr, sr_out)
    elif isinstance(final_audio, np.ndarray):
        _write_wav_pcm24(output_path, final_audio.astype(np.float32), sr_out)
    elif isinstance(final_audio, (str, Path)) and Path(final_audio).is_file():
        shutil.copyfile(final_audio, output_path)
    else:
        raise RuntimeError(f"Unexpected SeedVCWrapper.convert_voice return type: {type(final_audio).__name__}")
    return {
        "backend": "seed_vc",
        "device": str(dev),
        "diffusion_steps": diffusion_steps,
        "f0_condition": f0_condition,
        "sample_rate": sr_out,
    }


def _match_timbre_rvc(
    source_path: Path,
    anchor_path: Path,
    output_path: Path,
    *,
    params: dict[str, Any],
) -> dict[str, Any]:
    from rvc_python.infer import RVCInference  # type: ignore

    model_path = params.get("model_path")
    if not model_path:
        raise ValueError("RVC backend requires params['model_path'] pointing to a .pth voice model")
    rvc = RVCInference(device=str(params.get("device", "cuda:0")))
    rvc.load_model(str(model_path))
    rvc.infer_file(str(source_path), str(output_path))
    return {"backend": "rvc", "model_path": str(model_path), "anchor_path": str(anchor_path)}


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
        source_path = Path(job["source_audio_path"])
        anchor_path = Path(job["anchor_audio_path"])
        if not source_path.is_file():
            raise FileNotFoundError(f"Source audio not found: {source_path}")
        if not anchor_path.is_file():
            raise FileNotFoundError(f"Anchor audio not found: {anchor_path}")
        output_path = Path(job["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        role = str(job.get("role", "lead_vocal"))
        backend = str(job.get("backend", "auto"))
        allow_dsp_fallback = bool(job.get("allow_dsp_fallback", False))
        params = dict(job.get("params") or {})

        if backend == "auto":
            if importlib.util.find_spec("seed_vc_wrapper") is not None:
                backend = "seed_vc"
            elif importlib.util.find_spec("rvc_python") is not None:
                backend = "rvc"
            elif allow_dsp_fallback:
                backend = "dsp"
            else:
                raise RuntimeError(
                    "No ML timbre conversion backend installed in this worker environment. "
                    "Install `seed-vc` (`seed_vc_wrapper`) or `rvc-python` in a dedicated venv "
                    "and set TIMBRE_PYTHON, or pass backend='dsp' for zero-ML CPU testing."
                )

        if backend == "seed_vc":
            meta = _match_timbre_seed_vc(source_path, anchor_path, output_path, role=role, params=params)
        elif backend == "rvc":
            meta = _match_timbre_rvc(source_path, anchor_path, output_path, params=params)
        elif backend == "dsp":
            meta = _match_timbre_dsp(
                source_path, anchor_path, output_path, strength=float(params.get("strength", 0.85))
            )
        else:
            raise ValueError(f"Unsupported timbre backend: {backend!r}")

        _cleanup_gpu()
        print(json.dumps({"ok": True, "audio_path": str(output_path), "metadata": meta}, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
