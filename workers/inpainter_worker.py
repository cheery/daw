#!/usr/bin/env python3
"""Isolated subprocess worker for localized audio/lyric inpainting (ACE-Step, VampNet, or DSP).

Protocol: reads one JSON line from stdin, writes one JSON line to stdout.
Logs/progress remain on stderr.
"""
from __future__ import annotations

import contextlib
import gc
import hashlib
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


def _inpaint_dsp(
    base_audio_path: Path,
    mask_start_sec: float,
    mask_end_sec: float,
    output_path: Path,
    *,
    prompt: str,
    lyrics: str,
    seed: int,
) -> dict[str, Any]:
    """Deterministic zero-ML repainting fallback for CPU tests.

    Synthesizes a prompt/lyrics/seed-conditioned harmonic phrase inside [mask_start_sec, mask_end_sec)
    while leaving audio strictly outside the mask bit-identical.
    """
    base, sr = _read_stereo_f32(base_audio_path)
    n = len(base)
    s0 = max(0, min(n, int(round(mask_start_sec * sr))))
    s1 = max(s0, min(n, int(round(mask_end_sec * sr))))
    if s1 <= s0:
        raise ValueError(f"Empty inpaint mask [{mask_start_sec}, {mask_end_sec}) for audio length {n / sr:.3f}s")

    # Estimate surrounding RMS level so the regenerated region matches loudness
    ctx_parts = []
    if s0 > 0:
        ctx_parts.append(base[:s0])
    if s1 < n:
        ctx_parts.append(base[s1:])
    if ctx_parts:
        ctx = np.concatenate(ctx_parts, axis=0)
        target_rms = float(np.sqrt(np.mean(ctx * ctx)))
    else:
        target_rms = float(np.sqrt(np.mean(base[s0:s1] * base[s0:s1])))
    target_rms = max(0.08, min(0.35, target_rms if target_rms > 1e-4 else 0.18))

    # Derive deterministic musical phrase pitches from (seed, prompt, lyrics)
    digest = hashlib.sha256(f"{seed}|{prompt}|{lyrics}".encode("utf-8")).digest()
    scale = [0, 2, 4, 5, 7, 9, 11, 12]
    root_midi = 57 + (digest[0] % 7)  # A3..Eb4
    n_notes = max(2, min(8, len(lyrics.split()) if lyrics.strip() else 4))
    reg_len = s1 - s0
    patch = np.zeros((reg_len, 2), dtype=np.float32)

    seg_len = max(1, reg_len // n_notes)
    t_all = np.arange(reg_len, dtype=np.float32) / float(sr)
    for idx in range(n_notes):
        a = idx * seg_len
        b = reg_len if idx == n_notes - 1 else min(reg_len, (idx + 1) * seg_len)
        midi = root_midi + scale[digest[(idx + 1) % len(digest)] % len(scale)]
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        seg_t = t_all[a:b] - t_all[a]
        dur = max(1e-4, (b - a) / float(sr))
        # Smooth vocal-like harmonic envelope with light vibrato
        vib = 1.0 + 0.004 * np.sin(2.0 * math.pi * 5.2 * seg_t)
        phase = 2.0 * math.pi * freq * np.cumsum(vib) / float(sr)
        wave_sig = (
            0.60 * np.sin(phase)
            + 0.25 * np.sin(2.0 * phase)
            + 0.12 * np.sin(3.0 * phase)
            + 0.05 * np.sin(4.0 * phase)
        ).astype(np.float32)
        env = np.sin(np.clip(seg_t / dur, 0.0, 1.0) * math.pi) ** 0.35
        mono = (wave_sig * env).astype(np.float32)
        patch[a:b, 0] = mono
        patch[a:b, 1] = mono * 0.96

    cur_rms = float(np.sqrt(np.mean(patch * patch)))
    if cur_rms > 1e-6:
        patch *= target_rms / cur_rms

    out = base.copy()
    out[s0:s1] = np.clip(patch, -1.0, 1.0)
    _write_wav_pcm24(output_path, out, sr)
    return {"backend": "dsp", "sample_rate": sr, "mask_samples": [s0, s1], "seed": seed}


def _inpaint_ace_step(
    base_audio_path: Path,
    mask_start_sec: float,
    mask_end_sec: float,
    output_path: Path,
    *,
    prompt: str,
    lyrics: str,
    seed: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    with contextlib.redirect_stdout(sys.stderr):
        if importlib.util.find_spec("acestep.handler") is not None:
            # ACE-Step 1.5 native handler + generate_music (repaint / cover / lego / text2music)
            import torch  # type: ignore
            from acestep.handler import AceStepHandler  # type: ignore
            from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

            project_root = str(
                params.get("project_root")
                or (Path(__file__).resolve().parents[1] / ".venvs" / "repos" / "ACE-Step-1.5")
            )
            task_type = str(params.get("task_type", "repaint")).strip().lower()
            default_model = "acestep-v15-xl-base" if task_type in ("lego", "extract", "complete") else "acestep-v15-turbo"
            config_path = str(params.get("config_path") or default_model)
            is_turbo = "turbo" in config_path.lower()

            device = str(params.get("device", "auto"))
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch, "xpu") and torch.xpu.is_available():
                    device = "xpu"
                else:
                    device = "cpu"

            default_steps = 8 if is_turbo else 50
            infer_step = int(params.get("infer_step", params.get("inference_steps", default_steps)))
            guidance_scale = float(params.get("guidance_scale", 7.0))
            shift = float(params.get("shift", 1.0))
            use_adg = bool(params.get("use_adg", not is_turbo))
            audio_cover_strength = float(params.get("audio_cover_strength", 0.55))
            track_name = str(params.get("track_name", "")).strip().upper()
            vocal_language = str(params.get("vocal_language", "fi" if lyrics.strip() else "unknown")).strip() or "unknown"
            instrumental = bool(params.get("instrumental", not bool(lyrics.strip())))
            if instrumental and not lyrics.strip():
                lyrics = "[Instrumental]"
                vocal_language = "unknown"

            instruction = str(params.get("instruction", "")).strip()
            if not instruction:
                if task_type == "repaint":
                    instruction = "Repaint the mask area based on the given conditions:"
                elif task_type == "cover":
                    instruction = "Generate audio semantic tokens based on the given conditions:"
                elif task_type == "lego":
                    instruction = (
                        f"Generate the {track_name} track based on the audio context:"
                        if track_name
                        else "Generate the track based on the audio context:"
                    )
                else:
                    instruction = "Fill the audio semantic mask based on the given conditions:"

            dit_handler = AceStepHandler()
            status_msg, ok = dit_handler.initialize_service(
                project_root=project_root,
                config_path=config_path,
                device=device,
                use_flash_attention=False,
                compile_model=False,
            )
            if not ok:
                raise RuntimeError(f"ACE-Step 1.5 initialize_service failed: {status_msg}")

            base_arr, base_sr = _read_stereo_f32(base_audio_path)
            base_dur = float(len(base_arr)) / float(max(1, base_sr))

            bpm_val = params.get("bpm")
            bpm_int = int(round(float(bpm_val))) if bpm_val is not None else None
            keyscale = str(params.get("keyscale", "") or "")
            timesig = str(params.get("timesignature", "4") or "4")

            gen_kwargs: dict[str, Any] = {
                "task_type": task_type,
                "instruction": instruction,
                "caption": prompt,
                "lyrics": lyrics,
                "instrumental": instrumental,
                "vocal_language": vocal_language,
                "bpm": bpm_int,
                "keyscale": keyscale,
                "timesignature": timesig,
                "duration": base_dur,
                "inference_steps": infer_step,
                "guidance_scale": guidance_scale,
                "use_adg": use_adg if not is_turbo else False,
                "shift": shift,
                "seed": int(seed),
                "thinking": False,
            }
            if task_type in ("repaint", "cover", "lego", "extract", "complete"):
                gen_kwargs["src_audio"] = str(base_audio_path)
            if task_type == "repaint":
                gen_kwargs["repainting_start"] = float(mask_start_sec)
                gen_kwargs["repainting_end"] = float(mask_end_sec)
            elif task_type == "lego":
                gen_kwargs["repainting_start"] = 0.0
                gen_kwargs["repainting_end"] = base_dur
            elif task_type == "cover":
                gen_kwargs["audio_cover_strength"] = audio_cover_strength

            gen_params = GenerationParams(**gen_kwargs)
            gen_cfg = GenerationConfig(
                batch_size=1,
                use_random_seed=False,
                seeds=[int(seed)],
                audio_format="wav",
            )
            result = generate_music(
                dit_handler,
                llm_handler=None,
                params=gen_params,
                config=gen_cfg,
                save_dir=str(output_path.parent),
            )
            if not result.success or not result.audios:
                raise RuntimeError(f"ACE-Step 1.5 {task_type} failed: {result.error or result.status_message}")
            produced = Path(result.audios[0]["path"])
            if produced.resolve() != output_path.resolve():
                shutil.copyfile(produced, output_path)
            return {
                "backend": "ace_step",
                "version": "1.5",
                "task_type": task_type,
                "config_path": config_path,
                "device": device,
                "infer_step": infer_step,
                "seed": seed,
            }

        # Legacy ACE-Step 1.0 API fallback
        from acestep.pipeline_ace_step import ACEStepPipeline  # type: ignore

        checkpoint_dir = params.get("checkpoint_dir", "")
        pipe = ACEStepPipeline(checkpoint_dir=checkpoint_dir or None)
        retake_variance = float(params.get("retake_variance", 0.7))
        infer_step = int(params.get("infer_step", 27))
        guidance_scale = float(params.get("guidance_scale", 15.0))
        pipe(
            task="repaint",
            prompt=prompt,
            lyrics=lyrics,
            src_audio_path=str(base_audio_path),
            repaint_start=float(mask_start_sec),
            repaint_end=float(mask_end_sec),
            retake_variance=retake_variance,
            infer_step=infer_step,
            guidance_scale=guidance_scale,
            manual_seeds=[int(seed)],
            save_path=str(output_path),
        )
        return {
            "backend": "ace_step",
            "version": "1.0",
            "retake_variance": retake_variance,
            "infer_step": infer_step,
            "seed": seed,
        }


def _inpaint_vampnet(
    base_audio_path: Path,
    mask_start_sec: float,
    mask_end_sec: float,
    output_path: Path,
    *,
    seed: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    import audiotools as at  # type: ignore
    import vampnet  # type: ignore

    interface = vampnet.interface.Interface.default()
    sig = at.AudioSignal(str(base_audio_path))
    z = interface.encode(sig)
    total_sec = max(1e-3, sig.signal_duration)
    mask = interface.build_mask(
        z,
        sig,
        prefix_s=max(0.0, float(mask_start_sec)),
        suffix_s=max(0.0, float(total_sec - mask_end_sec)),
        periodic_prompt=int(params.get("periodic_prompt", 0)),
    )
    zv, _ = interface.vamp(z, mask, seed=int(seed), return_mask=True)
    out_sig = interface.decode(zv)
    out_sig.write(str(output_path))
    return {"backend": "vampnet", "seed": seed}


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
        base_audio_path = Path(job["base_audio_path"])
        if not base_audio_path.is_file():
            raise FileNotFoundError(f"Base audio not found: {base_audio_path}")
        output_path = Path(job["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)

        mask_start_sec = float(job["mask_start_sec"])
        mask_end_sec = float(job["mask_end_sec"])
        prompt = str(job.get("prompt", ""))
        lyrics = str(job.get("lyrics", ""))
        seed = int(job.get("seed", 42))
        backend = str(job.get("backend", "auto"))
        allow_dsp_fallback = bool(job.get("allow_dsp_fallback", False))
        params = dict(job.get("params") or {})

        if backend == "auto":
            if importlib.util.find_spec("acestep") is not None:
                backend = "ace_step"
            elif importlib.util.find_spec("vampnet") is not None:
                backend = "vampnet"
            elif allow_dsp_fallback:
                backend = "dsp"
            else:
                raise RuntimeError(
                    "No ML audio inpainter installed in this worker environment. "
                    "Install `ace-step` (`acestep`) or `vampnet` in a dedicated venv and set INPAINTER_PYTHON, "
                    "or pass backend='dsp' for zero-ML CPU testing."
                )

        if backend == "ace_step":
            meta = _inpaint_ace_step(
                base_audio_path, mask_start_sec, mask_end_sec, output_path, prompt=prompt, lyrics=lyrics, seed=seed, params=params
            )
        elif backend == "vampnet":
            meta = _inpaint_vampnet(
                base_audio_path, mask_start_sec, mask_end_sec, output_path, seed=seed, params=params
            )
        elif backend == "dsp":
            meta = _inpaint_dsp(
                base_audio_path, mask_start_sec, mask_end_sec, output_path, prompt=prompt, lyrics=lyrics, seed=seed
            )
        else:
            raise ValueError(f"Unsupported inpainter backend: {backend!r}")

        _cleanup_gpu()
        print(json.dumps({"ok": True, "audio_path": str(output_path), "metadata": meta}, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
