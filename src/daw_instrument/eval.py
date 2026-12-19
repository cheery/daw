"""Local evaluation utilities and CLI for testing trained `daw-instrument` LoRAs on Intel Arc XPU."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from daw_core.store import read_audio_file, write_audio_file

from . import SUPER_INSTRUMENT_INSTRUCTION
from .guide_synth import (
    GuideNote,
    extract_f0_rms,
    render_midi_file_to_guide,
    render_notes_to_guide,
)


def measure_pitch_fidelity(
    guide_audio: np.ndarray,
    generated_audio: np.ndarray,
    sample_rate: int = 48000,
    *,
    fmin: float = 65.0,
    fmax: float = 1400.0,
) -> dict[str, float]:
    """Compare F0 pitch trajectories of the neutral guide and generated stem."""
    f0_g, _ = extract_f0_rms(guide_audio, sample_rate, fmin=fmin, fmax=fmax)
    f0_y, _ = extract_f0_rms(generated_audio, sample_rate, fmin=fmin, fmax=fmax)
    n = min(len(f0_g), len(f0_y))
    if n == 0:
        return {"voiced_frames": 0.0, "within_1_semitone": 0.0, "within_1_semitone_octave_folded": 0.0, "median_cents_err": 999.0}

    g = f0_g[:n]
    y = f0_y[:n]
    both = (g > 25.0) & (y > 25.0)
    n_both = int(np.sum(both))
    if n_both < 3:
        return {
            "voiced_frames": float(n_both),
            "within_1_semitone": 0.0,
            "within_1_semitone_octave_folded": 0.0,
            "median_cents_err": 999.0,
        }

    cents_raw = np.abs(1200.0 * np.log2(y[both] / g[both]))
    # Octave-folded error in [0, 600] cents (distinguishes octave shift vs wrong pitch class)
    cents_mod = np.mod(cents_raw, 1200.0)
    cents_folded = np.minimum(cents_mod, 1200.0 - cents_mod)
    return {
        "voiced_frames": float(n_both),
        "within_1_semitone": round(float(np.mean(cents_raw < 100.0)), 4),
        "within_1_semitone_octave_folded": round(float(np.mean(cents_folded < 100.0)), 4),
        "median_cents_err": round(float(np.median(cents_raw)), 2),
    }


def _compute_chroma_frames(
    audio: np.ndarray,
    sample_rate: int = 48000,
    *,
    hop_sec: float = 0.08,
    win_sec: float = 0.16,
    fmin: float = 40.0,
    fmax: float = 4000.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-dependency 12-bin STFT chroma matrix `[n_frames, 12]` + frame RMS `[n_frames]`."""
    arr = np.asarray(audio, dtype=np.float32)
    mono = arr.mean(axis=1) if arr.ndim == 2 else arr
    hop = max(1, int(round(hop_sec * sample_rate)))
    win = max(hop, int(round(win_sec * sample_rate)))
    n_fft = 1 << int(np.ceil(np.log2(win)))
    n_frames = max(1, 1 + max(0, len(mono) - win) // hop)
    hann = np.hanning(win).astype(np.float64)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    valid = (freqs >= fmin) & (freqs <= fmax)
    valid_idx = np.where(valid)[0]
    midi_bins = np.round(69.0 + 12.0 * np.log2(freqs[valid_idx] / 440.0)).astype(np.int32)
    pc_bins = np.mod(midi_bins, 12)

    chroma = np.zeros((n_frames, 12), dtype=np.float32)
    rms = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s0 = i * hop
        seg = mono[s0 : s0 + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        seg64 = seg.astype(np.float64)
        rms[i] = float(np.sqrt(np.mean(seg64 * seg64)))
        if rms[i] < 1e-4:
            continue
        mag = np.abs(np.fft.rfft(seg64 * hann, n=n_fft))[valid_idx]
        # Log-compressed energy per pitch class (robust across timbres & overtones)
        power = np.log1p(10.0 * mag)
        np.add.at(chroma[i], pc_bins, power.astype(np.float32))
        norm = float(np.linalg.norm(chroma[i]))
        if norm > 1e-8:
            chroma[i] /= norm
    return chroma, rms


def measure_chroma_fidelity(
    guide_audio: np.ndarray,
    generated_audio: np.ndarray,
    sample_rate: int = 48000,
    *,
    hop_sec: float = 0.08,
    win_sec: float = 0.16,
) -> dict[str, float]:
    """Polyphonic harmony/chord fidelity via 12-bin chroma cosine similarity against the guide audio."""
    cg, rg = _compute_chroma_frames(guide_audio, sample_rate, hop_sec=hop_sec, win_sec=win_sec)
    cy, ry = _compute_chroma_frames(generated_audio, sample_rate, hop_sec=hop_sec, win_sec=win_sec)
    n = min(len(cg), len(cy))
    if n == 0:
        return {"active_frames": 0.0, "chroma_cosine": 0.0, "top_pc_in_guide_top4": 0.0}

    max_rg = float(np.max(rg[:n])) + 1e-8
    active = (rg[:n] > 0.04 * max_rg) & (ry[:n] > 1e-4)
    n_act = int(np.sum(active))
    if n_act < 3:
        return {"active_frames": float(n_act), "chroma_cosine": 0.0, "top_pc_in_guide_top4": 0.0}

    cg_a = cg[:n][active]
    cy_a = cy[:n][active]
    cos_vals = np.sum(cg_a * cy_a, axis=1)
    top_gen = np.argmax(cy_a, axis=1)
    top4_guide = np.argsort(cg_a, axis=1)[:, -4:]
    top_hit = np.mean([int(top_gen[i] in top4_guide[i]) for i in range(n_act)])
    return {
        "active_frames": float(n_act),
        "chroma_cosine": round(float(np.mean(cos_vals)), 4),
        "top_pc_in_guide_top4": round(float(top_hit), 4),
    }


def render_local_xpu_eval(
    *,
    lora_path: Path | str | None,
    midi_path: Path | str | None,
    reference_audio: Path | str | None,
    caption: str,
    output_path: Path | str,
    lyrics: str = "[Instrumental]",
    vocal_language: str = "unknown",
    duration_sec: float = 16.0,
    lora_scale: float = 1.0,
    config_path: str | None = None,
    device: str = "auto",
    steps: int = 40,
    guidance_scale: float = 2.0,
    seed: int = 1234,
) -> dict[str, Any]:
    """Run local ACE-Step 1.5 + optional LoRA inference on Intel Arc XPU and measure F0 pitch fidelity."""
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from .adapter import infer_config_path_from_lora

    if not config_path:
        config_path = infer_config_path_from_lora(lora_path)

    repo_root = str(Path(__file__).resolve().parents[2] / ".venvs" / "repos" / "ACE-Step-1.5")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = "xpu"
        else:
            device = "cpu"

    if midi_path is not None:
        guide = render_midi_file_to_guide(midi_path, duration_sec=duration_sec, sample_rate=48000)
    else:
        # Default Stage 0 unseen lyrical A-minor test melody
        default_notes = [
            GuideNote(0.0, 1.0, 69, 0.8), GuideNote(1.0, 1.5, 72, 0.85), GuideNote(1.5, 2.0, 76, 0.9),
            GuideNote(2.0, 3.0, 74, 0.85), GuideNote(3.0, 4.0, 72, 0.75),
            GuideNote(4.0, 5.0, 71, 0.8), GuideNote(5.0, 6.0, 69, 0.8), GuideNote(6.0, 7.8, 64, 0.85),
            GuideNote(8.0, 9.0, 65, 0.82), GuideNote(9.0, 10.0, 69, 0.88), GuideNote(10.0, 11.0, 72, 0.92),
            GuideNote(11.0, 12.0, 76, 0.95), GuideNote(12.0, 13.0, 74, 0.85),
            GuideNote(13.0, 14.0, 72, 0.82), GuideNote(14.0, 15.8, 69, 0.85),
        ]
        guide = render_notes_to_guide(default_notes, duration_sec, sample_rate=48000)

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=repo_root,
        config_path=config_path,
        device=device,
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step init failed: {msg}")

    if lora_path is not None:
        load_msg = dit.load_lora(str(lora_path))
        if hasattr(dit, "set_lora_scale") and abs(lora_scale - 1.0) > 1e-4:
            dit.set_lora_scale(float(lora_scale))
        print(f"[eval] LoRA: {load_msg}", flush=True)

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="daw-inst-eval-") as tmpdir:
        tmp = Path(tmpdir)
        guide_wav = tmp / "guide.wav"
        write_audio_file(guide_wav, guide, 48000)

        t0 = time.perf_counter()
        instrumental = vocal_language == "unknown" or lyrics.strip() in ("", "[Instrumental]")
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(guide_wav),
            reference_audio=str(reference_audio) if reference_audio else None,
            repainting_start=0.0,
            repainting_end=float(len(guide)) / 48000.0,
            caption=caption,
            lyrics=lyrics,
            instrumental=instrumental,
            vocal_language=vocal_language,
            duration=float(len(guide)) / 48000.0,
            inference_steps=steps,
            guidance_scale=guidance_scale,
            use_adg=True,
            shift=3.0 if "xl" in config_path.lower() else 1.0,
            seed=seed,
            thinking=False,
        )
        cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="flac")
        res = generate_music(dit, llm_handler=None, params=params, config=cfg, save_dir=str(tmp))
        dt = time.perf_counter() - t0
        if not (res.success and res.audios):
            raise RuntimeError(f"Generation failed: {res.error or res.status_message}")
        shutil.copyfile(res.audios[0]["path"], out_p)

    gen_audio, _ = read_audio_file(out_p, target_sr=48000)
    fidelity = measure_pitch_fidelity(guide, gen_audio, 48000)
    return {"output": str(out_p), "elapsed_sec": round(dt, 2), "device": device, "pitch_fidelity": fidelity}


def normalize_finnish_text(text: str) -> str:
    """Normalize Finnish lyrics / ASR transcript for fair Character Error Rate (CER) comparison."""
    import re

    # Strip section tags like [Verse], [Chorus], [Spoken Word]
    cleaned = re.sub(r"\[[^\]]*\]", " ", str(text or ""))
    cleaned = cleaned.lower()
    # Keep Finnish letters (a-z, ä, ö, å) and collapse whitespace
    cleaned = re.sub(r"[^a-zäöå]+", " ", cleaned).strip()
    return re.sub(r"\s+", " ", cleaned)


def compute_finnish_cer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute Levenshtein Character Error Rate (CER) preserving Finnish `ä/ö/å` distinctions."""
    ref = normalize_finnish_text(reference)
    hyp = normalize_finnish_text(hypothesis)
    if not ref:
        return {"cer": 0.0 if not hyp else 1.0, "ref": ref, "hyp": hyp, "edits": len(hyp), "ref_chars": 0}
    n, m = len(ref), len(hyp)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        rc = ref[i - 1]
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    edits = int(prev[m])
    return {
        "cer": round(float(edits) / float(n), 4),
        "ref": ref,
        "hyp": hyp,
        "edits": edits,
        "ref_chars": n,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained daw-instrument LoRA locally on Intel Arc XPU")
    parser.add_argument("--lora", type=Path, default=None, help="Path to trained PEFT LoRA adapter directory")
    parser.add_argument("--midi", type=Path, default=None, help="Optional input MIDI file (defaults to 16s test melody)")
    parser.add_argument("--ref", type=Path, default=None, help="Optional 5-10s timbre reference audio")
    parser.add_argument("--caption", type=str, default="solo expressive acoustic violin, bowed strings only")
    parser.add_argument("--lyrics", type=str, default="[Instrumental]")
    parser.add_argument("--lang", type=str, default="unknown")
    parser.add_argument("--duration", type=float, default=16.0)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    rep = render_local_xpu_eval(
        lora_path=args.lora,
        midi_path=args.midi,
        reference_audio=args.ref,
        caption=args.caption,
        output_path=args.out,
        lyrics=args.lyrics,
        vocal_language=args.lang,
        duration_sec=args.duration,
        lora_scale=args.scale,
        steps=args.steps,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
