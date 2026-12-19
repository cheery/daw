"""daw-core GeneratorAdapter wrapping the trained ACE-Step 1.5 LoRA Super-Instrument."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from daw_core.grid import BeatGrid
from daw_core.protocols import GenerateRequest, RenderResult
from daw_core.store import read_audio_file, write_audio_file
from daw_core.worker import WorkerManager, WorkerSpec

from . import SUPER_INSTRUMENT_INSTRUCTION
from .guide_synth import notes_from_daw_events, render_notes_to_guide

_REPO_ROOT = Path(__file__).resolve().parents[2]
_WORKER_SCRIPT = _REPO_ROOT / "workers" / "super_instrument_worker.py"
_DEFAULT_PYTHON_CANDIDATES = (
    _REPO_ROOT / ".venvs" / "inpainter" / "bin" / "python",
    Path("/home/henri/miniforge3/envs/acestep/bin/python3"),
)
_DEFAULT_VOCAL_LORA_CANDIDATES = (
    _REPO_ROOT / "loras" / "stage5_fi_vocal_xl",
    _REPO_ROOT / "loras" / "stage4_fi_xl",
    _REPO_ROOT / "loras" / "stage4_fi_xl_blend50",
)
_DEFAULT_LORA_CANDIDATES = (
    _REPO_ROOT / "loras" / "stage2_xl_super",
    _REPO_ROOT / "loras" / "stage2_turbo_super",
    _REPO_ROOT / "loras" / "stage4_fi_xl",
    _REPO_ROOT / "loras" / "stage4_fi_xl_blend50",
    _REPO_ROOT / "loras" / "stage3_fi_xl",
    _REPO_ROOT / "loras" / "stage3_fi_xl_blend50",
    _REPO_ROOT / "loras" / "stage3_fi_turbo",
    _REPO_ROOT / "loras" / "stage2_super",
    _REPO_ROOT / "loras" / "stage1_super",
    _REPO_ROOT / "loras" / "stage0_urmp",
)


def infer_config_path_from_lora(lora_path: Path | str | None, default: str = "acestep-v15-base") -> str:
    """Infer the matching ACE-Step base checkpoint name (2B vs 4B XL) from a LoRA's `adapter_config.json`."""
    if not lora_path:
        return default
    cfg_file = Path(lora_path) / "adapter_config.json"
    if not cfg_file.is_file():
        return default
    try:
        meta = json.loads(cfg_file.read_text(encoding="utf-8"))
        base = str(meta.get("base_model_name_or_path") or "").lower()
        for variant in ("acestep-v15-xl-base", "acestep-v15-xl-sft", "acestep-v15-xl-turbo", "acestep-v15-base", "acestep-v15-sft", "acestep-v15-turbo"):
            if variant in base:
                return variant
    except Exception:
        pass
    return default


def resolve_default_lora(explicit: Path | str | None = None, *, prefer_vocal: bool = False) -> str | None:
    if explicit is not None:
        return str(explicit)
    env_override = os.environ.get("SUPER_INSTRUMENT_LORA")
    if env_override:
        return env_override
    cands = (_DEFAULT_VOCAL_LORA_CANDIDATES + _DEFAULT_LORA_CANDIDATES) if prefer_vocal else _DEFAULT_LORA_CANDIDATES
    for cand in cands:
        if (cand / "adapter_config.json").is_file():
            return str(cand)
    return None


def resolve_super_instrument_python(explicit: Path | str | None = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("SUPER_INSTRUMENT_PYTHON") or os.environ.get("INPAINTER_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_PYTHON_CANDIDATES:
        if cand.exists():
            return cand
    return Path(sys.executable)


def prepare_prefix_composite(
    guide_audio: np.ndarray,
    prefix_path: Path | str | None,
    *,
    sample_rate: int,
    max_prefix_sec: float = 5.0,
    take_tail: bool = True,
    min_rms: float = 0.002,
    min_prefix_sec: float = 0.5,
) -> tuple[np.ndarray, int, float]:
    """Optionally prepend a lossless real-audio prefix for `lego` Prefix-Inpaint continuation.

    Returns `(composite_audio, prefix_samples, prefix_duration_sec)`. When `prefix_path`
    is missing, silent, or shorter than `min_prefix_sec`, returns `(guide_audio, 0, 0.0)`.
    """
    if not prefix_path:
        return guide_audio, 0, 0.0
    p = Path(prefix_path)
    if not p.is_file():
        return guide_audio, 0, 0.0
    try:
        prefix_arr, _ = read_audio_file(p, target_sr=sample_rate)
    except Exception:
        return guide_audio, 0, 0.0
    if prefix_arr.ndim == 1:
        prefix_arr = np.stack([prefix_arr, prefix_arr], axis=-1)
    max_n = int(round(max(0.0, float(max_prefix_sec)) * sample_rate))
    if max_n > 0 and len(prefix_arr) > max_n:
        prefix_arr = prefix_arr[-max_n:] if take_tail else prefix_arr[:max_n]
    if len(prefix_arr) < int(round(min_prefix_sec * sample_rate)):
        return guide_audio, 0, 0.0
    rms = float(np.sqrt(np.mean(prefix_arr.astype(np.float64) ** 2)))
    if rms < min_rms:
        return guide_audio, 0, 0.0
    composite = np.concatenate([prefix_arr.astype(np.float32), guide_audio.astype(np.float32)], axis=0)
    return composite, int(len(prefix_arr)), float(len(prefix_arr)) / float(sample_rate)


class SuperInstrumentAdapter:
    """Two-input neural instrument: Input 1 (timbre ref + caption) + Input 2 (MIDI/Piano Roll + lyrics)."""

    name = "super_instrument"
    requires_gpu = True

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        python_executable: Path | str | None = None,
        worker_script: Path | str | None = None,
        default_lora_path: Path | str | None = None,
        backend: str = "ace_step",
    ) -> None:
        self.worker_manager = worker_manager or WorkerManager()
        self.python_executable = resolve_super_instrument_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.default_lora_path = resolve_default_lora(default_lora_path)
        self.backend = backend

    def generate(self, req: GenerateRequest) -> RenderResult:
        duration_sec = float(req.duration_samples) / float(max(1, req.sample_rate))
        beat_grid = BeatGrid(req.grid, ppq=req.ppq, sample_rate=req.sample_rate)
        offset_tick = beat_grid.bar_to_tick(req.start_bar)
        guide_notes = notes_from_daw_events(req.notes, beat_grid, offset_tick=offset_tick)
        guide_audio = render_notes_to_guide(guide_notes, duration_sec, sample_rate=req.sample_rate)

        backend = str(req.params.get("backend", self.backend))
        seed = req.seed if req.seed is not None else int(req.params.get("seed", 42))

        if backend == "guide_only":
            return RenderResult(
                audio=guide_audio,
                sample_rate=req.sample_rate,
                adapter=self.name,
                params={"backend": "guide_only", "notes_count": len(guide_notes)},
                seed=seed,
            )

        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"SuperInstrument Python interpreter not found at {self.python_executable}. "
                "Set SUPER_INSTRUMENT_PYTHON or INPAINTER_PYTHON."
            )

        lyrics_text = str(req.params.get("lyrics") or " ".join(l.text for l in req.lyrics)).strip()
        is_vocal_req = bool(lyrics_text) and lyrics_text != "[Instrumental]"
        lora_path = req.params.get("lora_path") or (
            resolve_default_lora(prefer_vocal=True) if is_vocal_req else self.default_lora_path
        )
        ref_audio = req.params.get("reference_audio") or (
            str(req.context_audio["anchor"]) if "anchor" in req.context_audio else None
        )
        caption = str(req.params.get("caption") or req.identity.prompt or f"solo expressive {req.role}")
        vocal_language = str(req.params.get("vocal_language", "fi" if lyrics_text else "unknown"))
        cfg_path = str(req.params.get("config_path") or infer_config_path_from_lora(lora_path))
        is_xl = "xl" in cfg_path.lower()
        is_turbo = "turbo" in cfg_path.lower()

        # Prefix-Inpaint continuation: prepend lossless real audio from pre_roll (or anchor if requested)
        # so ACE-Step `lego` locks exact synth patch / EQ / room acoustics across bar boundaries.
        use_prefix = bool(req.params.get("prefix_inpaint", True))
        prefix_source: Path | str | None = None
        prefix_take_tail = True
        if use_prefix:
            if req.params.get("prefix_audio"):
                prefix_source = str(req.params["prefix_audio"])
                prefix_take_tail = bool(req.params.get("prefix_take_tail", True))
            elif "pre_roll" in req.context_audio:
                prefix_source = req.context_audio["pre_roll"]
                prefix_take_tail = True
            elif req.params.get("prefix_from_anchor", False) and ref_audio:
                prefix_source = ref_audio
                prefix_take_tail = False

        composite_guide, prefix_samples, prefix_sec = prepare_prefix_composite(
            guide_audio,
            prefix_source,
            sample_rate=req.sample_rate,
            max_prefix_sec=float(req.params.get("prefix_max_sec", 5.0)),
            take_tail=prefix_take_tail,
        )

        # Smart defaults validated on Stage 5 Dual-LoRA (4B XL) & 2B Turbo:
        # - Turbo uses 8 distilled steps, shift=3.0, CFG=1.0 (no double forward pass).
        # - 4B XL vocals use 32 steps, 0.82 decoder scale, 1.0 lyric encoder scale, CFG=2.6.
        default_lora_scale = 0.82 if ((is_xl or is_turbo) and is_vocal_req) else 1.0
        default_cfg = 1.0 if is_turbo else (2.6 if (is_xl and is_vocal_req) else (2.5 if (ref_audio or prefix_samples > 0) else 2.0))
        default_steps = 8 if is_turbo else (32 if (is_xl and is_vocal_req) else 24)
        default_shift = 3.0 if (is_xl or is_turbo) else 1.0

        bpm_val = 120.0
        for te in sorted(req.grid.tempo_events, key=lambda e: e.tick):
            if te.tick <= offset_tick:
                bpm_val = float(te.bpm)
            else:
                break
        if req.grid.tempo_events and offset_tick < min(e.tick for e in req.grid.tempo_events):
            bpm_val = float(req.grid.tempo_events[0].bpm)

        with tempfile.TemporaryDirectory(prefix="daw-super-inst-") as tmpdir:
            tmp = Path(tmpdir)
            guide_wav = tmp / "guide.wav"
            out_wav = tmp / "output.wav"
            write_audio_file(guide_wav, composite_guide, req.sample_rate)

            use_warm = (
                bool(req.params.get("persistent_worker", True))
                and hasattr(self.worker_manager, "run_persistent")
                and (self.worker_script.resolve() == _WORKER_SCRIPT.resolve())
            )
            cmd = [str(self.python_executable), str(self.worker_script)] + (["--serve"] if use_warm else [])
            spec = WorkerSpec(
                name="super_instrument",
                command=cmd,
                requires_gpu=str(req.params.get("device", "auto")) != "cpu",
                estimated_vram_gb=6.0 if is_turbo else 10.0,
            )
            payload: dict[str, Any] = {
                "guide_audio_path": str(guide_wav),
                "output_path": str(out_wav),
                "reference_audio_path": str(ref_audio) if ref_audio else None,
                "repainting_start": float(prefix_sec),
                "repainting_end": float(prefix_sec + duration_sec),
                "prefix_samples": int(prefix_samples),
                "target_samples": int(req.duration_samples),
                "lora_path": str(lora_path) if lora_path else None,
                "lora_scale": float(req.params.get("lora_scale", default_lora_scale)),
                "lyric_lora_scale": float(req.params.get("lyric_lora_scale", 1.0)),
                "instruction": str(req.params.get("instruction", SUPER_INSTRUMENT_INSTRUCTION)),
                "caption": caption,
                "lyrics": lyrics_text or "[Instrumental]",
                "vocal_language": vocal_language,
                "bpm": int(round(bpm_val)),
                "keyscale": str(req.params.get("keyscale") or req.grid.key or ""),
                "config_path": cfg_path,
                "device": str(req.params.get("device", "auto")),
                "steps": int(req.params.get("steps", default_steps)),
                "shift": float(req.params.get("shift", default_shift)),
                "guidance_scale": float(req.params.get("guidance_scale", default_cfg)),
                "seed": seed,
            }
            resp = (
                self.worker_manager.run_persistent(spec, payload)
                if use_warm
                else self.worker_manager.run_once(spec, payload)
            )
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "backend": "ace_step",
                    "config_path": cfg_path,
                    "lora_path": payload["lora_path"],
                    "lora_scale": payload["lora_scale"],
                    "steps": payload["steps"],
                    "guidance_scale": payload["guidance_scale"],
                    "prefix_inpaint": prefix_samples > 0,
                    "prefix_sec": round(prefix_sec, 3),
                    "caption": caption,
                    "notes_count": len(guide_notes),
                },
                seed=seed,
                extra_artifacts={"metadata": resp.get("metadata", {})},
            )
