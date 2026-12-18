"""daw-core GeneratorAdapter wrapping the trained ACE-Step 1.5 LoRA Super-Instrument."""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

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
_DEFAULT_LORA_CANDIDATES = (
    _REPO_ROOT / "loras" / "stage2_xl_super",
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


def resolve_default_lora(explicit: Path | str | None = None) -> str | None:
    if explicit is not None:
        return str(explicit)
    env_override = os.environ.get("SUPER_INSTRUMENT_LORA")
    if env_override:
        return env_override
    for cand in _DEFAULT_LORA_CANDIDATES:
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

        lora_path = req.params.get("lora_path") or self.default_lora_path
        ref_audio = req.params.get("reference_audio") or (
            str(req.context_audio["anchor"]) if "anchor" in req.context_audio else None
        )
        caption = str(req.params.get("caption") or req.identity.prompt or f"solo expressive {req.role}")
        lyrics_text = str(req.params.get("lyrics") or " ".join(l.text for l in req.lyrics)).strip()
        vocal_language = str(req.params.get("vocal_language", "fi" if lyrics_text else "unknown"))

        with tempfile.TemporaryDirectory(prefix="daw-super-inst-") as tmpdir:
            tmp = Path(tmpdir)
            guide_wav = tmp / "guide.wav"
            out_wav = tmp / "output.wav"
            write_audio_file(guide_wav, guide_audio, req.sample_rate)

            spec = WorkerSpec(
                name="super_instrument",
                command=[str(self.python_executable), str(self.worker_script)],
                requires_gpu=str(req.params.get("device", "auto")) != "cpu",
                estimated_vram_gb=10.0,
            )
            cfg_path = str(req.params.get("config_path") or infer_config_path_from_lora(lora_path))
            payload: dict[str, Any] = {
                "guide_audio_path": str(guide_wav),
                "output_path": str(out_wav),
                "reference_audio_path": str(ref_audio) if ref_audio else None,
                "lora_path": str(lora_path) if lora_path else None,
                "lora_scale": float(req.params.get("lora_scale", 1.0)),
                "instruction": str(req.params.get("instruction", SUPER_INSTRUMENT_INSTRUCTION)),
                "caption": caption,
                "lyrics": lyrics_text or "[Instrumental]",
                "vocal_language": vocal_language,
                "config_path": cfg_path,
                "device": str(req.params.get("device", "auto")),
                "steps": int(req.params.get("steps", 40)),
                "guidance_scale": float(req.params.get("guidance_scale", 2.0)),
                "seed": seed,
            }
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "backend": "ace_step",
                    "lora_path": payload["lora_path"],
                    "caption": caption,
                    "notes_count": len(guide_notes),
                },
                seed=seed,
                extra_artifacts={"metadata": resp.get("metadata", {})},
            )
