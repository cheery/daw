"""Localized audio/lyric Inpainter adapter wrapping ACE-Step repaint, VampNet, or DSP."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from daw_core.protocols import InpaintRequest, RenderResult
from daw_core.store import read_audio_file
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "inpainter_worker.py"
_REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_INPAINTER_CANDIDATES = (
    _REPO_ROOT / ".venvs" / "inpainter" / "bin" / "python",
    Path("/home/henri/miniforge3/envs/acestep/bin/python3"),
    Path("/home/henri/miniforge3/envs/inpainter/bin/python3"),
)


def resolve_inpainter_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Python interpreter for the inpainter worker."""
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("INPAINTER_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_INPAINTER_CANDIDATES:
        if cand.exists():
            return cand
    return Path(sys.executable)


class InpainterAdapter:
    """Inpainter adapter driving ACE-Step repaint / VampNet / DSP in an isolated subprocess."""

    name = "inpainter"
    requires_gpu = True

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        python_executable: Path | str | None = None,
        worker_script: Path | str | None = None,
        backend: str = "auto",
        allow_dsp_fallback: bool = False,
    ) -> None:
        self.worker_manager = worker_manager or WorkerManager()
        self.python_executable = resolve_inpainter_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.backend = backend
        self.allow_dsp_fallback = allow_dsp_fallback

    def inpaint(self, req: InpaintRequest) -> RenderResult:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"Inpainter Python interpreter not found at {self.python_executable}. "
                "Set INPAINTER_PYTHON or configure InpainterAdapter(python_executable=...)."
            )

        backend = str(req.params.get("backend", self.backend))
        allow_dsp_fallback = bool(req.params.get("allow_dsp_fallback", self.allow_dsp_fallback))
        seed = req.seed if req.seed is not None else int(req.params.get("seed", 42))
        uses_gpu = backend != "dsp" and str(req.params.get("device", "auto")) != "cpu"

        with tempfile.TemporaryDirectory(prefix="daw-inpaint-worker-") as tmpdir:
            out_wav = Path(tmpdir) / "inpainted.wav"
            spec = WorkerSpec(
                name="inpainter",
                command=[str(self.python_executable), str(self.worker_script)],
                requires_gpu=uses_gpu,
                estimated_vram_gb=10.0 if uses_gpu else 0.0,
            )
            payload = {
                "base_audio_path": str(Path(req.base_audio_path).resolve()),
                "output_path": str(out_wav),
                "mask_start_sec": float(req.mask_start_sec),
                "mask_end_sec": float(req.mask_end_sec),
                "prompt": req.prompt,
                "lyrics": req.lyrics,
                "seed": seed,
                "backend": backend,
                "allow_dsp_fallback": allow_dsp_fallback,
                "context_stems": {k: str(Path(v).resolve()) for k, v in req.context_stems.items()},
                "params": dict(req.params),
            }
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            meta = dict(resp.get("metadata") or {})
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "backend": meta.get("backend", backend),
                    "prompt": req.prompt,
                    "lyrics": req.lyrics,
                    "mask_sec": [req.mask_start_sec, req.mask_end_sec],
                },
                seed=seed,
                extra_artifacts={"metadata": meta},
            )
