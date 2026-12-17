"""Stem separation Analyzer adapter wrapping BS-RoFormer (audio-separator), Demucs, or DSP."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from daw_core.protocols import AnalyzeRequest, AnalyzeResult
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "separator_worker.py"
_REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_SEPARATOR_CANDIDATES = (
    _REPO_ROOT / ".venvs" / "separator" / "bin" / "python",
    Path("/home/henri/miniforge3/envs/separator/bin/python3"),
    Path("/home/henri/miniforge3/envs/separator/bin/python"),
)


def resolve_separator_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Python interpreter for the stem separator worker."""
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("SEPARATOR_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_SEPARATOR_CANDIDATES:
        if cand.exists():
            return cand
    return Path(sys.executable)


class SeparatorAdapter:
    """Analyzer adapter splitting a stereo mix into canonical role stems in an isolated worker."""

    name = "separator"
    requires_gpu = True

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        python_executable: Path | str | None = None,
        worker_script: Path | str | None = None,
        backend: str = "auto",
        model: str | None = None,
        allow_dsp_fallback: bool = False,
    ) -> None:
        self.worker_manager = worker_manager or WorkerManager()
        self.python_executable = resolve_separator_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.backend = backend
        self.model = model
        self.allow_dsp_fallback = allow_dsp_fallback

    def analyze(self, req: AnalyzeRequest) -> AnalyzeResult:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"Separator Python interpreter not found at {self.python_executable}. "
                "Set SEPARATOR_PYTHON or configure SeparatorAdapter(python_executable=...)."
            )

        backend = str(req.params.get("backend", self.backend))
        model = req.params.get("model", self.model)
        device = str(req.params.get("device", "auto"))
        allow_dsp_fallback = bool(req.params.get("allow_dsp_fallback", self.allow_dsp_fallback))
        requested_stems = req.params.get("stems")

        out_dir_param = req.params.get("output_dir")
        if out_dir_param is not None:
            out_dir = Path(out_dir_param)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            out_dir = Path(tempfile.mkdtemp(prefix="daw-sep-"))

        uses_gpu = backend != "dsp" and device != "cpu"
        spec = WorkerSpec(
            name="separator",
            command=[str(self.python_executable), str(self.worker_script)],
            requires_gpu=uses_gpu,
            estimated_vram_gb=6.0 if uses_gpu else 0.0,
        )
        payload = {
            "audio_path": str(Path(req.audio_path).resolve()),
            "output_dir": str(out_dir.resolve()),
            "backend": backend,
            "model": model,
            "device": device,
            "stems": list(requested_stems) if requested_stems is not None else None,
            "allow_dsp_fallback": allow_dsp_fallback,
        }
        resp = self.worker_manager.run_once(spec, payload)
        stems = {str(role): Path(path) for role, path in resp.get("stems", {}).items()}
        meta = dict(resp.get("metadata") or {})
        meta["output_dir"] = str(out_dir)
        return AnalyzeResult(adapter=self.name, stems=stems, metadata=meta)
