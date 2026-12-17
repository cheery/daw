"""Timbre/voice identity locking adapter wrapping Seed-VC, RVC, or DSP cepstral transfer."""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from daw_core.protocols import RenderResult, TimbreRequest
from daw_core.store import read_audio_file
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "timbre_worker.py"
_REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_TIMBRE_CANDIDATES = (
    _REPO_ROOT / ".venvs" / "timbre" / "bin" / "python",
    Path("/home/henri/miniforge3/envs/seed-vc/bin/python3"),
    Path("/home/henri/miniforge3/envs/timbre/bin/python3"),
)


def resolve_timbre_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Python interpreter for the timbre locker worker."""
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("TIMBRE_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_TIMBRE_CANDIDATES:
        if cand.exists():
            return cand
    return Path(sys.executable)


class TimbreLockerAdapter:
    """TimbreLocker adapter converting source audio to match a track's reference anchor timbre."""

    name = "timbre_locker"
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
        self.python_executable = resolve_timbre_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.backend = backend
        self.allow_dsp_fallback = allow_dsp_fallback

    def match_timbre(self, req: TimbreRequest) -> RenderResult:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"Timbre worker Python interpreter not found at {self.python_executable}. "
                "Set TIMBRE_PYTHON or configure TimbreLockerAdapter(python_executable=...)."
            )

        backend = str(req.params.get("backend", self.backend))
        allow_dsp_fallback = bool(req.params.get("allow_dsp_fallback", self.allow_dsp_fallback))
        uses_gpu = backend != "dsp" and str(req.params.get("device", "auto")) != "cpu"

        with tempfile.TemporaryDirectory(prefix="daw-timbre-worker-") as tmpdir:
            out_wav = Path(tmpdir) / "matched.wav"
            spec = WorkerSpec(
                name="timbre_locker",
                command=[str(self.python_executable), str(self.worker_script)],
                requires_gpu=uses_gpu,
                estimated_vram_gb=6.0 if uses_gpu else 0.0,
            )
            payload = {
                "source_audio_path": str(Path(req.source_audio_path).resolve()),
                "anchor_audio_path": str(Path(req.anchor_audio_path).resolve()),
                "output_path": str(out_wav),
                "role": req.role,
                "backend": backend,
                "allow_dsp_fallback": allow_dsp_fallback,
                "params": dict(req.params),
            }
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            meta = dict(resp.get("metadata") or {})
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={"backend": meta.get("backend", backend), "role": req.role},
                extra_artifacts={"metadata": meta},
            )
