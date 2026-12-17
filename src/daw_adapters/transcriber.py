"""Audio transcription Analyzer adapter (beat tracking + Basic Pitch / YourMT3+ / SheetSage2 / DSP)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daw_core.grid import BeatGrid
from daw_core.protocols import AnalyzeRequest, AnalyzeResult
from daw_core.schema import DEFAULT_PPQ, DEFAULT_SAMPLE_RATE, ChordEvent, Grid, NoteEvent, TempoEvent
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "transcriber_worker.py"
_REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_TRANSCRIBER_CANDIDATES = (
    _REPO_ROOT / ".venvs" / "transcriber" / "bin" / "python",
    Path("/home/henri/miniforge3/envs/transcriber/bin/python3"),
    Path("/home/henri/miniforge3/envs/transcriber/bin/python"),
)


def resolve_transcriber_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Python interpreter for the transcriber worker."""
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("TRANSCRIBER_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_TRANSCRIBER_CANDIDATES:
        if cand.exists():
            return cand
    return Path(sys.executable)


def _quantize_tick(tick: int, step: int) -> int:
    if step <= 1:
        return max(0, tick)
    return max(0, int(round(tick / float(step))) * step)


class TranscriberAdapter:
    """Analyzer adapter extracting beats, notes, and chords via an isolated subprocess worker."""

    name = "transcriber"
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
        self.python_executable = resolve_transcriber_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.backend = backend
        self.allow_dsp_fallback = allow_dsp_fallback

    def analyze(self, req: AnalyzeRequest) -> AnalyzeResult:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"Transcriber Python interpreter not found at {self.python_executable}. "
                "Set TRANSCRIBER_PYTHON or configure TranscriberAdapter(python_executable=...)."
            )

        backend = str(req.params.get("backend", self.backend))
        allow_dsp_fallback = bool(req.params.get("allow_dsp_fallback", self.allow_dsp_fallback))
        role = str(req.params.get("role", "other"))
        device = str(req.params.get("device", "auto"))

        uses_gpu = backend != "dsp" and device != "cpu" and any(t in {"notes", "chords", "abc"} for t in req.tasks)
        spec = WorkerSpec(
            name="transcriber",
            command=[str(self.python_executable), str(self.worker_script)],
            requires_gpu=uses_gpu,
            estimated_vram_gb=4.0 if uses_gpu else 0.0,
        )
        payload = {
            "audio_path": str(Path(req.audio_path).resolve()),
            "tasks": list(req.tasks),
            "backend": backend,
            "role": role,
            "device": device,
            "allow_dsp_fallback": allow_dsp_fallback,
            "min_bpm": float(req.params.get("min_bpm", 60.0)),
            "max_bpm": float(req.params.get("max_bpm", 180.0)),
        }
        resp = self.worker_manager.run_once(spec, payload)

        detected_bpm = float(resp["bpm"]) if resp.get("bpm") is not None else None
        beats_sec = [float(t) for t in resp.get("beats_sec", [])]

        # Resolve BeatGrid for converting seconds -> ticks
        beat_grid = req.params.get("beat_grid")
        if not isinstance(beat_grid, BeatGrid):
            ppq = int(req.params.get("ppq", DEFAULT_PPQ))
            sr = int(req.params.get("sample_rate", DEFAULT_SAMPLE_RATE))
            grid_bpm = float(req.params.get("bpm") or detected_bpm or 120.0)
            beat_grid = BeatGrid(Grid(tempo_events=[TempoEvent(0, grid_bpm)]), ppq=ppq, sample_rate=sr)

        quantize_subdiv = int(req.params.get("quantize_subdiv", 16))  # 1/16 note default (0 disables)
        q_step = max(1, (beat_grid.ppq * 4) // quantize_subdiv) if quantize_subdiv > 0 else 1
        tick_offset = int(req.params.get("tick_offset", 0))
        id_prefix = str(req.params.get("note_id_prefix", role))

        notes: list[NoteEvent] = []
        for idx, raw_n in enumerate(resp.get("notes", [])):
            t0 = _quantize_tick(beat_grid.seconds_to_tick(max(0.0, float(raw_n["start_sec"]))), q_step)
            t1 = _quantize_tick(beat_grid.seconds_to_tick(max(0.0, float(raw_n["end_sec"]))), q_step)
            dur = max(q_step, t1 - t0)
            pitch = max(0, min(127, int(raw_n["pitch"])))
            vel = max(1, min(127, int(raw_n.get("velocity", 96))))
            notes.append(
                NoteEvent(
                    id=f"{id_prefix}-n{idx + 1}",
                    start_tick=tick_offset + t0,
                    duration_ticks=dur,
                    pitch=pitch,
                    velocity=vel,
                )
            )

        chords: list[ChordEvent] = []
        seen_chord_ticks: set[int] = set()
        for raw_c in resp.get("chords", []):
            ct = tick_offset + _quantize_tick(beat_grid.seconds_to_tick(max(0.0, float(raw_c["time_sec"]))), beat_grid.ppq)
            if ct in seen_chord_ticks:
                continue
            seen_chord_ticks.add(ct)
            chords.append(ChordEvent(tick=ct, symbol=str(raw_c["symbol"])))

        meta = dict(resp.get("metadata") or {})
        meta["beats_sec"] = beats_sec
        return AnalyzeResult(
            adapter=self.name,
            bpm=detected_bpm,
            notes=notes,
            chords=chords,
            abc=resp.get("abc"),
            metadata=meta,
        )
