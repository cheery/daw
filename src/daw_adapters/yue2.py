"""YuE2 generator adapter driving /home/henri/YuE/.venv via the isolated worker protocol."""
from __future__ import annotations

import tempfile
from pathlib import Path

from daw_core.grid import BeatGrid, export_yue2_abc
from daw_core.protocols import GenerateRequest, RenderResult
from daw_core.store import read_audio_file
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "yue2_worker.py"


class YuE2Adapter:
    """Generator adapter wrapping YuE2 in its own isolated Python environment."""

    name = "yue2"
    requires_gpu = True

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        python_executable: Path | str = "/home/henri/YuE/.venv/bin/python",
        model: str = "m-a-p/YuE2-3B",
        vae: str = "m-a-p/YuE2-Vae",
        low_vram: bool = False,
    ) -> None:
        self.worker_manager = worker_manager or WorkerManager()
        self.python_executable = Path(python_executable)
        self.model = model
        self.vae = vae
        self.low_vram = low_vram

    def generate(self, req: GenerateRequest) -> RenderResult:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"YuE2 Python interpreter not found at {self.python_executable}. "
                "Set YUE2_PYTHON or configure YuE2Adapter(python_executable=...)."
            )

        beat_grid = BeatGrid(req.grid, req.ppq, req.sample_rate)
        abc_text = req.abc
        if abc_text is None and (req.notes or req.chords):
            vocal_notes = req.notes if req.role in {"lead_vocal", "backing_vocal"} else []
            ins_notes = req.notes if req.role not in {"lead_vocal", "backing_vocal"} else []
            abc_text = export_yue2_abc(
                beat_grid,
                start_bar=req.start_bar,
                end_bar=req.end_bar,
                vocal_notes=vocal_notes,
                ins_notes=ins_notes,
                include_chords=bool(req.chords),
            )

        style = str(req.params.get("style") or req.identity.prompt or f"{req.role}, {int(round(req.grid.tempo_events[0].bpm))} BPM")
        lyrics = str(req.params.get("lyrics") or " ".join(l.text for l in req.lyrics))
        cot = str(req.params.get("cot", "full" if abc_text else "full"))
        seed = req.seed if req.seed is not None else int(req.params.get("seed", 831001))

        with tempfile.TemporaryDirectory(prefix="daw-yue2-") as tmpdir:
            out_dir = Path(tmpdir) / "run"
            spec = WorkerSpec(
                name="yue2",
                command=[str(self.python_executable), str(_WORKER_SCRIPT)],
                requires_gpu=True,
                estimated_vram_gb=20.0,
            )
            payload = {
                "action": "generate",
                "output_dir": str(out_dir),
                "model": str(req.params.get("model", self.model)),
                "vae": str(req.params.get("vae", self.vae)),
                "low_vram": bool(req.params.get("low_vram", self.low_vram)),
                "device": str(req.params.get("device", "auto")),
                "request": {
                    "id": req.track_id,
                    "style": style,
                    "lyrics": lyrics,
                    "cot": cot,
                    "seed": seed,
                    **({"abc": abc_text} if abc_text else {}),
                    **({"cfg_scale": req.params["cfg_scale"]} if "cfg_scale" in req.params else {}),
                },
            }
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={"style": style, "cot": cot, "model": payload["model"], "truncated": resp.get("truncated")},
                seed=seed,
                extra_artifacts={"abc": resp.get("abc")},
            )
