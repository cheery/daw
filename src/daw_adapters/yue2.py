"""YuE2 generator & planner adapter driving a local YuE2 installation via the isolated worker protocol."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from daw_core.grid import BeatGrid, export_yue2_abc
from daw_core.protocols import GenerateRequest, PlanResult, RenderResult
from daw_core.store import read_audio_file
from daw_core.worker import WorkerManager, WorkerSpec

_WORKER_SCRIPT = Path(__file__).resolve().parents[2] / "workers" / "yue2_worker.py"

_DEFAULT_YUE2_CANDIDATES = (
    Path("/home/henri/YuE/.venv/bin/python"),
    Path("/home/henri/miniforge3/envs/YuE/bin/python3"),
    Path("/home/henri/miniforge3/envs/YuE/bin/python"),
)


def _has_yue2_site_package(python_exe: Path) -> bool:
    """Return True if the Python environment containing `python_exe` has `yue2` installed."""
    env_root = python_exe.parent.parent
    lib_dir = env_root / "lib"
    if not lib_dir.is_dir():
        return False
    return any(lib_dir.glob("python*/site-packages/yue2*"))


def resolve_yue2_python(explicit: Path | str | None = None) -> Path:
    """Resolve the Python interpreter for YuE2, honoring YUE2_PYTHON and checking installed envs."""
    if explicit is not None:
        return Path(explicit)
    env_override = os.environ.get("YUE2_PYTHON")
    if env_override:
        return Path(env_override)
    for cand in _DEFAULT_YUE2_CANDIDATES:
        if cand.exists() and _has_yue2_site_package(cand):
            return cand
    for cand in _DEFAULT_YUE2_CANDIDATES:
        if cand.exists():
            return cand
    return _DEFAULT_YUE2_CANDIDATES[0]


class YuE2Adapter:
    """Generator & Planner adapter wrapping YuE2 in its own isolated Python environment."""

    name = "yue2"
    requires_gpu = True

    def __init__(
        self,
        *,
        worker_manager: WorkerManager | None = None,
        python_executable: Path | str | None = None,
        worker_script: Path | str | None = None,
        model: str = "m-a-p/YuE2-3B",
        vae: str = "m-a-p/YuE2-Vae",
        low_vram: bool = False,
    ) -> None:
        self.worker_manager = worker_manager or WorkerManager()
        self.python_executable = resolve_yue2_python(python_executable)
        self.worker_script = Path(worker_script) if worker_script is not None else _WORKER_SCRIPT
        self.model = model
        self.vae = vae
        self.low_vram = low_vram

    def _build_worker_job(
        self,
        req: GenerateRequest,
        *,
        action: str,
        out_dir: Path,
    ) -> tuple[WorkerSpec, dict[str, Any], dict[str, Any]]:
        if not self.python_executable.exists():
            raise FileNotFoundError(
                f"YuE2 Python interpreter not found at {self.python_executable}. "
                "Set YUE2_PYTHON or configure YuE2Adapter(python_executable=...)."
            )

        cot = str(req.params.get("cot", "full"))
        if action == "plan" and cot == "off":
            raise ValueError("YuE2 action='plan' requires cot='full' or cot='melody'")

        beat_grid = BeatGrid(req.grid, req.ppq, req.sample_rate)
        abc_text: str | None = None
        if action == "plan":
            # Only forward an existing ABC during planning if explicitly requested;
            # otherwise omit `abc` so YuE2 actually generates a new symbolic score.abc.
            if req.params.get("use_provided_abc", False):
                abc_text = req.abc or (str(req.params["abc"]) if req.params.get("abc") else None)
        else:
            abc_text = req.abc or (str(req.params["abc"]) if req.params.get("abc") else None)
            if abc_text is None and cot != "off" and (req.notes or req.chords):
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
            if cot == "off":
                abc_text = None

        bpm = int(round(req.grid.tempo_events[0].bpm))
        default_style = f"{req.role}, key {req.grid.key}, {bpm} BPM"
        style = str(req.params.get("style") or req.identity.prompt or default_style)
        lyrics = str(req.params.get("lyrics") or " ".join(l.text for l in req.lyrics))
        seed = req.seed if req.seed is not None else int(req.params.get("seed", 831001))

        spec = WorkerSpec(
            name="yue2",
            command=[str(self.python_executable), str(self.worker_script)],
            requires_gpu=True,
            estimated_vram_gb=20.0,
        )
        request_body: dict[str, Any] = {
            "id": req.track_id,
            "style": style,
            "lyrics": lyrics,
            "cot": cot,
            "seed": seed,
        }
        if abc_text:
            request_body["abc"] = abc_text
        if "cfg_scale" in req.params:
            request_body["cfg_scale"] = req.params["cfg_scale"]

        payload: dict[str, Any] = {
            "action": action,
            "output_dir": str(out_dir),
            "model": str(req.params.get("model", self.model)),
            "vae": str(req.params.get("vae", self.vae)),
            "low_vram": bool(req.params.get("low_vram", self.low_vram)),
            "device": str(req.params.get("device", "auto")),
            "request": request_body,
        }
        if "local_files_only" in req.params:
            payload["local_files_only"] = bool(req.params["local_files_only"])
        if "abc_sampling" in req.params:
            payload["abc_sampling"] = dict(req.params["abc_sampling"])
        if "semantic_sampling" in req.params:
            payload["semantic_sampling"] = dict(req.params["semantic_sampling"])

        meta = {
            "style": style,
            "lyrics": lyrics,
            "cot": cot,
            "model": payload["model"],
            "seed": seed,
            "used_provided_abc": bool(abc_text),
        }
        return spec, payload, meta

    def plan(self, req: GenerateRequest) -> PlanResult:
        """Request a symbolic ABC plan (`score.abc`) without synthesizing audio."""
        with tempfile.TemporaryDirectory(prefix="daw-yue2-plan-") as tmpdir:
            out_dir = Path(tmpdir) / "plan"
            spec, payload, meta = self._build_worker_job(req, action="plan", out_dir=out_dir)
            resp = self.worker_manager.run_once(spec, payload)
            abc = resp.get("abc")
            if abc is None and resp.get("score_path"):
                score_path = Path(resp["score_path"])
                if score_path.is_file():
                    abc = score_path.read_text(encoding="utf-8")
            return PlanResult(
                abc=abc,
                adapter=self.name,
                params={
                    "style": meta["style"],
                    "cot": meta["cot"],
                    "model": meta["model"],
                    "action": "plan",
                },
                seed=meta["seed"],
                truncated=bool(resp.get("truncated", False)),
                extra_artifacts={"timing": resp.get("timing")},
            )

    def generate(self, req: GenerateRequest) -> RenderResult:
        """Render stereo audio (optionally driven by a previously planned/edited ABC score)."""
        save_raw_dir = req.params.get("save_raw_dir")
        if save_raw_dir:
            out_dir = Path(save_raw_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            spec, payload, meta = self._build_worker_job(req, action="generate", out_dir=out_dir)
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "style": meta["style"],
                    "cot": meta["cot"],
                    "model": meta["model"],
                    "truncated": resp.get("truncated"),
                    "used_provided_abc": meta["used_provided_abc"],
                    "raw_output_dir": str(out_dir),
                },
                seed=meta["seed"],
                extra_artifacts={"abc": resp.get("abc"), "timing": resp.get("timing"), "audio_path": resp["audio_path"]},
            )

        with tempfile.TemporaryDirectory(prefix="daw-yue2-") as tmpdir:
            out_dir = Path(tmpdir) / "run"
            spec, payload, meta = self._build_worker_job(req, action="generate", out_dir=out_dir)
            resp = self.worker_manager.run_once(spec, payload)
            audio, sr = read_audio_file(Path(resp["audio_path"]), target_sr=req.sample_rate)
            return RenderResult(
                audio=audio,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "style": meta["style"],
                    "cot": meta["cot"],
                    "model": meta["model"],
                    "truncated": resp.get("truncated"),
                    "used_provided_abc": meta["used_provided_abc"],
                },
                seed=meta["seed"],
                extra_artifacts={"abc": resp.get("abc"), "timing": resp.get("timing")},
            )
