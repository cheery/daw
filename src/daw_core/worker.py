"""Sequential local GPU job arbitration and isolated subprocess worker runner."""
from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkerSpec:
    """Launch specification for an isolated adapter worker (e.g., per-model venv)."""

    name: str
    command: list[str]
    requires_gpu: bool = True
    estimated_vram_gb: float = 0.0
    cwd: Path | None = None
    env: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 1800.0


class WorkerError(RuntimeError):
    """Raised when an isolated worker process fails or returns an error payload."""


class WorkerManager:
    """Runs isolated adapter workers with single-GPU mutual exclusion.

    Each invocation runs in a fresh subprocess by default so CUDA memory is guaranteed
    to be returned to the OS before the next GPU adapter starts.
    """

    def __init__(self) -> None:
        self._gpu_lock = threading.Lock()

    def run_once(self, spec: WorkerSpec, payload: dict[str, Any]) -> dict[str, Any]:
        if spec.requires_gpu:
            with self._gpu_lock:
                return self._exec(spec, payload)
        return self._exec(spec, payload)

    def _exec(self, spec: WorkerSpec, payload: dict[str, Any]) -> dict[str, Any]:
        env = dict(os.environ)
        env.update(spec.env)
        request_line = json.dumps(payload, ensure_ascii=False) + "\n"
        proc = subprocess.run(
            spec.command,
            input=request_line,
            text=True,
            capture_output=True,
            cwd=str(spec.cwd) if spec.cwd else None,
            env=env,
            timeout=spec.timeout_sec,
            check=False,
        )
        if proc.returncode != 0:
            raise WorkerError(
                f"Worker {spec.name!r} exited with code {proc.returncode}:\n{proc.stderr.strip() or proc.stdout.strip()}"
            )
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            raise WorkerError(f"Worker {spec.name!r} returned empty stdout; stderr: {proc.stderr.strip()}")
        try:
            response = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise WorkerError(f"Worker {spec.name!r} returned invalid JSON: {lines[-1]!r}") from exc
        if not isinstance(response, dict) or not response.get("ok", False):
            raise WorkerError(f"Worker {spec.name!r} reported failure: {response}")
        return response
