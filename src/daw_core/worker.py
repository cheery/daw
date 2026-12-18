"""Sequential local GPU job arbitration and isolated/persistent subprocess worker runner."""
from __future__ import annotations

import atexit
from collections import deque
from contextlib import contextmanager
import json
import os
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]


_GPU_LOCK_PATH = Path("/tmp/daw_gpu.lock")


@contextmanager
def _cross_process_gpu_lock() -> Iterator[None]:
    """Serialize GPU jobs across separate processes (e.g. daw-web + CLI) to prevent Arc/CUDA OOM."""
    if fcntl is None:
        yield
        return
    _GPU_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _GPU_LOCK_PATH.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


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


class _PersistentProcess:
    """Keeps a long-lived JSON-lines worker subprocess warm with a background stderr drainer."""

    def __init__(self, spec: WorkerSpec) -> None:
        self.spec = spec
        env = dict(os.environ)
        env.update(spec.env)
        self.proc = subprocess.Popen(
            spec.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            cwd=str(spec.cwd) if spec.cwd else None,
            env=env,
        )
        self.stderr_tail: deque[str] = deque(maxlen=120)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for line in self.proc.stderr:
                self.stderr_tail.append(line.rstrip("\n"))
        except Exception:  # noqa: BLE001
            pass

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.is_alive() or self.proc.stdin is None or self.proc.stdout is None:
            raise WorkerError(f"Persistent worker {self.spec.name!r} is not running")
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        try:
            self.proc.stdin.write(line)
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise WorkerError(
                f"Persistent worker {self.spec.name!r} closed stdin:\n" + "\n".join(self.stderr_tail)
            ) from exc

        result_holder: list[str] = []
        read_err: list[BaseException] = []

        def _read_line() -> None:
            try:
                assert self.proc.stdout is not None
                result_holder.append(self.proc.stdout.readline())
            except BaseException as exc:  # noqa: BLE001
                read_err.append(exc)

        reader = threading.Thread(target=_read_line, daemon=True)
        reader.start()
        reader.join(timeout=self.spec.timeout_sec)
        if reader.is_alive():
            self.close()
            raise WorkerError(
                f"Persistent worker {self.spec.name!r} timed out after {self.spec.timeout_sec}s"
            )
        if read_err:
            self.close()
            raise WorkerError(f"Persistent worker {self.spec.name!r} read error: {read_err[0]}")
        raw = result_holder[0] if result_holder else ""
        if not raw.strip():
            tail = "\n".join(self.stderr_tail)
            self.close()
            raise WorkerError(f"Persistent worker {self.spec.name!r} exited unexpectedly:\n{tail}")
        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            self.close()
            raise WorkerError(f"Persistent worker {self.spec.name!r} returned invalid JSON: {raw!r}") from exc
        if not isinstance(response, dict) or not response.get("ok", False):
            raise WorkerError(f"Worker {self.spec.name!r} reported failure: {response}")
        return response

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5.0)


class WorkerManager:
    """Runs isolated or warm persistent adapter workers with single-GPU mutual exclusion."""

    def __init__(self) -> None:
        self._gpu_lock = threading.Lock()
        self._persistent: dict[tuple[str, tuple[str, ...]], _PersistentProcess] = {}
        atexit.register(self.close)

    def _evict_other_gpu_workers(self, keep_key: tuple[str, tuple[str, ...]] | None = None) -> None:
        for key in list(self._persistent.keys()):
            if key == keep_key:
                continue
            proc = self._persistent[key]
            if proc.spec.requires_gpu:
                proc.close()
                self._persistent.pop(key, None)

    def close(self) -> None:
        for proc in list(self._persistent.values()):
            proc.close()
        self._persistent.clear()

    def run_once(self, spec: WorkerSpec, payload: dict[str, Any]) -> dict[str, Any]:
        if spec.requires_gpu:
            with self._gpu_lock, _cross_process_gpu_lock():
                self._evict_other_gpu_workers(keep_key=None)
                return self._exec(spec, payload)
        return self._exec(spec, payload)

    def run_persistent(self, spec: WorkerSpec, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a job against a warm persistent worker process (restarting cleanly on crash)."""
        key = (spec.name, tuple(spec.command))
        if spec.requires_gpu:
            with self._gpu_lock, _cross_process_gpu_lock():
                return self._run_persistent_locked(key, spec, payload)
        return self._run_persistent_locked(key, spec, payload)

    def _run_persistent_locked(
        self, key: tuple[str, tuple[str, ...]], spec: WorkerSpec, payload: dict[str, Any]
    ) -> dict[str, Any]:
        if spec.requires_gpu:
            self._evict_other_gpu_workers(keep_key=key)
        worker = self._persistent.get(key)
        if worker is None or not worker.is_alive():
            if worker is not None:
                worker.close()
            worker = _PersistentProcess(spec)
            self._persistent[key] = worker
        try:
            return worker.request(payload)
        except WorkerError:
            # If the worker died mid-call, drop it from cache so next call starts fresh
            if not worker.is_alive():
                worker.close()
                self._persistent.pop(key, None)
            raise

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
