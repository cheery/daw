"""Pluggable adapters for daw-core."""
from __future__ import annotations

from pathlib import Path

from daw_core.protocols import AdapterRegistry
from daw_core.worker import WorkerManager

from .builtin_synth import BuiltinSynthAdapter
from .yue2 import YuE2Adapter, resolve_yue2_python

DEFAULT_YUE2_PYTHON = resolve_yue2_python()


def default_registry(
    *,
    worker_manager: WorkerManager | None = None,
    yue2_python: Path | str | None = None,
) -> AdapterRegistry:
    """Create an AdapterRegistry populated with builtin and configured local adapters."""
    wm = worker_manager or WorkerManager()
    reg = AdapterRegistry()
    reg.register_generator(BuiltinSynthAdapter())
    reg.register_generator(YuE2Adapter(worker_manager=wm, python_executable=resolve_yue2_python(yue2_python)))
    return reg


__all__ = ["BuiltinSynthAdapter", "YuE2Adapter", "default_registry", "resolve_yue2_python"]
