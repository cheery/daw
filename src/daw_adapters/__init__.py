"""Pluggable adapters for daw-core."""
from __future__ import annotations

import os
from pathlib import Path

from daw_core.protocols import AdapterRegistry
from daw_core.worker import WorkerManager

from .builtin_synth import BuiltinSynthAdapter
from .yue2 import YuE2Adapter

DEFAULT_YUE2_PYTHON = Path(os.environ.get("YUE2_PYTHON", "/home/henri/YuE/.venv/bin/python"))


def default_registry(
    *,
    worker_manager: WorkerManager | None = None,
    yue2_python: Path | str | None = None,
) -> AdapterRegistry:
    """Create an AdapterRegistry populated with builtin and configured local adapters."""
    wm = worker_manager or WorkerManager()
    reg = AdapterRegistry()
    reg.register_generator(BuiltinSynthAdapter())
    reg.register_generator(YuE2Adapter(worker_manager=wm, python_executable=yue2_python or DEFAULT_YUE2_PYTHON))
    return reg


__all__ = ["BuiltinSynthAdapter", "YuE2Adapter", "default_registry"]
