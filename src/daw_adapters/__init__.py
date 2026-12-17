"""Pluggable adapters for daw-core."""
from __future__ import annotations

from pathlib import Path

from daw_core.protocols import AdapterRegistry
from daw_core.worker import WorkerManager

from .builtin_synth import BuiltinSynthAdapter
from .separator import SeparatorAdapter, resolve_separator_python
from .transcriber import TranscriberAdapter, resolve_transcriber_python
from .yue2 import YuE2Adapter, resolve_yue2_python

DEFAULT_YUE2_PYTHON = resolve_yue2_python()


def default_registry(
    *,
    worker_manager: WorkerManager | None = None,
    yue2_python: Path | str | None = None,
    separator_python: Path | str | None = None,
    transcriber_python: Path | str | None = None,
) -> AdapterRegistry:
    """Create an AdapterRegistry populated with builtin and configured local adapters."""
    wm = worker_manager or WorkerManager()
    reg = AdapterRegistry()
    reg.register_generator(BuiltinSynthAdapter())
    reg.register_generator(YuE2Adapter(worker_manager=wm, python_executable=resolve_yue2_python(yue2_python)))
    reg.register_analyzer(SeparatorAdapter(worker_manager=wm, python_executable=resolve_separator_python(separator_python)))
    reg.register_analyzer(
        TranscriberAdapter(worker_manager=wm, python_executable=resolve_transcriber_python(transcriber_python))
    )
    return reg


__all__ = [
    "BuiltinSynthAdapter",
    "SeparatorAdapter",
    "TranscriberAdapter",
    "YuE2Adapter",
    "default_registry",
    "resolve_separator_python",
    "resolve_transcriber_python",
    "resolve_yue2_python",
]
