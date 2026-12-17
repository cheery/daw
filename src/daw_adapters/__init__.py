"""Pluggable adapters for daw-core."""
from __future__ import annotations

from pathlib import Path

from daw_core.protocols import AdapterRegistry
from daw_core.worker import WorkerManager

from .builtin_synth import BuiltinSynthAdapter
from .inpainter import InpainterAdapter, resolve_inpainter_python
from .separator import SeparatorAdapter, resolve_separator_python
from .sfizz import SfizzAdapter, write_midi_file
from .timbre_locker import TimbreLockerAdapter, resolve_timbre_python
from .transcriber import TranscriberAdapter, resolve_transcriber_python
from .yue2 import YuE2Adapter, resolve_yue2_python
from daw_instrument.adapter import SuperInstrumentAdapter, resolve_default_lora, resolve_super_instrument_python

DEFAULT_YUE2_PYTHON = resolve_yue2_python()


def default_registry(
    *,
    worker_manager: WorkerManager | None = None,
    yue2_python: Path | str | None = None,
    separator_python: Path | str | None = None,
    transcriber_python: Path | str | None = None,
    inpainter_python: Path | str | None = None,
    timbre_python: Path | str | None = None,
) -> AdapterRegistry:
    """Create an AdapterRegistry populated with builtin and configured local adapters."""
    wm = worker_manager or WorkerManager()
    reg = AdapterRegistry()
    reg.register_generator(BuiltinSynthAdapter())
    reg.register_generator(SfizzAdapter())
    reg.register_generator(YuE2Adapter(worker_manager=wm, python_executable=resolve_yue2_python(yue2_python)))
    reg.register_generator(
        SuperInstrumentAdapter(
            worker_manager=wm,
            python_executable=resolve_super_instrument_python(inpainter_python),
            default_lora_path=resolve_default_lora(),
        )
    )
    reg.register_analyzer(SeparatorAdapter(worker_manager=wm, python_executable=resolve_separator_python(separator_python)))
    reg.register_analyzer(
        TranscriberAdapter(worker_manager=wm, python_executable=resolve_transcriber_python(transcriber_python))
    )
    reg.register_inpainter(InpainterAdapter(worker_manager=wm, python_executable=resolve_inpainter_python(inpainter_python)))
    reg.register_timbre_locker(
        TimbreLockerAdapter(worker_manager=wm, python_executable=resolve_timbre_python(timbre_python))
    )
    return reg


__all__ = [
    "BuiltinSynthAdapter",
    "InpainterAdapter",
    "SeparatorAdapter",
    "SfizzAdapter",
    "SuperInstrumentAdapter",
    "TimbreLockerAdapter",
    "TranscriberAdapter",
    "YuE2Adapter",
    "default_registry",
    "resolve_inpainter_python",
    "resolve_separator_python",
    "resolve_timbre_python",
    "resolve_transcriber_python",
    "resolve_yue2_python",
    "write_midi_file",
]
