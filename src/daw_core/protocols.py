"""Pluggable adapter protocols and registry for daw-core."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .schema import ChordEvent, Grid, NoteEvent, LyricEvent, TrackIdentity


@dataclass
class RenderResult:
    audio: np.ndarray
    sample_rate: int
    adapter: str
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    extra_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanResult:
    abc: str | None
    adapter: str
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    truncated: bool = False
    extra_artifacts: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateRequest:
    track_id: str
    role: str
    start_bar: int
    end_bar: int
    duration_samples: int
    sample_rate: int
    ppq: int
    grid: Grid
    notes: list[NoteEvent]
    lyrics: list[LyricEvent]
    chords: list[ChordEvent]
    identity: TrackIdentity
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    context_audio: dict[str, Path] = field(default_factory=dict)
    abc: str | None = None
    collar_samples: int = 0


@dataclass
class InpaintRequest:
    base_audio_path: Path
    mask_start_sec: float
    mask_end_sec: float
    sample_rate: int
    prompt: str = ""
    lyrics: str = ""
    identity: TrackIdentity | None = None
    context_stems: dict[str, Path] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None


@dataclass
class TimbreRequest:
    source_audio_path: Path
    anchor_audio_path: Path
    sample_rate: int
    role: str = "lead_vocal"
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalyzeRequest:
    audio_path: Path
    tasks: list[str] = field(default_factory=lambda: ["beats", "chords", "notes"])
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalyzeResult:
    adapter: str
    bpm: float | None = None
    stems: dict[str, Path] = field(default_factory=dict)
    notes: list[NoteEvent] = field(default_factory=list)
    chords: list[ChordEvent] = field(default_factory=list)
    abc: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class Analyzer(Protocol):
    name: str
    requires_gpu: bool

    def analyze(self, req: AnalyzeRequest) -> AnalyzeResult: ...


class Generator(Protocol):
    name: str
    requires_gpu: bool

    def generate(self, req: GenerateRequest) -> RenderResult: ...


class Planner(Protocol):
    name: str
    requires_gpu: bool

    def plan(self, req: GenerateRequest) -> PlanResult: ...


class Inpainter(Protocol):
    name: str
    requires_gpu: bool

    def inpaint(self, req: InpaintRequest) -> RenderResult: ...


class TimbreLocker(Protocol):
    name: str
    requires_gpu: bool

    def match_timbre(self, req: TimbreRequest) -> RenderResult: ...


class AdapterRegistry:
    """Registry of pluggable Analyzer, Generator, Inpainter, and TimbreLocker adapters."""

    def __init__(self) -> None:
        self.analyzers: dict[str, Analyzer] = {}
        self.generators: dict[str, Generator] = {}
        self.inpainters: dict[str, Inpainter] = {}
        self.timbre_lockers: dict[str, TimbreLocker] = {}

    def register_analyzer(self, adapter: Analyzer) -> None:
        self.analyzers[adapter.name] = adapter

    def register_generator(self, adapter: Generator) -> None:
        self.generators[adapter.name] = adapter

    def register_inpainter(self, adapter: Inpainter) -> None:
        self.inpainters[adapter.name] = adapter

    def register_timbre_locker(self, adapter: TimbreLocker) -> None:
        self.timbre_lockers[adapter.name] = adapter

    def get_generator(self, name: str) -> Generator:
        if name not in self.generators:
            raise KeyError(f"Unknown generator adapter {name!r}; available: {sorted(self.generators)}")
        return self.generators[name]

    def get_analyzer(self, name: str) -> Analyzer:
        if name not in self.analyzers:
            raise KeyError(f"Unknown analyzer adapter {name!r}; available: {sorted(self.analyzers)}")
        return self.analyzers[name]

    def get_inpainter(self, name: str) -> Inpainter:
        if name not in self.inpainters:
            raise KeyError(f"Unknown inpainter adapter {name!r}; available: {sorted(self.inpainters)}")
        return self.inpainters[name]

    def get_timbre_locker(self, name: str) -> TimbreLocker:
        if name not in self.timbre_lockers:
            raise KeyError(f"Unknown timbre locker adapter {name!r}; available: {sorted(self.timbre_lockers)}")
        return self.timbre_lockers[name]

    def summary(self) -> dict[str, list[str]]:
        return {
            "analyzers": sorted(self.analyzers),
            "generators": sorted(self.generators),
            "inpainters": sorted(self.inpainters),
            "timbre_lockers": sorted(self.timbre_lockers),
        }
