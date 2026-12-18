"""Data schema for daw project.json (daw-v1) and symbolic lane artifacts."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

SCHEMA_VERSION = "daw-v1"
DEFAULT_SAMPLE_RATE = 48000
DEFAULT_PPQ = 960
VALID_ROLES = frozenset(
    {"lead_vocal", "backing_vocal", "guitar", "bass", "drums", "keys", "synth", "strings", "brass", "other"}
)


class DawError(Exception):
    """Base error for daw-core."""


class PinnedRegionError(DawError):
    """Raised when an operation attempts to mutate a pinned audio or symbolic region."""


@dataclass
class ProvenanceInput:
    """One typed input dependency contributing to an audio, symbolic, identity, or bounce artifact."""

    kind: str  # take | artifact | symbolic | anchor | pre_roll | post_roll | sibling_stem | external_file | prompt | track | project
    ref: str
    role: str = ""
    sha256: str | None = None
    range_bars: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "ref": self.ref}
        if self.role:
            d["role"] = self.role
        if self.sha256:
            d["sha256"] = self.sha256
        if self.range_bars:
            d["range_bars"] = [int(x) for x in self.range_bars]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceInput:
        rb = data.get("range_bars")
        return cls(
            kind=str(data.get("kind", "unknown")),
            ref=str(data.get("ref", "")),
            role=str(data.get("role", "")),
            sha256=str(data["sha256"]) if data.get("sha256") else None,
            range_bars=[int(x) for x in rb] if rb else None,
        )


@dataclass
class Provenance:
    """Universal origin/lineage record: WHAT produced this, FROM WHAT inputs, and WITH WHICH parameters."""

    operation: str
    producer: str = ""
    model: str | None = None
    lora: str | None = None
    inputs: list[ProvenanceInput] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    actor: str = "system"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "producer": self.producer,
            "model": self.model,
            "lora": self.lora,
            "inputs": [i.to_dict() for i in self.inputs],
            "params": dict(self.params),
            "seed": self.seed,
            "actor": self.actor,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Provenance | None:
        if not data:
            return None
        return cls(
            operation=str(data.get("operation", "unknown")),
            producer=str(data.get("producer", "")),
            model=str(data["model"]) if data.get("model") else None,
            lora=str(data["lora"]) if data.get("lora") else None,
            inputs=[ProvenanceInput.from_dict(i) for i in data.get("inputs", []) if isinstance(i, dict)],
            params=dict(data.get("params", {})),
            seed=data.get("seed"),
            actor=str(data.get("actor", "system")),
            created_at=str(data.get("created_at", "")),
        )


@dataclass
class TempoEvent:
    tick: int
    bpm: float

    def __post_init__(self) -> None:
        if self.tick < 0:
            raise ValueError("TempoEvent.tick must be >= 0")
        if self.bpm <= 0:
            raise ValueError("TempoEvent.bpm must be > 0")

    def to_dict(self) -> dict[str, Any]:
        return {"tick": int(self.tick), "bpm": float(self.bpm)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TempoEvent:
        return cls(tick=int(data["tick"]), bpm=float(data["bpm"]))


@dataclass
class TimeSignature:
    bar: int
    numerator: int = 4
    denominator: int = 4

    def __post_init__(self) -> None:
        if self.bar < 1:
            raise ValueError("TimeSignature.bar must be >= 1")
        if self.numerator < 1 or self.denominator not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"Invalid time signature: {self.numerator}/{self.denominator}")

    def to_dict(self) -> dict[str, Any]:
        return {"bar": int(self.bar), "numerator": int(self.numerator), "denominator": int(self.denominator)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimeSignature:
        return cls(bar=int(data["bar"]), numerator=int(data["numerator"]), denominator=int(data["denominator"]))


@dataclass
class Section:
    name: str
    start_bar: int
    end_bar: int

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Section.name must be non-empty")
        if self.start_bar < 1 or self.end_bar <= self.start_bar:
            raise ValueError("Section requires 1 <= start_bar < end_bar")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "start_bar": int(self.start_bar), "end_bar": int(self.end_bar)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Section:
        return cls(name=str(data["name"]), start_bar=int(data["start_bar"]), end_bar=int(data["end_bar"]))


@dataclass
class ChordEvent:
    tick: int
    symbol: str

    def __post_init__(self) -> None:
        if self.tick < 0:
            raise ValueError("ChordEvent.tick must be >= 0")
        if not self.symbol.strip():
            raise ValueError("ChordEvent.symbol must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {"tick": int(self.tick), "symbol": self.symbol}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChordEvent:
        return cls(tick=int(data["tick"]), symbol=str(data["symbol"]))


@dataclass
class Grid:
    key: str = "C"
    tempo_events: list[TempoEvent] = field(default_factory=lambda: [TempoEvent(0, 120.0)])
    time_signatures: list[TimeSignature] = field(default_factory=lambda: [TimeSignature(1, 4, 4)])
    sections: list[Section] = field(default_factory=list)
    chords: list[ChordEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.tempo_events:
            raise ValueError("Grid requires at least one tempo_event at tick 0")
        self.tempo_events.sort(key=lambda e: e.tick)
        if self.tempo_events[0].tick != 0:
            raise ValueError("First tempo_event must be at tick 0")
        if not self.time_signatures:
            raise ValueError("Grid requires at least one time_signature at bar 1")
        self.time_signatures.sort(key=lambda ts: ts.bar)
        if self.time_signatures[0].bar != 1:
            raise ValueError("First time_signature must be at bar 1")
        self.chords.sort(key=lambda c: c.tick)
        self.sections.sort(key=lambda s: s.start_bar)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "tempo_events": [e.to_dict() for e in self.tempo_events],
            "time_signatures": [ts.to_dict() for ts in self.time_signatures],
            "sections": [s.to_dict() for s in self.sections],
            "chords": [c.to_dict() for c in self.chords],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Grid:
        return cls(
            key=str(data.get("key", "C")),
            tempo_events=[TempoEvent.from_dict(e) for e in data["tempo_events"]],
            time_signatures=[TimeSignature.from_dict(ts) for ts in data["time_signatures"]],
            sections=[Section.from_dict(s) for s in data.get("sections", [])],
            chords=[ChordEvent.from_dict(c) for c in data.get("chords", [])],
        )


@dataclass
class TrackMix:
    gain_db: float = 0.0
    pan: float = 0.0
    mute: bool = False
    solo: bool = False

    def __post_init__(self) -> None:
        if not -1.0 <= self.pan <= 1.0:
            raise ValueError("TrackMix.pan must be in [-1.0, 1.0]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "gain_db": float(self.gain_db),
            "pan": float(self.pan),
            "mute": bool(self.mute),
            "solo": bool(self.solo),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackMix:
        return cls(
            gain_db=float(data.get("gain_db", 0.0)),
            pan=float(data.get("pan", 0.0)),
            mute=bool(data.get("mute", False)),
            solo=bool(data.get("solo", False)),
        )


@dataclass
class TrackIdentity:
    type: str = "prompt"  # prompt | audio_anchor | sfz | diffsinger | vst | lora
    artifact_sha256: str | None = None
    anchor_range_bars: list[int] | None = None
    patch: str | None = None
    prompt: str = ""
    provenance: Provenance | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "type": self.type,
            "artifact_sha256": self.artifact_sha256,
            "anchor_range_bars": list(self.anchor_range_bars) if self.anchor_range_bars else None,
            "patch": self.patch,
            "prompt": self.prompt,
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrackIdentity:
        return cls(
            type=str(data.get("type", "prompt")),
            artifact_sha256=data.get("artifact_sha256"),
            anchor_range_bars=list(data["anchor_range_bars"]) if data.get("anchor_range_bars") else None,
            patch=data.get("patch"),
            prompt=str(data.get("prompt", "")),
            provenance=Provenance.from_dict(data.get("provenance")),
        )


@dataclass
class RendererConfig:
    adapter: str = "builtin_synth"
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"adapter": self.adapter, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RendererConfig:
        return cls(adapter=str(data.get("adapter", "builtin_synth")), params=dict(data.get("params", {})))


@dataclass
class Pin:
    start_bar: int
    end_bar: int
    lock_audio: bool = True
    lock_symbolic: bool = True

    def __post_init__(self) -> None:
        if self.start_bar < 1 or self.end_bar <= self.start_bar:
            raise ValueError("Pin requires 1 <= start_bar < end_bar")

    def overlaps(self, start_bar: int, end_bar: int) -> bool:
        return self.start_bar < end_bar and start_bar < self.end_bar

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_bar": int(self.start_bar),
            "end_bar": int(self.end_bar),
            "lock_audio": bool(self.lock_audio),
            "lock_symbolic": bool(self.lock_symbolic),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Pin:
        return cls(
            start_bar=int(data["start_bar"]),
            end_bar=int(data["end_bar"]),
            lock_audio=bool(data.get("lock_audio", True)),
            lock_symbolic=bool(data.get("lock_symbolic", True)),
        )


@dataclass
class SymbolicRef:
    notes_artifact: str | None = None
    abc_artifact: str | None = None
    provenance: Provenance | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"notes_artifact": self.notes_artifact, "abc_artifact": self.abc_artifact}
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymbolicRef:
        return cls(
            notes_artifact=data.get("notes_artifact"),
            abc_artifact=data.get("abc_artifact"),
            provenance=Provenance.from_dict(data.get("provenance")),
        )


@dataclass
class Clip:
    id: str
    start_bar: int
    end_bar: int
    active_take_id: str
    takes: list[str] = field(default_factory=list)
    stale: bool = False
    stale_reasons: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.start_bar < 1 or self.end_bar <= self.start_bar:
            raise ValueError("Clip requires 1 <= start_bar < end_bar")
        if self.active_take_id not in self.takes:
            self.takes.append(self.active_take_id)

    def overlaps(self, start_bar: int, end_bar: int) -> bool:
        return self.start_bar < end_bar and start_bar < self.end_bar

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start_bar": int(self.start_bar),
            "end_bar": int(self.end_bar),
            "active_take_id": self.active_take_id,
            "takes": list(self.takes),
            "stale": bool(self.stale),
            "stale_reasons": list(self.stale_reasons),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Clip:
        return cls(
            id=str(data["id"]),
            start_bar=int(data["start_bar"]),
            end_bar=int(data["end_bar"]),
            active_take_id=str(data["active_take_id"]),
            takes=[str(t) for t in data.get("takes", [])],
            stale=bool(data.get("stale", False)),
            stale_reasons=[str(r) for r in data.get("stale_reasons", [])],
        )


@dataclass
class Track:
    id: str
    name: str
    role: str = "other"
    mix: TrackMix = field(default_factory=TrackMix)
    identity: TrackIdentity = field(default_factory=TrackIdentity)
    default_renderer: RendererConfig = field(default_factory=RendererConfig)
    pins: list[Pin] = field(default_factory=list)
    symbolic: SymbolicRef = field(default_factory=SymbolicRef)
    clips: list[Clip] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("Track.id must be non-empty")
        if self.role not in VALID_ROLES:
            raise ValueError(f"Track.role must be one of {sorted(VALID_ROLES)}, got {self.role!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role": self.role,
            "mix": self.mix.to_dict(),
            "identity": self.identity.to_dict(),
            "default_renderer": self.default_renderer.to_dict(),
            "pins": [p.to_dict() for p in self.pins],
            "symbolic": self.symbolic.to_dict(),
            "clips": [c.to_dict() for c in self.clips],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Track:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            role=str(data.get("role", "other")),
            mix=TrackMix.from_dict(data.get("mix", {})),
            identity=TrackIdentity.from_dict(data.get("identity", {})),
            default_renderer=RendererConfig.from_dict(data.get("default_renderer", {})),
            pins=[Pin.from_dict(p) for p in data.get("pins", [])],
            symbolic=SymbolicRef.from_dict(data.get("symbolic", {})),
            clips=[Clip.from_dict(c) for c in data.get("clips", [])],
        )


@dataclass
class Take:
    id: str
    artifact_sha256: str
    artifact_ext: str
    adapter: str
    params: dict[str, Any] = field(default_factory=dict)
    seed: int | None = None
    deps_hash: str = ""
    parent_take_id: str | None = None
    created_at: str = ""
    metrics: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "artifact_sha256": self.artifact_sha256,
            "artifact_ext": self.artifact_ext,
            "adapter": self.adapter,
            "params": dict(self.params),
            "seed": self.seed,
            "deps_hash": self.deps_hash,
            "parent_take_id": self.parent_take_id,
            "created_at": self.created_at,
            "metrics": dict(self.metrics),
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Take:
        return cls(
            id=str(data["id"]),
            artifact_sha256=str(data["artifact_sha256"]),
            artifact_ext=str(data.get("artifact_ext", "wav")),
            adapter=str(data["adapter"]),
            params=dict(data.get("params", {})),
            seed=data.get("seed"),
            deps_hash=str(data.get("deps_hash", "")),
            parent_take_id=data.get("parent_take_id"),
            created_at=str(data.get("created_at", "")),
            metrics=dict(data.get("metrics", {})),
            provenance=Provenance.from_dict(data.get("provenance")),
        )


@dataclass
class NoteEvent:
    id: str
    start_tick: int
    duration_ticks: int
    pitch: int
    velocity: int = 96

    def __post_init__(self) -> None:
        if self.start_tick < 0 or self.duration_ticks <= 0:
            raise ValueError("NoteEvent requires start_tick >= 0 and duration_ticks > 0")
        if not 0 <= self.pitch <= 127:
            raise ValueError("NoteEvent.pitch must be in 0..127")
        if not 1 <= self.velocity <= 127:
            raise ValueError("NoteEvent.velocity must be in 1..127")

    @property
    def end_tick(self) -> int:
        return self.start_tick + self.duration_ticks

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NoteEvent:
        return cls(
            id=str(data["id"]),
            start_tick=int(data["start_tick"]),
            duration_ticks=int(data["duration_ticks"]),
            pitch=int(data["pitch"]),
            velocity=int(data.get("velocity", 96)),
        )


@dataclass
class LyricEvent:
    start_tick: int
    text: str
    note_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"start_tick": int(self.start_tick), "text": self.text, "note_ids": list(self.note_ids)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LyricEvent:
        return cls(
            start_tick=int(data["start_tick"]),
            text=str(data["text"]),
            note_ids=[str(nid) for nid in data.get("note_ids", [])],
        )


@dataclass
class SymbolicLane:
    ppq: int = DEFAULT_PPQ
    notes: list[NoteEvent] = field(default_factory=list)
    lyrics: list[LyricEvent] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ppq": int(self.ppq),
            "notes": [n.to_dict() for n in sorted(self.notes, key=lambda n: (n.start_tick, n.pitch, n.id))],
            "lyrics": [l.to_dict() for l in sorted(self.lyrics, key=lambda l: l.start_tick)],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SymbolicLane:
        return cls(
            ppq=int(data.get("ppq", DEFAULT_PPQ)),
            notes=[NoteEvent.from_dict(n) for n in data.get("notes", [])],
            lyrics=[LyricEvent.from_dict(l) for l in data.get("lyrics", [])],
        )


@dataclass
class ProjectData:
    id: str
    name: str
    schema_version: str = SCHEMA_VERSION
    revision: int = 1
    sample_rate: int = DEFAULT_SAMPLE_RATE
    ppq: int = DEFAULT_PPQ
    grid: Grid = field(default_factory=Grid)
    tracks: list[Track] = field(default_factory=list)
    takes: dict[str, Take] = field(default_factory=dict)
    provenance: Provenance | None = None
    bounces: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {self.schema_version!r}")
        if self.sample_rate <= 0 or self.ppq <= 0:
            raise ValueError("sample_rate and ppq must be positive")

    def get_track(self, track_id: str) -> Track:
        for t in self.tracks:
            if t.id == track_id:
                return t
        raise KeyError(f"Unknown track: {track_id!r}")

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "schema_version": self.schema_version,
            "id": self.id,
            "name": self.name,
            "revision": int(self.revision),
            "sample_rate": int(self.sample_rate),
            "ppq": int(self.ppq),
            "grid": self.grid.to_dict(),
            "tracks": [t.to_dict() for t in self.tracks],
            "takes": {k: v.to_dict() for k, v in self.takes.items()},
        }
        if self.provenance is not None:
            d["provenance"] = self.provenance.to_dict()
        if self.bounces:
            d["bounces"] = list(self.bounces)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectData:
        return cls(
            schema_version=str(data.get("schema_version", SCHEMA_VERSION)),
            id=str(data["id"]),
            name=str(data["name"]),
            revision=int(data.get("revision", 1)),
            sample_rate=int(data.get("sample_rate", DEFAULT_SAMPLE_RATE)),
            ppq=int(data.get("ppq", DEFAULT_PPQ)),
            grid=Grid.from_dict(data["grid"]),
            tracks=[Track.from_dict(t) for t in data.get("tracks", [])],
            takes={k: Take.from_dict(v) for k, v in data.get("takes", {}).items()},
            provenance=Provenance.from_dict(data.get("provenance")),
            bounces=list(data.get("bounces", [])),
        )
