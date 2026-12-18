"""High-level Project API coordinating grid, store, graph, audio engine, and adapters."""
from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .audio import (
    bounce_tracks,
    compute_metrics,
    extract_timbre_anchor,
    fit_to_samples,
    splice_region,
    trim_collar,
    warp_to_grid,
)
from .graph import (
    check_can_mutate_audio,
    check_can_mutate_symbolic,
    compute_region_deps,
    load_abc_score,
    load_symbolic_lane,
    recompute_staleness,
)
from .grid import BeatGrid, export_yue2_abc
from .protocols import AdapterRegistry, AnalyzeRequest, GenerateRequest, InpaintRequest, TimbreRequest
from .schema import (
    DEFAULT_PPQ,
    DEFAULT_SAMPLE_RATE,
    ChordEvent,
    Clip,
    Grid,
    LyricEvent,
    NoteEvent,
    Pin,
    ProjectData,
    Provenance,
    ProvenanceInput,
    RendererConfig,
    Section,
    SymbolicLane,
    Take,
    TempoEvent,
    TimeSignature,
    Track,
    TrackIdentity,
    TrackMix,
)
from .store import ArtifactStore, read_audio_file, write_audio_file


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def _subtract_bar_ranges(start_bar: int, end_bar: int, blocked: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted half-open sub-ranges of [start_bar, end_bar) not covered by `blocked`."""
    remaining: list[tuple[int, int]] = [(start_bar, end_bar)]
    for b0, b1 in blocked:
        nxt: list[tuple[int, int]] = []
        for r0, r1 in remaining:
            if b1 <= r0 or b0 >= r1:
                nxt.append((r0, r1))
                continue
            if b0 > r0:
                nxt.append((r0, b0))
            if b1 < r1:
                nxt.append((b1, r1))
        remaining = nxt
    return [(a, b) for a, b in remaining if b > a]


class Project:
    """Stateful controller for a `<name>.daw/` project directory."""

    def __init__(
        self,
        root: Path,
        data: ProjectData,
        *,
        registry: AdapterRegistry | None = None,
    ) -> None:
        self.root = Path(root)
        self.data = data
        self.store = ArtifactStore(self.root / "store", sample_rate=data.sample_rate)
        self.history_dir = self.root / "history"
        self.bounces_dir = self.root / "bounces"
        self.history_dir.mkdir(parents=True, exist_ok=True)
        self.bounces_dir.mkdir(parents=True, exist_ok=True)
        self.registry = registry or AdapterRegistry()
        self._last_pinned_conflicts: list[dict[str, Any]] = []

    @property
    def beat_grid(self) -> BeatGrid:
        return BeatGrid(self.data.grid, self.data.ppq, self.data.sample_rate)

    @classmethod
    def init(
        cls,
        directory: Path | str,
        *,
        name: str = "Untitled",
        project_id: str | None = None,
        bpm: float = 120.0,
        key: str = "C",
        time_sig: tuple[int, int] = (4, 4),
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        ppq: int = DEFAULT_PPQ,
        registry: AdapterRegistry | None = None,
    ) -> Project:
        root = Path(directory)
        if (root / "project.json").exists():
            raise FileExistsError(f"Project already exists at {root}")
        root.mkdir(parents=True, exist_ok=True)
        slug = project_id or "".join(c if c.isalnum() or c in "-_" else "-" for c in name.lower()).strip("-") or "song"
        grid = Grid(
            key=key,
            tempo_events=[TempoEvent(0, bpm)],
            time_signatures=[TimeSignature(1, time_sig[0], time_sig[1])],
        )
        data = ProjectData(
            id=slug,
            name=name,
            sample_rate=sample_rate,
            ppq=ppq,
            grid=grid,
            provenance=Provenance(
                operation="init",
                producer="daw_core",
                params={
                    "bpm": float(bpm),
                    "key": key,
                    "time_sig": [int(time_sig[0]), int(time_sig[1])],
                    "sample_rate": int(sample_rate),
                    "ppq": int(ppq),
                },
                created_at=_utc_now(),
            ),
        )
        proj = cls(root, data, registry=registry)
        proj._write_manifest(bump_revision=False)
        return proj

    @classmethod
    def open(cls, directory: Path | str, *, registry: AdapterRegistry | None = None) -> Project:
        root = Path(directory)
        manifest = root / "project.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"No project.json found in {root}")
        data = ProjectData.from_dict(json.loads(manifest.read_text(encoding="utf-8")))
        proj = cls(root, data, registry=registry)
        proj._last_pinned_conflicts = recompute_staleness(proj.data, proj.store)
        return proj

    def _existing_revision_numbers(self) -> list[int]:
        revs: list[int] = []
        for p in self.history_dir.glob("rev-*.json"):
            stem = p.stem
            if stem.startswith("rev-") and stem[4:].isdigit():
                revs.append(int(stem[4:]))
        return sorted(revs)

    def _head_path(self) -> Path:
        return self.history_dir / "head.json"

    def _load_history_head(self) -> dict[str, list[int]]:
        hp = self._head_path()
        if hp.is_file():
            try:
                raw = json.loads(hp.read_text(encoding="utf-8"))
                undo_stack = [int(r) for r in raw.get("undo_stack", [])]
                redo_stack = [int(r) for r in raw.get("redo_stack", [])]
                if undo_stack:
                    return {"undo_stack": undo_stack, "redo_stack": redo_stack}
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
        existing = self._existing_revision_numbers()
        undo_stack = [r for r in existing if r <= self.data.revision] or [self.data.revision]
        return {"undo_stack": undo_stack, "redo_stack": []}

    def _save_history_head(self, head: dict[str, list[int]]) -> None:
        hp = self._head_path()
        tmp = hp.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(head, indent=2) + "\n", encoding="utf-8")
        tmp.replace(hp)

    def _write_project_json_atomic(self, raw: str) -> None:
        manifest = self.root / "project.json"
        tmp = manifest.with_suffix(".json.tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(manifest)

    def _write_manifest(self, *, bump_revision: bool = True) -> None:
        existing = self._existing_revision_numbers()
        if bump_revision:
            head = self._load_history_head()
            next_rev = max([self.data.revision] + existing) + 1
            self.data.revision = next_rev
            if not head["undo_stack"] or head["undo_stack"][-1] != next_rev:
                head["undo_stack"].append(next_rev)
            head["redo_stack"] = []
            self._save_history_head(head)
        else:
            if not self._head_path().exists():
                self._save_history_head({"undo_stack": [self.data.revision], "redo_stack": []})
        raw = json.dumps(self.data.to_dict(), indent=2, ensure_ascii=False) + "\n"
        rev_path = self.history_dir / f"rev-{self.data.revision:04d}.json"
        if not rev_path.exists():
            rev_path.write_text(raw, encoding="utf-8")
        self._write_project_json_atomic(raw)

    def save(self) -> int:
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        self._write_manifest(bump_revision=True)
        return self.data.revision

    # ── Immutable History: Revisions, Diff, Undo, Redo, Checkout ───────

    def _load_revision_data(self, revision: int) -> ProjectData:
        rev_path = self.history_dir / f"rev-{int(revision):04d}.json"
        if not rev_path.is_file():
            raise FileNotFoundError(f"Revision {revision} not found at {rev_path}")
        return ProjectData.from_dict(json.loads(rev_path.read_text(encoding="utf-8")))

    def list_revisions(self) -> dict[str, Any]:
        """List all immutable project snapshots under history/ along with undo/redo state."""
        head = self._load_history_head()
        revs = []
        for rev_num in self._existing_revision_numbers():
            data = self._load_revision_data(rev_num)
            revs.append(
                {
                    "revision": rev_num,
                    "active": rev_num == self.data.revision,
                    "tracks_count": len(data.tracks),
                    "clips_count": sum(len(t.clips) for t in data.tracks),
                    "chords_count": len(data.grid.chords),
                    "takes_count": len(data.takes),
                }
            )
        return {
            "active_revision": self.data.revision,
            "can_undo": len(head["undo_stack"]) > 1,
            "can_redo": len(head["redo_stack"]) > 0,
            "undo_stack": list(head["undo_stack"]),
            "redo_stack": list(head["redo_stack"]),
            "revisions": revs,
        }

    def diff_revisions(self, rev_a: int, rev_b: int) -> dict[str, Any]:
        """Compute a structured musical diff between two saved revisions."""
        da = self._load_revision_data(rev_a)
        db = self._load_revision_data(rev_b)
        bg_a = BeatGrid(da.grid, da.ppq, da.sample_rate)
        bg_b = BeatGrid(db.grid, db.ppq, db.sample_rate)

        grid_changes: dict[str, Any] = {}
        if da.grid.key != db.grid.key:
            grid_changes["key"] = {"from": da.grid.key, "to": db.grid.key}
        bpm_a = da.grid.tempo_events[0].bpm
        bpm_b = db.grid.tempo_events[0].bpm
        if bpm_a != bpm_b:
            grid_changes["bpm"] = {"from": bpm_a, "to": bpm_b}
        secs_a = [s.to_dict() for s in da.grid.sections]
        secs_b = [s.to_dict() for s in db.grid.sections]
        if secs_a != secs_b:
            grid_changes["sections"] = {"from": secs_a, "to": secs_b}

        chords_a = {c.tick: c.symbol for c in da.grid.chords}
        chords_b = {c.tick: c.symbol for c in db.grid.chords}
        all_ticks = sorted(set(chords_a) | set(chords_b))
        chord_diffs = []
        for tick in all_ticks:
            sa, sb = chords_a.get(tick), chords_b.get(tick)
            if sa != sb:
                bg_ref = bg_b if sb is not None else bg_a
                bar, beat = bg_ref.tick_to_bar_beat(tick)
                chord_diffs.append({"bar": bar, "beat": round(beat, 4), "tick": tick, "from": sa, "to": sb})

        tracks_a = {t.id: t for t in da.tracks}
        tracks_b = {t.id: t for t in db.tracks}
        tracks_added = sorted(set(tracks_b) - set(tracks_a))
        tracks_removed = sorted(set(tracks_a) - set(tracks_b))
        tracks_changed: dict[str, dict[str, Any]] = {}
        for tid in sorted(set(tracks_a) & set(tracks_b)):
            ta, tb = tracks_a[tid], tracks_b[tid]
            tdiff: dict[str, Any] = {}
            if ta.mix.to_dict() != tb.mix.to_dict():
                tdiff["mix"] = {"from": ta.mix.to_dict(), "to": tb.mix.to_dict()}
            if [p.to_dict() for p in ta.pins] != [p.to_dict() for p in tb.pins]:
                tdiff["pins"] = {"from": [p.to_dict() for p in ta.pins], "to": [p.to_dict() for p in tb.pins]}
            if ta.symbolic.to_dict() != tb.symbolic.to_dict():
                tdiff["symbolic"] = {"from": ta.symbolic.to_dict(), "to": tb.symbolic.to_dict()}
            if ta.identity.to_dict() != tb.identity.to_dict():
                tdiff["identity"] = {"from": ta.identity.to_dict(), "to": tb.identity.to_dict()}
            clips_a = {c.id: {"bars": [c.start_bar, c.end_bar], "active_take_id": c.active_take_id} for c in ta.clips}
            clips_b = {c.id: {"bars": [c.start_bar, c.end_bar], "active_take_id": c.active_take_id} for c in tb.clips}
            if clips_a != clips_b:
                tdiff["clips"] = {"from": clips_a, "to": clips_b}
            if tdiff:
                tracks_changed[tid] = tdiff

        return {
            "from_revision": int(rev_a),
            "to_revision": int(rev_b),
            "grid_changes": grid_changes,
            "chord_changes": chord_diffs,
            "tracks_added": tracks_added,
            "tracks_removed": tracks_removed,
            "tracks_changed": tracks_changed,
        }

    def _activate_revision(self, target_rev: int, head: dict[str, list[int]]) -> dict[str, Any]:
        loaded = self._load_revision_data(target_rev)
        self.data = loaded
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        raw = json.dumps(self.data.to_dict(), indent=2, ensure_ascii=False) + "\n"
        self._write_project_json_atomic(raw)
        self._save_history_head(head)
        return {
            "revision": self.data.revision,
            "can_undo": len(head["undo_stack"]) > 1,
            "can_redo": len(head["redo_stack"]) > 0,
        }

    def checkout_revision(self, target_rev: int) -> dict[str, Any]:
        """Restore a previous immutable revision snapshot non-destructively."""
        # Validate snapshot exists before touching head
        self._load_revision_data(target_rev)
        head = self._load_history_head()
        if not head["undo_stack"] or head["undo_stack"][-1] != int(target_rev):
            head["undo_stack"].append(int(target_rev))
        head["redo_stack"] = []
        return self._activate_revision(int(target_rev), head)

    def undo(self, steps: int = 1) -> dict[str, Any]:
        """Step backward through immutable project revisions without deleting future snapshots."""
        n = int(steps)
        if n < 1:
            raise ValueError("undo steps must be >= 1")
        head = self._load_history_head()
        if len(head["undo_stack"]) <= n:
            raise ValueError(f"Cannot undo {n} step(s); only {max(0, len(head['undo_stack']) - 1)} available")
        for _ in range(n):
            popped = head["undo_stack"].pop()
            head["redo_stack"].append(popped)
        target_rev = head["undo_stack"][-1]
        return self._activate_revision(target_rev, head)

    def redo(self, steps: int = 1) -> dict[str, Any]:
        """Step forward through previously undone revisions."""
        n = int(steps)
        if n < 1:
            raise ValueError("redo steps must be >= 1")
        head = self._load_history_head()
        if len(head["redo_stack"]) < n:
            raise ValueError(f"Cannot redo {n} step(s); only {len(head['redo_stack'])} available")
        for _ in range(n):
            restored = head["redo_stack"].pop()
            head["undo_stack"].append(restored)
        target_rev = head["undo_stack"][-1]
        return self._activate_revision(target_rev, head)

    # ── Track & Grid Mutations ─────────────────────────────────────────

    def add_track(
        self,
        track_id: str,
        name: str,
        role: str = "other",
        *,
        adapter: str = "builtin_synth",
        adapter_params: dict[str, Any] | None = None,
        identity: TrackIdentity | None = None,
        mix: TrackMix | None = None,
    ) -> Track:
        if any(t.id == track_id for t in self.data.tracks):
            raise ValueError(f"Track {track_id!r} already exists")
        track = Track(
            id=track_id,
            name=name,
            role=role,
            mix=mix or TrackMix(),
            identity=identity or TrackIdentity(),
            default_renderer=RendererConfig(adapter=adapter, params=dict(adapter_params or {})),
        )
        self.data.tracks.append(track)
        return track

    def set_sections(self, sections: list[Section]) -> None:
        self.data.grid.sections = sorted(sections, key=lambda s: s.start_bar)

    def set_track_mix(
        self,
        track_id: str,
        *,
        gain_db: float | None = None,
        pan: float | None = None,
        mute: bool | None = None,
        solo: bool | None = None,
    ) -> TrackMix:
        track = self.data.get_track(track_id)
        new_mix = TrackMix(
            gain_db=track.mix.gain_db if gain_db is None else float(gain_db),
            pan=track.mix.pan if pan is None else float(pan),
            mute=track.mix.mute if mute is None else bool(mute),
            solo=track.mix.solo if solo is None else bool(solo),
        )
        track.mix = new_mix
        return new_mix

    def set_pin(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        lock_audio: bool = True,
        lock_symbolic: bool = True,
    ) -> Pin:
        track = self.data.get_track(track_id)
        pin = Pin(start_bar=start_bar, end_bar=end_bar, lock_audio=lock_audio, lock_symbolic=lock_symbolic)
        track.pins.append(pin)
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return pin

    def unpin(self, track_id: str, start_bar: int, end_bar: int) -> int:
        """Remove or trim any pins overlapping [start_bar, end_bar)."""
        track = self.data.get_track(track_id)
        kept: list[Pin] = []
        removed = 0
        for p in track.pins:
            if not p.overlaps(start_bar, end_bar):
                kept.append(p)
                continue
            removed += 1
            if p.start_bar < start_bar:
                kept.append(Pin(p.start_bar, start_bar, p.lock_audio, p.lock_symbolic))
            if p.end_bar > end_bar:
                kept.append(Pin(end_bar, p.end_bar, p.lock_audio, p.lock_symbolic))
        track.pins = kept
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return removed

    def edit_chords(self, start_bar: int, end_bar: int, chords: list[ChordEvent]) -> list[dict[str, Any]]:
        """Replace master chord events inside [start_bar, end_bar) and recompute staleness."""
        t0, t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        kept = [c for c in self.data.grid.chords if not (t0 <= c.tick < t1)]
        for c in chords:
            if not (t0 <= c.tick < t1):
                raise ValueError(f"Chord tick {c.tick} lies outside bar range [{start_bar}, {end_bar})")
        self.data.grid.chords = sorted(kept + list(chords), key=lambda c: c.tick)
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return self._last_pinned_conflicts

    def edit_symbolic(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        notes: list[NoteEvent] | None = None,
        lyrics: list[LyricEvent] | None = None,
        provenance: Provenance | None = None,
    ) -> str:
        """Replace symbolic notes and/or lyrics inside [start_bar, end_bar) on a track."""
        track = self.data.get_track(track_id)
        check_can_mutate_symbolic(track, start_bar, end_bar)
        t0, t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        lane = load_symbolic_lane(track, self.store)
        prev_digest = track.symbolic.notes_artifact

        if notes is not None:
            kept_notes = [n for n in lane.notes if not (t0 <= n.start_tick < t1)]
            lane.notes = kept_notes + list(notes)
        if lyrics is not None:
            kept_lyrics = [l for l in lane.lyrics if not (t0 <= l.start_tick < t1)]
            lane.lyrics = kept_lyrics + list(lyrics)

        lane.ppq = self.data.ppq
        digest = self.store.put_json(lane.to_dict())
        track.symbolic.notes_artifact = digest
        if provenance is not None:
            track.symbolic.provenance = provenance
        else:
            sym_inputs: list[ProvenanceInput] = []
            if prev_digest:
                sym_inputs.append(ProvenanceInput(kind="symbolic", ref=prev_digest, role="previous_symbolic", sha256=prev_digest))
            track.symbolic.provenance = Provenance(
                operation="edit_symbolic",
                producer="symbolic_editor",
                inputs=sym_inputs,
                params={
                    "track_id": track.id,
                    "bars": [start_bar, end_bar],
                    "notes_count": len(lane.notes),
                    "lyrics_count": len(lane.lyrics),
                },
                created_at=_utc_now(),
            )
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return digest

    def get_abc(self, track_id: str) -> str | None:
        """Return the stored ABC score text for a track, or None if unset."""
        track = self.data.get_track(track_id)
        return load_abc_score(track, self.store)

    def edit_abc(
        self,
        track_id: str,
        abc_text: str | None,
        *,
        start_bar: int = 1,
        end_bar: int | None = None,
    ) -> str | None:
        """Store or clear a track's ABC score artifact and recompute downstream staleness."""
        track = self.data.get_track(track_id)
        check_end = end_bar if end_bar is not None else max(self.total_bars(), start_bar + 1)
        check_can_mutate_symbolic(track, start_bar, check_end)
        prev_abc = track.symbolic.abc_artifact
        if abc_text is None:
            track.symbolic.abc_artifact = None
            digest: str | None = None
        else:
            if not abc_text.strip():
                raise ValueError("abc_text must be non-empty (pass None to clear)")
            digest = self.store.put_text(abc_text, ext="abc")
            track.symbolic.abc_artifact = digest
        abc_inputs = [ProvenanceInput(kind="symbolic", ref=prev_abc, role="previous_abc", sha256=prev_abc)] if prev_abc else []
        track.symbolic.provenance = Provenance(
            operation="edit_abc",
            producer="abc_editor",
            inputs=abc_inputs,
            params={"track_id": track.id, "bars": [start_bar, check_end], "cleared": abc_text is None},
            created_at=_utc_now(),
        )
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return digest

    # ── Seed Ingestion ─────────────────────────────────────────────────

    def ingest_audio_seed(
        self,
        audio_path: Path | str,
        *,
        track_id: str = "seed",
        name: str = "Seed",
        role: str = "guitar",
        start_bar: int = 1,
        end_bar: int | None = None,
        pin: bool = True,
        prompt: str = "",
    ) -> Clip:
        """Ingest a recorded lick/sample onto the beat grid, attach as identity anchor, and optionally pin."""
        src = Path(audio_path)
        audio, sr = read_audio_file(src, target_sr=self.data.sample_rate)
        if end_bar is None:
            # Infer bar count rounded to nearest whole bar >= 1
            bar1_samples = self.beat_grid.bar_range_duration_samples(start_bar, start_bar + 1)
            n_bars = max(1, int(round(len(audio) / max(1, bar1_samples))))
            end_bar = start_bar + n_bars
        target_samples = self.beat_grid.bar_range_duration_samples(start_bar, end_bar)
        aligned = fit_to_samples(audio, target_samples)
        digest, ext = self.store.put_audio(aligned, sr)

        if not any(t.id == track_id for t in self.data.tracks):
            track = self.add_track(track_id, name, role)
        else:
            track = self.data.get_track(track_id)
            check_can_mutate_audio(track, start_bar, end_bar)

        ingest_prov = Provenance(
            operation="ingest_audio_seed",
            producer="ingest_audio",
            inputs=[
                ProvenanceInput(
                    kind="external_file",
                    ref=str(src),
                    role="source_audio",
                    sha256=digest,
                    range_bars=[start_bar, end_bar],
                )
            ],
            params={
                "source_filename": src.name,
                "bars": [start_bar, end_bar],
                "pin": bool(pin),
                "prompt": prompt,
            },
            created_at=_utc_now(),
        )
        track.identity = TrackIdentity(
            type="audio_anchor",
            artifact_sha256=digest,
            anchor_range_bars=[start_bar, end_bar],
            prompt=prompt,
            provenance=ingest_prov,
        )
        take_id = _new_id("take")
        take = Take(
            id=take_id,
            artifact_sha256=digest,
            artifact_ext=ext,
            adapter="ingest_audio",
            params={"source_filename": src.name},
            created_at=_utc_now(),
            metrics=compute_metrics(aligned, self.data.sample_rate),
            provenance=ingest_prov,
        )
        self.data.takes[take_id] = take
        clip = Clip(id=_new_id(f"clip-{track_id}"), start_bar=start_bar, end_bar=end_bar, active_take_id=take_id)
        track.clips = [c for c in track.clips if not c.overlaps(start_bar, end_bar)] + [clip]
        track.clips.sort(key=lambda c: c.start_bar)
        if pin:
            self.set_pin(track_id, start_bar, end_bar, lock_audio=True, lock_symbolic=False)
        return clip

    def extrapolate(
        self,
        *,
        start_bar: int = 1,
        end_bar: int = 17,
        track_id: str = "draft_mix",
        name: str = "Draft Mix",
        role: str = "other",
        adapter: str = "yue2",
        style: str | None = None,
        lyrics: str | None = None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        plan_only: bool = False,
        context_bars: int = 2,
    ) -> dict[str, Any]:
        """Extrapolate a full arrangement draft across [start_bar, end_bar) via a Generator/Planner."""
        if not any(t.id == track_id for t in self.data.tracks):
            self.add_track(track_id, name, role=role, adapter=adapter)

        merged_params = dict(params or {})
        if style is not None:
            merged_params["style"] = style
        if lyrics is not None:
            merged_params["lyrics"] = lyrics

        if plan_only:
            plan_res = self.plan_region(
                track_id,
                start_bar,
                end_bar,
                adapter=adapter,
                params=merged_params or None,
                seed=seed,
            )
            return {"mode": "plan", "track_id": track_id, "bars": [start_bar, end_bar], "plan": plan_res}

        take = self.render_region(
            track_id,
            start_bar,
            end_bar,
            adapter=adapter,
            params=merged_params or None,
            seed=seed,
            context_bars=context_bars,
        )
        return {"mode": "render", "track_id": track_id, "bars": [start_bar, end_bar], "take": take.to_dict()}

    # ── Mix Explosion (Separate -> Beat-Warp -> Transcribe -> Anchors) ─

    def explode_mix(
        self,
        audio_path: Path | str | None = None,
        *,
        source_track_id: str | None = None,
        start_bar: int = 1,
        end_bar: int | None = None,
        separator_adapter: str = "separator",
        transcriber_adapter: str = "transcriber",
        separator_params: dict[str, Any] | None = None,
        transcriber_params: dict[str, Any] | None = None,
        warp_to_grid_enabled: bool = True,
        warp_backend: str = "auto",
        transcribe: bool = True,
        transcribe_drums: bool = False,
        extract_anchors: bool = True,
        anchor_sec: float = 9.0,
        update_chords: bool = False,
        mute_source_track: bool = True,
        preserve_pinned_seed_bars: bool = True,
        stem_roles: list[str] | None = None,
        default_renderer_by_role: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Split a draft mix into beat-aligned stem tracks, symbolic lanes, and timbre anchors.

        Automatically keeps audio-pinned regions (including pinned seed bars on matching roles)
        completely untouched.
        """
        if audio_path is None and source_track_id is None:
            raise ValueError("Provide either audio_path or source_track_id")

        sep = self.registry.get_analyzer(separator_adapter)
        trans = self.registry.get_analyzer(transcriber_adapter) if (warp_to_grid_enabled or transcribe or update_chords) else None

        sep_params = dict(separator_params or {})
        trans_params = dict(transcriber_params or {})
        renderer_map = dict(default_renderer_by_role or {})

        with tempfile.TemporaryDirectory(prefix="daw-explode-") as tmpdir:
            tmp = Path(tmpdir)
            if audio_path is not None:
                mix_path = Path(audio_path)
                mix_audio, _ = read_audio_file(mix_path, target_sr=self.data.sample_rate)
                if end_bar is None:
                    bar1_samples = self.beat_grid.bar_range_duration_samples(start_bar, start_bar + 1)
                    n_bars = max(1, int(round(len(mix_audio) / max(1, bar1_samples))))
                    end_bar = start_bar + n_bars
            else:
                assert source_track_id is not None
                src_track = self.data.get_track(source_track_id)
                if end_bar is None:
                    if src_track.clips:
                        end_bar = max(c.end_bar for c in src_track.clips)
                    else:
                        end_bar = self.total_bars()
                mix_audio = self.assemble_track_audio(src_track, start_bar, end_bar)
                mix_path = tmp / f"{source_track_id}.wav"
                write_audio_file(mix_path, mix_audio, self.data.sample_rate)

            if end_bar <= start_bar:
                raise ValueError("explode_mix requires end_bar > start_bar")

            target_samples = self.beat_grid.bar_range_duration_samples(start_bar, end_bar)
            t0_mix = self.beat_grid.bar_to_tick(start_bar)

            # 1. Measure beats (and optionally master chords) on the full mix so every stem shares one warp map
            detected_bpm: float | None = None
            detected_beats_sec: list[float] = []
            target_beats_sec: list[float] | None = None
            detected_chords: list[ChordEvent] = []

            if trans is not None and (warp_to_grid_enabled or update_chords):
                mix_tasks = ["beats"] + (["chords"] if update_chords else [])
                mix_analysis = trans.analyze(
                    AnalyzeRequest(
                        audio_path=mix_path,
                        tasks=mix_tasks,
                        params={
                            **trans_params,
                            "role": "other",
                            "beat_grid": self.beat_grid,
                            "tick_offset": t0_mix,
                        },
                    )
                )
                detected_bpm = mix_analysis.bpm
                detected_beats_sec = [float(b) for b in mix_analysis.metadata.get("beats_sec", [])]
                detected_chords = list(mix_analysis.chords)

                # Build target beat timestamps for [start_bar, end_bar)
                t0_sec = self.beat_grid.tick_to_seconds(t0_mix)
                grid_beats: list[float] = []
                for bar in range(start_bar, end_bar):
                    ts = self.beat_grid.time_signature_at_bar(bar)
                    for beat_idx in range(1, ts.numerator + 1):
                        bt = self.beat_grid.bar_beat_to_tick(bar, float(beat_idx))
                        grid_beats.append(self.beat_grid.tick_to_seconds(bt) - t0_sec)
                if len(detected_beats_sec) == len(grid_beats) and len(grid_beats) >= 2:
                    # Use piecewise beat-map warping when detected beats align 1:1 with the target beat count
                    # and are strictly monotonic.
                    if all(b > a for a, b in zip(detected_beats_sec, detected_beats_sec[1:])):
                        target_beats_sec = grid_beats

            if update_chords and detected_chords:
                t_start, t_end = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
                valid_chords = [c for c in detected_chords if t_start <= c.tick < t_end]
                if valid_chords:
                    self.edit_chords(start_bar, end_bar, valid_chords)

            # 2. Separate mix into stems
            stems_dir = tmp / "stems"
            sep_res = sep.analyze(
                AnalyzeRequest(
                    audio_path=mix_path,
                    tasks=["stems"],
                    params={
                        **sep_params,
                        "output_dir": str(stems_dir),
                        **({"stems": list(stem_roles)} if stem_roles is not None else {}),
                    },
                )
            )

            # Collect pinned audio ranges by role across existing tracks so seed bars stay untouched
            pinned_by_role: dict[str, list[tuple[int, int]]] = {}
            if preserve_pinned_seed_bars:
                for existing in self.data.tracks:
                    if existing.id == source_track_id:
                        continue
                    for p in existing.pins:
                        if p.lock_audio:
                            pinned_by_role.setdefault(existing.role, []).append((p.start_bar, p.end_bar))

            # 3. Beat-warp each stem, create/update tracks, extract timbre anchors, transcribe symbolic lanes
            stems_report: dict[str, dict[str, Any]] = {}
            for raw_role, stem_file in sorted(sep_res.stems.items()):
                role = raw_role if raw_role in {"lead_vocal", "backing_vocal", "guitar", "bass", "drums", "keys", "synth", "strings", "brass", "other"} else "other"
                track_id = role if role != source_track_id else f"{role}_stem"
                if any(t.id == track_id for t in self.data.tracks):
                    track = self.data.get_track(track_id)
                else:
                    display_name = role.replace("_", " ").title()
                    track = self.add_track(
                        track_id,
                        display_name,
                        role=role,
                        adapter=renderer_map.get(role, "builtin_synth"),
                    )

                stem_audio, _ = read_audio_file(stem_file, target_sr=self.data.sample_rate)
                if warp_to_grid_enabled:
                    if target_beats_sec is not None:
                        warped = warp_to_grid(
                            stem_audio,
                            self.data.sample_rate,
                            source_beats_sec=detected_beats_sec,
                            target_beats_sec=target_beats_sec,
                            target_samples=target_samples,
                            backend=warp_backend,
                        )
                    else:
                        warped = warp_to_grid(
                            stem_audio,
                            self.data.sample_rate,
                            target_samples=target_samples,
                            backend=warp_backend,
                        )
                else:
                    warped = fit_to_samples(stem_audio, target_samples)

                # Determine unpinned audio bar sub-ranges
                blocked_audio_set: set[tuple[int, int]] = {(p.start_bar, p.end_bar) for p in track.pins if p.lock_audio}
                if preserve_pinned_seed_bars:
                    blocked_audio_set.update(pinned_by_role.get(role, []))
                blocked_audio = sorted(blocked_audio_set)
                audio_ranges = _subtract_bar_ranges(start_bar, end_bar, blocked_audio)
                skipped_bars = [
                    [max(start_bar, b0), min(end_bar, b1)]
                    for b0, b1 in blocked_audio
                    if b0 < end_bar and b1 > start_bar
                ]

                mix_s0, _ = self.beat_grid.bar_range_to_samples(start_bar, end_bar)

                # Extract timbre anchor (~8-10 s) unless track already has a pinned audio anchor
                anchor_sha: str | None = track.identity.artifact_sha256
                anchor_bars: list[int] | None = track.identity.anchor_range_bars
                has_pinned_anchor = track.identity.type == "audio_anchor" and bool(track.pins)
                if extract_anchors and not has_pinned_anchor and audio_ranges:
                    # Prefer the longest unpinned audio sub-range for anchor extraction
                    best_r0, best_r1 = max(audio_ranges, key=lambda r: r[1] - r[0])
                    rs0, rs1 = self.beat_grid.bar_range_to_samples(best_r0, best_r1)
                    anchor_src = warped[rs0 - mix_s0 : rs1 - mix_s0]
                    anchor_audio, a0_sec, a1_sec = extract_timbre_anchor(
                        anchor_src,
                        self.data.sample_rate,
                        target_sec=anchor_sec,
                    )
                    if len(anchor_audio) > 0:
                        anchor_sha, _ = self.store.put_audio(anchor_audio, self.data.sample_rate)
                        r0_tick = self.beat_grid.bar_to_tick(best_r0)
                        r0_sec = self.beat_grid.tick_to_seconds(r0_tick)
                        a_bar0, _ = self.beat_grid.tick_to_bar_beat(self.beat_grid.seconds_to_tick(r0_sec + a0_sec))
                        a_bar1_tick = self.beat_grid.seconds_to_tick(r0_sec + a1_sec)
                        a_bar1, a_beat1 = self.beat_grid.tick_to_bar_beat(a_bar1_tick)
                        if a_beat1 > 1.001:
                            a_bar1 += 1
                        a_bar1 = min(best_r1, max(a_bar0 + 1, a_bar1))
                        anchor_bars = [a_bar0, a_bar1]
                        track.identity = TrackIdentity(
                            type="audio_anchor",
                            artifact_sha256=anchor_sha,
                            anchor_range_bars=anchor_bars,
                            prompt=track.identity.prompt or f"exploded {role} stem",
                            provenance=Provenance(
                                operation="extract_anchor",
                                producer=f"explode:{separator_adapter}",
                                inputs=[
                                    ProvenanceInput(
                                        kind="track" if source_track_id else "external_file",
                                        ref=str(source_track_id or audio_path),
                                        role="source_mix",
                                        range_bars=anchor_bars,
                                    )
                                ],
                                params={
                                    "role": role,
                                    "anchor_sec": float(anchor_sec),
                                    "detected_bpm": detected_bpm,
                                    "warped": bool(warp_to_grid_enabled),
                                },
                                created_at=_utc_now(),
                            ),
                        )

                # Transcribe warped stem into unpinned symbolic sub-ranges
                notes_written = 0
                should_transcribe = transcribe and trans is not None and (role != "drums" or transcribe_drums)
                if should_transcribe and audio_ranges:
                    warped_wav = tmp / f"warped-{track.id}.wav"
                    write_audio_file(warped_wav, warped, self.data.sample_rate)
                    stem_analysis = trans.analyze(
                        AnalyzeRequest(
                            audio_path=warped_wav,
                            tasks=["notes"],
                            params={
                                **trans_params,
                                "role": role,
                                "beat_grid": self.beat_grid,
                                "tick_offset": t0_mix,
                                "note_id_prefix": track.id,
                            },
                        )
                    )
                    blocked_sym = [(p.start_bar, p.end_bar) for p in track.pins if p.lock_symbolic]
                    sym_ranges = _subtract_bar_ranges(start_bar, end_bar, blocked_sym)
                    trans_prov = Provenance(
                        operation="transcribe",
                        producer=transcriber_adapter,
                        inputs=[
                            ProvenanceInput(
                                kind="track" if source_track_id else "external_file",
                                ref=str(source_track_id or audio_path),
                                role="source_mix",
                                range_bars=[start_bar, end_bar],
                            )
                        ],
                        params={**trans_params, "role": role, "warped": bool(warp_to_grid_enabled)},
                        created_at=_utc_now(),
                    )
                    for sr0, sr1 in sym_ranges:
                        st0, st1 = self.beat_grid.bar_range_to_ticks(sr0, sr1)
                        sub_notes = [n for n in stem_analysis.notes if st0 <= n.start_tick < st1]
                        self.edit_symbolic(track.id, sr0, sr1, notes=sub_notes, provenance=trans_prov)
                        notes_written += len(sub_notes)

                # Create clips & takes for each unpinned audio sub-range (after identity & symbolic are finalized)
                created_clips: list[dict[str, Any]] = []
                for r0, r1 in audio_ranges:
                    check_can_mutate_audio(track, r0, r1)
                    rs0, rs1 = self.beat_grid.bar_range_to_samples(r0, r1)
                    seg = fit_to_samples(warped[rs0 - mix_s0 : rs1 - mix_s0], rs1 - rs0)
                    digest, ext = self.store.put_audio(seg, self.data.sample_rate)
                    deps_hash, deps_components = compute_region_deps(self.data, track, r0, r1, self.store)
                    take_id = _new_id("take")
                    explode_inputs = [
                        ProvenanceInput(
                            kind="track" if source_track_id else "external_file",
                            ref=str(source_track_id or audio_path),
                            role="source_mix",
                            range_bars=[r0, r1],
                        )
                    ]
                    if source_track_id is not None:
                        src_tr_obj = self.data.get_track(source_track_id)
                        for sc in src_tr_obj.clips:
                            if sc.overlaps(r0, r1):
                                stk = self.data.takes.get(sc.active_take_id)
                                explode_inputs.append(
                                    ProvenanceInput(
                                        kind="take",
                                        ref=sc.active_take_id,
                                        role="source_mix_take",
                                        sha256=stk.artifact_sha256 if stk else None,
                                        range_bars=[sc.start_bar, sc.end_bar],
                                    )
                                )
                    take = Take(
                        id=take_id,
                        artifact_sha256=digest,
                        artifact_ext=ext,
                        adapter=f"explode:{separator_adapter}",
                        params={
                            "source_track_id": source_track_id,
                            "role": role,
                            "warped": warp_to_grid_enabled,
                            "detected_bpm": detected_bpm,
                            "_deps_components": deps_components,
                        },
                        deps_hash=deps_hash,
                        created_at=_utc_now(),
                        metrics=compute_metrics(seg, self.data.sample_rate),
                        provenance=Provenance(
                            operation="explode_mix",
                            producer=f"explode:{separator_adapter}",
                            model=str(sep_res.metadata.get("backend") or separator_adapter),
                            inputs=explode_inputs,
                            params={
                                "role": role,
                                "bars": [r0, r1],
                                "warped": bool(warp_to_grid_enabled),
                                "warp_backend": warp_backend,
                                "detected_bpm": detected_bpm,
                            },
                            created_at=_utc_now(),
                        ),
                    )
                    self.data.takes[take_id] = take
                    clip = Clip(id=_new_id(f"clip-{track.id}"), start_bar=r0, end_bar=r1, active_take_id=take_id)
                    track.clips = [c for c in track.clips if not c.overlaps(r0, r1)] + [clip]
                    track.clips.sort(key=lambda c: c.start_bar)
                    created_clips.append({"clip_id": clip.id, "take_id": take_id, "bars": [r0, r1]})

                stems_report[track.id] = {
                    "role": role,
                    "clips": created_clips,
                    "anchor_sha256": anchor_sha,
                    "anchor_range_bars": anchor_bars,
                    "notes_count": notes_written,
                    "skipped_pinned_bars": skipped_bars,
                }

            muted_source = False
            if source_track_id is not None and mute_source_track:
                self.data.get_track(source_track_id).mix.mute = True
                muted_source = True

            self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
            return {
                "bars": [start_bar, end_bar],
                "source_track_id": source_track_id,
                "muted_source": muted_source,
                "detected_bpm": detected_bpm,
                "warped": warp_to_grid_enabled,
                "separator_metadata": sep_res.metadata,
                "stems": stems_report,
            }

    # ── Targeted Region Planning, Rendering & Splicing ─────────────────

    def _build_generate_request(
        self,
        track: Track,
        start_bar: int,
        end_bar: int,
        *,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        abc: str | None = None,
        context_audio: dict[str, Path] | None = None,
        collar_samples: int = 0,
    ) -> GenerateRequest:
        merged_params = {**track.default_renderer.params, **(params or {})}
        t0, t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        lane = load_symbolic_lane(track, self.store)
        region_notes = [n for n in lane.notes if n.start_tick < t1 and n.end_tick > t0]
        region_lyrics = [l for l in lane.lyrics if t0 <= l.start_tick < t1]
        prior_chords = [c for c in self.data.grid.chords if c.tick <= t0]
        region_chords = ([prior_chords[-1]] if prior_chords else []) + [
            c for c in self.data.grid.chords if t0 < c.tick < t1
        ]
        duration_samples = self.beat_grid.bar_range_duration_samples(start_bar, end_bar)
        return GenerateRequest(
            track_id=track.id,
            role=track.role,
            start_bar=start_bar,
            end_bar=end_bar,
            duration_samples=duration_samples,
            sample_rate=self.data.sample_rate,
            ppq=self.data.ppq,
            grid=self.data.grid,
            notes=region_notes,
            lyrics=region_lyrics,
            chords=region_chords,
            identity=track.identity,
            params=merged_params,
            seed=seed,
            context_audio=dict(context_audio or {}),
            abc=abc,
            collar_samples=max(0, int(collar_samples)),
        )

    def _resolve_anchor_wav(
        self,
        track: Track,
        tmp_dir: Path,
        anchor_audio_path: Path | str | None = None,
    ) -> Path:
        if anchor_audio_path is not None:
            p = Path(anchor_audio_path)
            if not p.is_file():
                raise FileNotFoundError(f"Anchor audio file not found: {p}")
            return p
        digest = track.identity.artifact_sha256
        if not digest:
            raise ValueError(
                f"Track {track.id!r} has no identity.artifact_sha256 anchor and no anchor_audio_path was provided"
            )
        ext = "flac" if (self.store.path_for(digest, "flac")).is_file() else "wav"
        audio, sr = self.store.get_audio(digest, ext)
        out = tmp_dir / f"anchor-{track.id}.wav"
        write_audio_file(out, audio, sr)
        return out

    def _materialize_context_audio(
        self,
        tmp_dir: Path,
        track: Track,
        start_bar: int,
        end_bar: int,
        *,
        context_bars: int = 2,
        always_write_window_base: bool = False,
    ) -> tuple[dict[str, Path], dict[str, Path], dict[str, Any]]:
        """Write pre/post-roll, base window, anchor, and active sibling stem WAVs into `tmp_dir`."""
        pad = max(0, int(context_bars))
        ctx_start = max(1, start_bar - pad)
        ctx_end = min(max(self.total_bars(), end_bar), end_bar + pad)
        if ctx_end < end_bar:
            ctx_end = end_bar

        context_audio: dict[str, Path] = {}
        sibling_stems: dict[str, Path] = {}

        if ctx_start < start_bar and any(c.overlaps(ctx_start, start_bar) for c in track.clips):
            pre_audio = self.assemble_track_audio(track, ctx_start, start_bar)
            pre_path = tmp_dir / f"pre_roll-{track.id}.wav"
            write_audio_file(pre_path, pre_audio, self.data.sample_rate)
            context_audio["pre_roll"] = pre_path

        if ctx_end > end_bar and any(c.overlaps(end_bar, ctx_end) for c in track.clips):
            post_audio = self.assemble_track_audio(track, end_bar, ctx_end)
            post_path = tmp_dir / f"post_roll-{track.id}.wav"
            write_audio_file(post_path, post_audio, self.data.sample_rate)
            context_audio["post_roll"] = post_path

        if always_write_window_base or any(c.overlaps(ctx_start, ctx_end) for c in track.clips):
            base_audio = self.assemble_track_audio(track, ctx_start, ctx_end)
            base_path = tmp_dir / f"window_base-{track.id}.wav"
            write_audio_file(base_path, base_audio, self.data.sample_rate)
            context_audio["window_base"] = base_path

        any_solo = any(t.mix.solo for t in self.data.tracks if t.id != track.id)
        for other in self.data.tracks:
            if other.id == track.id:
                continue
            if other.mix.mute or (any_solo and not other.mix.solo):
                continue
            if not any(c.overlaps(ctx_start, ctx_end) for c in other.clips):
                continue
            sib_audio = self.assemble_track_audio(other, ctx_start, ctx_end)
            sib_path = tmp_dir / f"sibling-{other.id}.wav"
            write_audio_file(sib_path, sib_audio, self.data.sample_rate)
            sibling_stems[other.id] = sib_path
            context_audio[f"sibling:{other.id}"] = sib_path

        if track.identity.type == "audio_anchor" and track.identity.artifact_sha256:
            try:
                context_audio["anchor"] = self._resolve_anchor_wav(track, tmp_dir)
            except FileNotFoundError:
                pass

        ctx_t0 = self.beat_grid.bar_to_tick(ctx_start)
        edit_t0, edit_t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        ctx_t0_sec = self.beat_grid.tick_to_seconds(ctx_t0)
        mask_start_sec = self.beat_grid.tick_to_seconds(edit_t0) - ctx_t0_sec
        mask_end_sec = self.beat_grid.tick_to_seconds(edit_t1) - ctx_t0_sec

        ctx_s0, ctx_s1 = self.beat_grid.bar_range_to_samples(ctx_start, ctx_end)
        edit_s0, edit_s1 = self.beat_grid.bar_range_to_samples(start_bar, end_bar)

        meta = {
            "ctx_start_bar": ctx_start,
            "ctx_end_bar": ctx_end,
            "mask_start_sec": mask_start_sec,
            "mask_end_sec": mask_end_sec,
            "ctx_samples": ctx_s1 - ctx_s0,
            "edit_offset_samples": edit_s0 - ctx_s0,
            "edit_samples": edit_s1 - edit_s0,
        }
        return context_audio, sibling_stems, meta

    def _run_timbre_match_on_array(
        self,
        audio: np.ndarray,
        track: Track,
        tmp_dir: Path,
        *,
        timbre_adapter: str = "timbre_locker",
        anchor_audio_path: Path | str | None = None,
        timbre_params: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        locker = self.registry.get_timbre_locker(timbre_adapter)
        anchor_wav = self._resolve_anchor_wav(track, tmp_dir, anchor_audio_path=anchor_audio_path)
        src_wav = tmp_dir / f"timbre-src-{track.id}.wav"
        write_audio_file(src_wav, audio, self.data.sample_rate)
        res = locker.match_timbre(
            TimbreRequest(
                source_audio_path=src_wav,
                anchor_audio_path=anchor_wav,
                sample_rate=self.data.sample_rate,
                role=track.role,
                params=dict(timbre_params or {}),
            )
        )
        matched = fit_to_samples(res.audio, len(audio))
        return matched, {"timbre_adapter": res.adapter, "timbre_params": dict(res.params)}

    def _commit_region_patch(
        self,
        track: Track,
        start_bar: int,
        end_bar: int,
        patch_audio: np.ndarray,
        *,
        adapter: str,
        take_params: dict[str, Any],
        seed: int | None,
        crossfade_ms: float,
        provenance: Provenance | None = None,
    ) -> Take:
        """Splice `patch_audio` non-destructively into an enclosing clip or create/replace an exact clip."""
        duration_samples = self.beat_grid.bar_range_duration_samples(start_bar, end_bar)
        patch = fit_to_samples(patch_audio, duration_samples)

        def _attach_parent_input(prov: Provenance | None, parent_id: str | None, *, spliced: bool) -> Provenance | None:
            if prov is None:
                return None
            inputs = list(prov.inputs)
            if parent_id and not any(i.kind == "take" and i.ref == parent_id for i in inputs):
                ptk = self.data.takes.get(parent_id)
                inputs.append(
                    ProvenanceInput(
                        kind="take",
                        ref=parent_id,
                        role="spliced_base" if spliced else "previous_take",
                        sha256=ptk.artifact_sha256 if ptk else None,
                    )
                )
            return Provenance(
                operation=prov.operation,
                producer=prov.producer,
                model=prov.model,
                lora=prov.lora,
                inputs=inputs,
                params=dict(prov.params),
                seed=prov.seed if prov.seed is not None else seed,
                actor=prov.actor,
                created_at=prov.created_at or _utc_now(),
            )

        enclosing = next((c for c in track.clips if c.start_bar <= start_bar and c.end_bar >= end_bar), None)
        if enclosing is not None and (enclosing.start_bar < start_bar or enclosing.end_bar > end_bar):
            prev_take = self.data.takes[enclosing.active_take_id]
            base_audio, _ = self.store.get_audio(prev_take.artifact_sha256, prev_take.artifact_ext)
            clip_s0, _ = self.beat_grid.bar_range_to_samples(enclosing.start_bar, enclosing.end_bar)
            edit_s0, edit_s1 = self.beat_grid.bar_range_to_samples(start_bar, end_bar)
            xf_samples = int(round((crossfade_ms / 1000.0) * self.data.sample_rate))
            spliced = splice_region(
                base_audio,
                patch,
                edit_s0 - clip_s0,
                edit_s1 - clip_s0,
                crossfade_samples=xf_samples,
            )
            digest, ext = self.store.put_audio(spliced, self.data.sample_rate)
            deps_hash, deps_components = compute_region_deps(
                self.data, track, enclosing.start_bar, enclosing.end_bar, self.store
            )
            take_id = _new_id("take")
            take = Take(
                id=take_id,
                artifact_sha256=digest,
                artifact_ext=ext,
                adapter=adapter,
                params={
                    **take_params,
                    "_spliced_bars": [start_bar, end_bar],
                    "_crossfade_ms": crossfade_ms,
                    "_deps_components": deps_components,
                },
                seed=seed,
                deps_hash=deps_hash,
                parent_take_id=prev_take.id,
                created_at=_utc_now(),
                metrics=compute_metrics(spliced, self.data.sample_rate),
                provenance=_attach_parent_input(provenance, prev_take.id, spliced=True),
            )
            self.data.takes[take_id] = take
            enclosing.takes.append(take_id)
            enclosing.active_take_id = take_id
            enclosing.stale = False
            enclosing.stale_reasons = []
            return take

        digest, ext = self.store.put_audio(patch, self.data.sample_rate)
        deps_hash, deps_components = compute_region_deps(self.data, track, start_bar, end_bar, self.store)
        existing_exact = next((c for c in track.clips if c.start_bar == start_bar and c.end_bar == end_bar), None)
        overlapping = [c for c in track.clips if c.overlaps(start_bar, end_bar)]
        if existing_exact is None and overlapping:
            # Cross-clip partial overlap: preserve untouched outer audio across the union span and link all overlapped takes!
            u_start = min(start_bar, min(c.start_bar for c in overlapping))
            u_end = max(end_bar, max(c.end_bar for c in overlapping))
            base_u = self.assemble_track_audio(track, u_start, u_end)
            u_s0, _ = self.beat_grid.bar_range_to_samples(u_start, u_end)
            edit_s0, edit_s1 = self.beat_grid.bar_range_to_samples(start_bar, end_bar)
            xf_samples = int(round((crossfade_ms / 1000.0) * self.data.sample_rate))
            spliced_u = splice_region(
                base_u,
                patch,
                edit_s0 - u_s0,
                edit_s1 - u_s0,
                crossfade_samples=xf_samples,
            )
            u_digest, u_ext = self.store.put_audio(spliced_u, self.data.sample_rate)
            u_deps_hash, u_deps_components = compute_region_deps(self.data, track, u_start, u_end, self.store)
            first_parent_id = overlapping[0].active_take_id
            u_prov = _attach_parent_input(provenance, first_parent_id, spliced=True)
            if u_prov is not None:
                for ov_c in overlapping[1:]:
                    otk = self.data.takes.get(ov_c.active_take_id)
                    if not any(i.kind == "take" and i.ref == ov_c.active_take_id for i in u_prov.inputs):
                        u_prov.inputs.append(
                            ProvenanceInput(
                                kind="take",
                                ref=ov_c.active_take_id,
                                role="spliced_base",
                                sha256=otk.artifact_sha256 if otk else None,
                                range_bars=[ov_c.start_bar, ov_c.end_bar],
                            )
                        )
            take_id = _new_id("take")
            take = Take(
                id=take_id,
                artifact_sha256=u_digest,
                artifact_ext=u_ext,
                adapter=adapter,
                params={
                    **take_params,
                    "_spliced_bars": [start_bar, end_bar],
                    "_crossfade_ms": crossfade_ms,
                    "_deps_components": u_deps_components,
                },
                seed=seed,
                deps_hash=u_deps_hash,
                parent_take_id=first_parent_id,
                created_at=_utc_now(),
                metrics=compute_metrics(spliced_u, self.data.sample_rate),
                provenance=u_prov,
            )
            self.data.takes[take_id] = take
            clip = Clip(id=_new_id(f"clip-{track.id}"), start_bar=u_start, end_bar=u_end, active_take_id=take_id)
            track.clips = [c for c in track.clips if not c.overlaps(u_start, u_end)] + [clip]
            track.clips.sort(key=lambda c: c.start_bar)
            return take

        parent_id = existing_exact.active_take_id if existing_exact else None
        take_id = _new_id("take")
        take = Take(
            id=take_id,
            artifact_sha256=digest,
            artifact_ext=ext,
            adapter=adapter,
            params={**take_params, "_deps_components": deps_components},
            seed=seed,
            deps_hash=deps_hash,
            parent_take_id=parent_id,
            created_at=_utc_now(),
            metrics=compute_metrics(patch, self.data.sample_rate),
            provenance=_attach_parent_input(provenance, parent_id, spliced=False),
        )
        self.data.takes[take_id] = take
        if existing_exact is not None:
            existing_exact.takes.append(take_id)
            existing_exact.active_take_id = take_id
            existing_exact.stale = False
            existing_exact.stale_reasons = []
        else:
            clip = Clip(id=_new_id(f"clip-{track.id}"), start_bar=start_bar, end_bar=end_bar, active_take_id=take_id)
            track.clips = [c for c in track.clips if not c.overlaps(start_bar, end_bar)] + [clip]
            track.clips.sort(key=lambda c: c.start_bar)
        return take

    def plan_region(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        adapter: str | None = None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Request a symbolic plan (e.g., score.abc) for a track without rendering audio yet."""
        track = self.data.get_track(track_id)
        check_can_mutate_symbolic(track, start_bar, end_bar)

        adapter_name = adapter or track.default_renderer.adapter
        gen = self.registry.get_generator(adapter_name)
        plan_fn = getattr(gen, "plan", None)
        if not callable(plan_fn):
            raise TypeError(f"Adapter {adapter_name!r} does not support symbolic planning")

        req = self._build_generate_request(track, start_bar, end_bar, params=params, seed=seed, abc=None)
        plan_res = plan_fn(req)
        digest: str | None = None
        if plan_res.abc is not None and plan_res.abc.strip():
            digest = self.store.put_text(plan_res.abc, ext="abc")
            track.symbolic.abc_artifact = digest
            plan_inputs: list[ProvenanceInput] = []
            if track.symbolic.notes_artifact:
                plan_inputs.append(ProvenanceInput(kind="symbolic", ref=track.symbolic.notes_artifact, role="notes", sha256=track.symbolic.notes_artifact))
            if track.identity.prompt:
                plan_inputs.append(ProvenanceInput(kind="prompt", ref=track.identity.prompt, role="track_prompt"))
            track.symbolic.provenance = Provenance(
                operation="plan_region",
                producer=plan_res.adapter,
                inputs=plan_inputs,
                params={**dict(plan_res.params), "bars": [start_bar, end_bar]},
                seed=plan_res.seed,
                created_at=_utc_now(),
            )
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return {
            "track_id": track.id,
            "bars": [start_bar, end_bar],
            "adapter": plan_res.adapter,
            "abc_artifact": digest,
            "abc": plan_res.abc,
            "truncated": bool(plan_res.truncated),
            "seed": plan_res.seed,
            "params": dict(plan_res.params),
        }

    def render_region(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        adapter: str | None = None,
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        crossfade_ms: float = 20.0,
        collar_ms: float | None = None,
        context_bars: int = 2,
        lock_timbre: bool = False,
        timbre_adapter: str = "timbre_locker",
        timbre_params: dict[str, Any] | None = None,
    ) -> Take:
        """Render [start_bar, end_bar) on a track, preserving untouched audio outside the range."""
        track = self.data.get_track(track_id)
        check_can_mutate_audio(track, start_bar, end_bar)

        adapter_name = adapter or track.default_renderer.adapter
        gen = self.registry.get_generator(adapter_name)
        stored_abc = load_abc_score(track, self.store)

        enclosing = next((c for c in track.clips if c.start_bar <= start_bar and c.end_bar >= end_bar), None)
        is_splice = enclosing is not None and (enclosing.start_bar < start_bar or enclosing.end_bar > end_bar)
        if collar_ms is None:
            eff_collar_ms = min(100.0, max(0.0, crossfade_ms)) if (gen.requires_gpu and is_splice) else 0.0
        else:
            eff_collar_ms = max(0.0, min(200.0, float(collar_ms)))
        collar_samples = int(round((eff_collar_ms / 1000.0) * self.data.sample_rate))

        with tempfile.TemporaryDirectory(prefix="daw-render-") as tmpdir:
            tmp = Path(tmpdir)
            ctx_audio, _, _ = self._materialize_context_audio(
                tmp, track, start_bar, end_bar, context_bars=context_bars
            )
            req = self._build_generate_request(
                track,
                start_bar,
                end_bar,
                params=params,
                seed=seed,
                abc=stored_abc,
                context_audio=ctx_audio,
                collar_samples=collar_samples,
            )
            res = gen.generate(req)
            patch_audio = trim_collar(
                res.audio,
                req.duration_samples,
                pre_collar=collar_samples,
                post_collar=collar_samples,
            )

            extra_take_params: dict[str, Any] = {}
            rendered_abc = res.extra_artifacts.get("abc")
            if isinstance(rendered_abc, str) and rendered_abc.strip():
                extra_take_params["_abc_artifact"] = self.store.put_text(rendered_abc, ext="abc")
            if ctx_audio:
                extra_take_params["_context_audio_keys"] = sorted(ctx_audio.keys())
            if eff_collar_ms > 0.0:
                extra_take_params["_collar_ms"] = eff_collar_ms

            if lock_timbre:
                patch_audio, timbre_meta = self._run_timbre_match_on_array(
                    patch_audio,
                    track,
                    tmp,
                    timbre_adapter=timbre_adapter,
                    timbre_params=timbre_params,
                )
                extra_take_params["_timbre_locked"] = timbre_meta

        render_inputs: list[ProvenanceInput] = []
        if track.symbolic.notes_artifact:
            render_inputs.append(
                ProvenanceInput(kind="symbolic", ref=track.symbolic.notes_artifact, role="symbolic_guide", sha256=track.symbolic.notes_artifact, range_bars=[start_bar, end_bar])
            )
        if track.symbolic.abc_artifact:
            render_inputs.append(
                ProvenanceInput(kind="symbolic", ref=track.symbolic.abc_artifact, role="abc_score", sha256=track.symbolic.abc_artifact)
            )
        if track.identity.artifact_sha256:
            render_inputs.append(
                ProvenanceInput(
                    kind="anchor",
                    ref=f"{track.id}:identity",
                    role="timbre_anchor",
                    sha256=track.identity.artifact_sha256,
                    range_bars=track.identity.anchor_range_bars,
                )
            )
        elif track.identity.prompt:
            render_inputs.append(ProvenanceInput(kind="prompt", ref=track.identity.prompt, role="timbre_prompt"))
        for ctx_key in sorted(extra_take_params.get("_context_audio_keys", [])):
            if ctx_key == "pre_roll":
                pre_clip = next((c for c in reversed(track.clips) if c.end_bar <= start_bar), None)
                ptk = self.data.takes.get(pre_clip.active_take_id) if pre_clip else None
                render_inputs.append(
                    ProvenanceInput(
                        kind="take" if pre_clip else "pre_roll",
                        ref=pre_clip.active_take_id if pre_clip else f"{track.id}@bars:{max(1, start_bar - context_bars)}..{start_bar}",
                        role="prefix_inpaint" if res.params.get("prefix_inpaint") else "pre_roll",
                        sha256=ptk.artifact_sha256 if ptk else None,
                        range_bars=[pre_clip.start_bar, pre_clip.end_bar] if pre_clip else [max(1, start_bar - context_bars), start_bar],
                    )
                )
            elif ctx_key.startswith("sibling:"):
                sib_id = ctx_key.split(":", 1)[1]
                render_inputs.append(ProvenanceInput(kind="sibling_stem", ref=sib_id, role="context_stem", range_bars=[start_bar, end_bar]))
        res_meta = res.extra_artifacts.get("metadata", {}) if isinstance(res.extra_artifacts, dict) else {}
        render_prov = Provenance(
            operation="render_region",
            producer=res.adapter,
            model=str(res_meta.get("config_path") or res.params.get("config_path") or res.params.get("backend") or "") or None,
            lora=str(res.params.get("lora_path") or res_meta.get("lora_path") or "") or None,
            inputs=render_inputs,
            params={
                **{k: v for k, v in (params or {}).items() if not str(k).startswith("_")},
                **{k: v for k, v in res.params.items() if not str(k).startswith("_")},
                "track_id": track.id,
                "bars": [start_bar, end_bar],
                "crossfade_ms": crossfade_ms,
                "lock_timbre": bool(lock_timbre),
            },
            seed=res.seed,
            created_at=_utc_now(),
        )

        return self._commit_region_patch(
            track,
            start_bar,
            end_bar,
            patch_audio,
            adapter=res.adapter,
            take_params={**res.params, **extra_take_params},
            seed=res.seed,
            crossfade_ms=crossfade_ms,
            provenance=render_prov,
        )

    def inpaint_region(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        adapter: str = "inpainter",
        prompt: str = "",
        lyrics: str = "",
        params: dict[str, Any] | None = None,
        seed: int | None = None,
        context_bars: int = 2,
        crossfade_ms: float = 20.0,
        collar_ms: float | None = None,
        lock_timbre: bool = False,
        timbre_adapter: str = "timbre_locker",
        timbre_params: dict[str, Any] | None = None,
    ) -> Take:
        """Locally regenerate [start_bar, end_bar) with pre/post-roll and sibling stem context."""
        track = self.data.get_track(track_id)
        check_can_mutate_audio(track, start_bar, end_bar)
        inpainter = self.registry.get_inpainter(adapter)

        t0, t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        lane = load_symbolic_lane(track, self.store)
        eff_lyrics = lyrics or " ".join(l.text for l in lane.lyrics if t0 <= l.start_tick < t1)
        eff_prompt = prompt or track.identity.prompt or f"{track.role}, {int(round(self.data.grid.tempo_events[0].bpm))} BPM"
        eff_collar_ms = (
            min(100.0, max(0.0, crossfade_ms))
            if collar_ms is None
            else max(0.0, min(200.0, float(collar_ms)))
        )

        with tempfile.TemporaryDirectory(prefix="daw-inpaint-") as tmpdir:
            tmp = Path(tmpdir)
            ctx_audio, sibling_stems, meta = self._materialize_context_audio(
                tmp,
                track,
                start_bar,
                end_bar,
                context_bars=context_bars,
                always_write_window_base=True,
            )
            ctx_dur_sec = float(meta["ctx_samples"]) / float(self.data.sample_rate)
            collar_sec = eff_collar_ms / 1000.0
            # Expand the neural repaint mask slightly by +-collar_sec inside the context window so
            # mask-edge discontinuities fall outside [start_bar, end_bar) and are discarded when splicing.
            mask_start = max(0.0, float(meta["mask_start_sec"]) - collar_sec)
            mask_end = min(ctx_dur_sec, float(meta["mask_end_sec"]) + collar_sec)

            req_params = dict(params or {})
            if "bpm" not in req_params and self.data.grid.tempo_events:
                req_params["bpm"] = int(round(self.data.grid.tempo_events[0].bpm))
            if "keyscale" not in req_params and self.data.grid.key:
                k = self.data.grid.key
                req_params["keyscale"] = f"{k[:-1]} minor" if k.endswith("m") and len(k) >= 2 else f"{k} major"
            if "timesignature" not in req_params and self.data.grid.time_signatures:
                req_params["timesignature"] = str(self.data.grid.time_signatures[0].numerator)

            base_audio_path = ctx_audio["window_base"]
            src_tid = req_params.pop("source_track_id", None)
            if src_tid == "__active_mix__":
                # Condition on the sum of all currently unmuted tracks (ideal for bottom-up `lego` layers)
                ctx_sb, ctx_eb = int(meta["ctx_start_bar"]), int(meta["ctx_end_bar"])
                ctx_n = int(meta["ctx_samples"])
                tracks_audio = [
                    (self.assemble_track_audio(t, ctx_sb, ctx_eb), t.mix)
                    for t in self.data.tracks
                    if t.id != track.id
                ]
                mixed_ctx = bounce_tracks(tracks_audio, ctx_n) if tracks_audio else np.zeros((ctx_n, 2), dtype=np.float32)
                base_audio_path = tmp / "active_mix_context.wav"
                write_audio_file(base_audio_path, mixed_ctx, self.data.sample_rate)
            elif isinstance(src_tid, str) and src_tid.strip():
                src_track = self.data.get_track(src_tid.strip())
                ctx_sb, ctx_eb = int(meta["ctx_start_bar"]), int(meta["ctx_end_bar"])
                src_arr = self.assemble_track_audio(src_track, ctx_sb, ctx_eb)
                base_audio_path = tmp / f"src_{src_track.id}.wav"
                write_audio_file(base_audio_path, src_arr, self.data.sample_rate)

            inpaint_req = InpaintRequest(
                base_audio_path=base_audio_path,
                mask_start_sec=mask_start,
                mask_end_sec=mask_end,
                sample_rate=self.data.sample_rate,
                prompt=eff_prompt,
                lyrics=eff_lyrics,
                identity=track.identity,
                context_stems=sibling_stems,
                params=req_params,
                seed=seed,
            )
            res = inpainter.inpaint(inpaint_req)

            # Extract the masked [start_bar, end_bar) region whether adapter returned full window or patch only
            edit_off = int(meta["edit_offset_samples"])
            edit_len = int(meta["edit_samples"])
            ctx_len = int(meta["ctx_samples"])
            if abs(len(res.audio) - ctx_len) < abs(len(res.audio) - edit_len):
                full_win = fit_to_samples(res.audio, ctx_len)
                patch_audio = full_win[edit_off : edit_off + edit_len]
            else:
                patch_audio = fit_to_samples(res.audio, edit_len)

            extra_params: dict[str, Any] = {
                "_inpaint_window_bars": [meta["ctx_start_bar"], meta["ctx_end_bar"]],
                "_context_stems": sorted(sibling_stems.keys()),
                **({"_collar_ms": eff_collar_ms} if eff_collar_ms > 0.0 else {}),
            }
            if lock_timbre:
                patch_audio, timbre_meta = self._run_timbre_match_on_array(
                    patch_audio,
                    track,
                    tmp,
                    timbre_adapter=timbre_adapter,
                    timbre_params=timbre_params,
                )
                extra_params["_timbre_locked"] = timbre_meta

        inpaint_inputs: list[ProvenanceInput] = []
        if track.identity.artifact_sha256:
            inpaint_inputs.append(
                ProvenanceInput(kind="anchor", ref=f"{track.id}:identity", role="timbre_anchor", sha256=track.identity.artifact_sha256, range_bars=track.identity.anchor_range_bars)
            )
        for sib_id in sorted(extra_params.get("_context_stems", [])):
            inpaint_inputs.append(ProvenanceInput(kind="sibling_stem", ref=sib_id, role="context_stem", range_bars=extra_params.get("_inpaint_window_bars")))
        if eff_prompt:
            inpaint_inputs.append(ProvenanceInput(kind="prompt", ref=eff_prompt, role="inpaint_prompt"))
        if eff_lyrics:
            inpaint_inputs.append(ProvenanceInput(kind="prompt", ref=eff_lyrics, role="lyrics"))
        inpaint_meta = res.extra_artifacts.get("metadata", {}) if isinstance(res.extra_artifacts, dict) else {}
        inpaint_prov = Provenance(
            operation="inpaint_region",
            producer=res.adapter,
            model=str(inpaint_meta.get("config_path") or res.params.get("config_path") or res.params.get("backend") or "") or None,
            lora=str(res.params.get("lora_path") or inpaint_meta.get("lora_path") or "") or None,
            inputs=inpaint_inputs,
            params={
                **{k: v for k, v in (params or {}).items() if not str(k).startswith("_")},
                **{k: v for k, v in res.params.items() if not str(k).startswith("_")},
                "track_id": track.id,
                "bars": [start_bar, end_bar],
                "context_bars": context_bars,
                "lock_timbre": bool(lock_timbre),
            },
            seed=res.seed,
            created_at=_utc_now(),
        )

        return self._commit_region_patch(
            track,
            start_bar,
            end_bar,
            patch_audio,
            adapter=res.adapter,
            take_params={**res.params, **extra_params},
            seed=res.seed,
            crossfade_ms=crossfade_ms,
            provenance=inpaint_prov,
        )

    def lock_timbre(
        self,
        track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        adapter: str = "timbre_locker",
        anchor_audio_path: Path | str | None = None,
        params: dict[str, Any] | None = None,
        crossfade_ms: float = 20.0,
    ) -> Take:
        """Match the timbre of [start_bar, end_bar) on a track to its identity anchor clip."""
        track = self.data.get_track(track_id)
        check_can_mutate_audio(track, start_bar, end_bar)
        source_audio = self.assemble_track_audio(track, start_bar, end_bar)

        with tempfile.TemporaryDirectory(prefix="daw-timbre-") as tmpdir:
            tmp = Path(tmpdir)
            matched, timbre_meta = self._run_timbre_match_on_array(
                source_audio,
                track,
                tmp,
                timbre_adapter=adapter,
                anchor_audio_path=anchor_audio_path,
                timbre_params=params,
            )

        timbre_inputs: list[ProvenanceInput] = []
        if anchor_audio_path is not None:
            timbre_inputs.append(ProvenanceInput(kind="external_file", ref=str(anchor_audio_path), role="timbre_anchor"))
        elif track.identity.artifact_sha256:
            timbre_inputs.append(
                ProvenanceInput(kind="anchor", ref=f"{track.id}:identity", role="timbre_anchor", sha256=track.identity.artifact_sha256, range_bars=track.identity.anchor_range_bars)
            )
        timbre_prov = Provenance(
            operation="lock_timbre",
            producer=timbre_meta["timbre_adapter"],
            inputs=timbre_inputs,
            params={**dict(timbre_meta["timbre_params"]), "track_id": track.id, "bars": [start_bar, end_bar]},
            created_at=_utc_now(),
        )

        return self._commit_region_patch(
            track,
            start_bar,
            end_bar,
            matched,
            adapter=timbre_meta["timbre_adapter"],
            take_params={
                **timbre_meta["timbre_params"],
                "_anchor_sha256": track.identity.artifact_sha256 if anchor_audio_path is None else None,
            },
            seed=None,
            crossfade_ms=crossfade_ms,
            provenance=timbre_prov,
        )

    def select_take(self, track_id: str, clip_id: str, take_id: str) -> Clip:
        track = self.data.get_track(track_id)
        clip = next((c for c in track.clips if c.id == clip_id), None)
        if clip is None:
            raise KeyError(f"Unknown clip {clip_id!r} on track {track_id!r}")
        if take_id not in clip.takes or take_id not in self.data.takes:
            raise KeyError(f"Unknown take {take_id!r} for clip {clip_id!r}")
        check_can_mutate_audio(track, clip.start_bar, clip.end_bar)
        clip.active_take_id = take_id
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return clip

    def split_clip(self, track_id: str, split_bar: int) -> tuple[Clip, Clip]:
        """Split an existing clip strictly containing `split_bar` into left and right clips, preserving all takes."""
        track = self.data.get_track(track_id)
        clip = next((c for c in track.clips if c.start_bar < split_bar < c.end_bar), None)
        if clip is None:
            raise ValueError(f"No clip on track {track_id!r} strictly contains bar {split_bar}")
        check_can_mutate_audio(track, clip.start_bar, clip.end_bar)

        cs0, cs1 = self.beat_grid.bar_range_to_samples(clip.start_bar, clip.end_bar)
        cut_sample = self.beat_grid.bar_range_duration_samples(clip.start_bar, split_bar)
        total_len = cs1 - cs0
        cut_sample = max(1, min(total_len - 1, cut_sample))

        left_takes: list[str] = []
        right_takes: list[str] = []
        left_active = ""
        right_active = ""

        for old_tid in clip.takes:
            old_take = self.data.takes[old_tid]
            arr, _ = self.store.get_audio(old_take.artifact_sha256, old_take.artifact_ext)
            arr = fit_to_samples(arr, total_len)
            left_arr = arr[:cut_sample]
            right_arr = arr[cut_sample:]

            l_dig, l_ext = self.store.put_audio(left_arr, self.data.sample_rate)
            r_dig, r_ext = self.store.put_audio(right_arr, self.data.sample_rate)
            l_id = _new_id("take")
            r_id = _new_id("take")
            self.data.takes[l_id] = Take(
                id=l_id,
                artifact_sha256=l_dig,
                artifact_ext=l_ext,
                adapter=old_take.adapter,
                params={**old_take.params, "_split_from": old_tid, "_split_side": "left"},
                seed=old_take.seed,
                deps_hash=old_take.deps_hash,
                parent_take_id=old_tid,
                created_at=_utc_now(),
                metrics=compute_metrics(left_arr, self.data.sample_rate),
                provenance=Provenance(
                    operation="split_clip",
                    producer="daw_core",
                    inputs=[ProvenanceInput(kind="take", ref=old_tid, role="split_source", sha256=old_take.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                    params={"track_id": track.id, "split_bar": split_bar, "side": "left", "bars": [clip.start_bar, split_bar]},
                    seed=old_take.seed,
                    created_at=_utc_now(),
                ),
            )
            self.data.takes[r_id] = Take(
                id=r_id,
                artifact_sha256=r_dig,
                artifact_ext=r_ext,
                adapter=old_take.adapter,
                params={**old_take.params, "_split_from": old_tid, "_split_side": "right"},
                seed=old_take.seed,
                deps_hash=old_take.deps_hash,
                parent_take_id=old_tid,
                created_at=_utc_now(),
                metrics=compute_metrics(right_arr, self.data.sample_rate),
                provenance=Provenance(
                    operation="split_clip",
                    producer="daw_core",
                    inputs=[ProvenanceInput(kind="take", ref=old_tid, role="split_source", sha256=old_take.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                    params={"track_id": track.id, "split_bar": split_bar, "side": "right", "bars": [split_bar, clip.end_bar]},
                    seed=old_take.seed,
                    created_at=_utc_now(),
                ),
            )
            left_takes.append(l_id)
            right_takes.append(r_id)
            if old_tid == clip.active_take_id:
                left_active = l_id
                right_active = r_id

        left_clip = Clip(
            id=_new_id(f"clip-{track.id}"),
            start_bar=clip.start_bar,
            end_bar=split_bar,
            active_take_id=left_active or left_takes[-1],
            takes=left_takes,
            stale=clip.stale,
            stale_reasons=list(clip.stale_reasons),
        )
        right_clip = Clip(
            id=_new_id(f"clip-{track.id}"),
            start_bar=split_bar,
            end_bar=clip.end_bar,
            active_take_id=right_active or right_takes[-1],
            takes=right_takes,
            stale=clip.stale,
            stale_reasons=list(clip.stale_reasons),
        )
        track.clips = [c for c in track.clips if c.id != clip.id] + [left_clip, right_clip]
        track.clips.sort(key=lambda c: c.start_bar)
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return left_clip, right_clip

    def comp_region(
        self,
        target_track_id: str,
        source_track_id: str,
        start_bar: int,
        end_bar: int,
        *,
        start_beat: float = 1.0,
        end_beat: float = 1.0,
        crossfade_ms: float = 25.0,
        gain_db: float = 0.0,
        pin: bool = False,
    ) -> Take:
        """Copy audio from `source_track_id` over [start_bar:start_beat, end_bar:end_beat) into `target_track_id` with smooth crossfade."""
        target = self.data.get_track(target_track_id)
        source = self.data.get_track(source_track_id)
        if target.id == source.id:
            raise ValueError("Source and target track must be different for comp_region")

        t0 = self.beat_grid.bar_beat_to_tick(start_bar, start_beat)
        t1 = self.beat_grid.bar_beat_to_tick(end_bar, end_beat)
        if t1 <= t0:
            raise ValueError(
                f"Empty comp range: {start_bar}:{start_beat} .. {end_bar}:{end_beat}"
            )

        span_start_bar = start_bar
        span_end_bar = end_bar if end_beat <= 1.0 else end_bar + 1
        check_can_mutate_audio(target, span_start_bar, span_end_bar)

        edit_s0 = int(round(self.beat_grid.tick_to_seconds(t0) * self.data.sample_rate))
        edit_s1 = int(round(self.beat_grid.tick_to_seconds(t1) * self.data.sample_rate))
        span_s0, span_s1 = self.beat_grid.bar_range_to_samples(span_start_bar, span_end_bar)
        edit_s0 = max(span_s0, min(span_s1 - 1, edit_s0))
        edit_s1 = max(edit_s0 + 1, min(span_s1, edit_s1))

        src_span = self.assemble_track_audio(source, span_start_bar, span_end_bar)
        patch = src_span[edit_s0 - span_s0 : edit_s1 - span_s0].copy()
        if abs(gain_db) > 1e-6:
            patch = np.clip(patch * float(10.0 ** (gain_db / 20.0)), -1.0, 1.0)

        xf_samples = int(round((max(0.0, crossfade_ms) / 1000.0) * self.data.sample_rate))
        take_meta = {
            "source_track_id": source.id,
            "source_track_name": source.name,
            "comp_range": [
                {"bar": start_bar, "beat": start_beat},
                {"bar": end_bar, "beat": end_beat},
            ],
            "gain_db": gain_db,
        }
        comp_inputs: list[ProvenanceInput] = []
        for sc in source.clips:
            if sc.overlaps(span_start_bar, span_end_bar):
                stk = self.data.takes.get(sc.active_take_id)
                comp_inputs.append(
                    ProvenanceInput(
                        kind="take",
                        ref=sc.active_take_id,
                        role="comp_source",
                        sha256=stk.artifact_sha256 if stk else None,
                        range_bars=[sc.start_bar, sc.end_bar],
                    )
                )
        comp_prov = Provenance(
            operation="comp_region",
            producer="comp",
            inputs=comp_inputs,
            params={**take_meta, "target_track_id": target.id, "crossfade_ms": crossfade_ms, "pin": bool(pin)},
            created_at=_utc_now(),
        )

        # Exact bar-aligned region: delegate to _commit_region_patch (handles enclosing clip or new clip)
        if start_beat == 1.0 and end_beat == 1.0:
            overlapping = [c for c in target.clips if c.overlaps(span_start_bar, span_end_bar)]
            enclosing = next((c for c in target.clips if c.start_bar <= span_start_bar and c.end_bar >= span_end_bar), None)
            if enclosing is None and overlapping:
                # Merge overlapping clips into one unified clip before splicing so partial overlaps never drop audio
                u_start = min(span_start_bar, min(c.start_bar for c in overlapping))
                u_end = max(span_end_bar, max(c.end_bar for c in overlapping))
                base_u = self.assemble_track_audio(target, u_start, u_end)
                u_s0, _ = self.beat_grid.bar_range_to_samples(u_start, u_end)
                spliced_u = splice_region(
                    base_u,
                    patch,
                    edit_s0 - u_s0,
                    edit_s1 - u_s0,
                    crossfade_samples=xf_samples,
                )
                target.clips = [c for c in target.clips if not c.overlaps(u_start, u_end)]
                take = self._commit_region_patch(
                    target,
                    u_start,
                    u_end,
                    spliced_u,
                    adapter="comp",
                    take_params={**take_meta, "_spliced_bars": [span_start_bar, span_end_bar], "_crossfade_ms": crossfade_ms},
                    seed=None,
                    crossfade_ms=0.0,
                    provenance=comp_prov,
                )
            else:
                take = self._commit_region_patch(
                    target,
                    span_start_bar,
                    span_end_bar,
                    patch,
                    adapter="comp",
                    take_params=take_meta,
                    seed=None,
                    crossfade_ms=crossfade_ms,
                    provenance=comp_prov,
                )
        else:
            # Sub-bar (beat-precise) comp: splice directly into enclosing/union span on target track
            overlapping = [c for c in target.clips if c.overlaps(span_start_bar, span_end_bar)]
            enclosing = next((c for c in target.clips if c.start_bar <= span_start_bar and c.end_bar >= span_end_bar), None)
            if enclosing is not None:
                prev_take = self.data.takes[enclosing.active_take_id]
                base_audio, _ = self.store.get_audio(prev_take.artifact_sha256, prev_take.artifact_ext)
                clip_s0, clip_s1 = self.beat_grid.bar_range_to_samples(enclosing.start_bar, enclosing.end_bar)
                base_audio = fit_to_samples(base_audio, clip_s1 - clip_s0)
                spliced = splice_region(
                    base_audio,
                    patch,
                    edit_s0 - clip_s0,
                    edit_s1 - clip_s0,
                    crossfade_samples=xf_samples,
                )
                digest, ext = self.store.put_audio(spliced, self.data.sample_rate)
                deps_hash, deps_components = compute_region_deps(
                    self.data, target, enclosing.start_bar, enclosing.end_bar, self.store
                )
                take_id = _new_id("take")
                sub_inputs = list(comp_inputs) + [
                    ProvenanceInput(kind="take", ref=prev_take.id, role="spliced_base", sha256=prev_take.artifact_sha256)
                ]
                take = Take(
                    id=take_id,
                    artifact_sha256=digest,
                    artifact_ext=ext,
                    adapter="comp",
                    params={**take_meta, "_crossfade_ms": crossfade_ms, "_deps_components": deps_components},
                    seed=None,
                    deps_hash=deps_hash,
                    parent_take_id=prev_take.id,
                    created_at=_utc_now(),
                    metrics=compute_metrics(spliced, self.data.sample_rate),
                    provenance=Provenance(
                        operation="comp_region",
                        producer="comp",
                        inputs=sub_inputs,
                        params=dict(comp_prov.params),
                        created_at=_utc_now(),
                    ),
                )
                self.data.takes[take_id] = take
                enclosing.takes.append(take_id)
                enclosing.active_take_id = take_id
                enclosing.stale = False
                enclosing.stale_reasons = []
            else:
                u_start = min(span_start_bar, min((c.start_bar for c in overlapping), default=span_start_bar))
                u_end = max(span_end_bar, max((c.end_bar for c in overlapping), default=span_end_bar))
                base_u = self.assemble_track_audio(target, u_start, u_end)
                u_s0, _ = self.beat_grid.bar_range_to_samples(u_start, u_end)
                spliced_u = splice_region(
                    base_u,
                    patch,
                    edit_s0 - u_s0,
                    edit_s1 - u_s0,
                    crossfade_samples=xf_samples,
                )
                target.clips = [c for c in target.clips if not c.overlaps(u_start, u_end)]
                take = self._commit_region_patch(
                    target,
                    u_start,
                    u_end,
                    spliced_u,
                    adapter="comp",
                    take_params={**take_meta, "_crossfade_ms": crossfade_ms},
                    seed=None,
                    crossfade_ms=0.0,
                    provenance=comp_prov,
                )

        if pin:
            self.set_pin(target.id, span_start_bar, span_end_bar, lock_audio=True, lock_symbolic=False)
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return take

    def copy_region(
        self,
        source_track_id: str,
        src_start_bar: int,
        src_end_bar: int,
        dest_bar: int,
        *,
        target_track_id: str | None = None,
        crossfade_ms: float = 20.0,
        gain_db: float = 0.0,
        pin: bool = False,
    ) -> Take:
        """Copy rendered audio horizontally (same track) or across tracks to a new bar position with full provenance."""
        if src_start_bar < 1 or src_end_bar <= src_start_bar:
            raise ValueError(f"Invalid source bar range: [{src_start_bar}..{src_end_bar})")
        if dest_bar < 1:
            raise ValueError(f"dest_bar must be >= 1, got {dest_bar}")
        source = self.data.get_track(source_track_id)
        target = self.data.get_track(target_track_id or source_track_id)
        span_bars = src_end_bar - src_start_bar
        dest_end_bar = dest_bar + span_bars
        check_can_mutate_audio(target, dest_bar, dest_end_bar)

        patch = self.assemble_track_audio(source, src_start_bar, src_end_bar).copy()
        dest_samples = self.beat_grid.bar_range_duration_samples(dest_bar, dest_end_bar)
        patch = fit_to_samples(patch, dest_samples)
        if abs(gain_db) > 1e-6:
            patch = np.clip(patch * float(10.0 ** (gain_db / 20.0)), -1.0, 1.0).astype(np.float32)

        copy_inputs: list[ProvenanceInput] = []
        for sc in source.clips:
            if sc.overlaps(src_start_bar, src_end_bar):
                stk = self.data.takes.get(sc.active_take_id)
                copy_inputs.append(
                    ProvenanceInput(
                        kind="take",
                        ref=sc.active_take_id,
                        role="copy_source",
                        sha256=stk.artifact_sha256 if stk else None,
                        range_bars=[max(src_start_bar, sc.start_bar), min(src_end_bar, sc.end_bar)],
                    )
                )

        copy_meta = {
            "source_track_id": source.id,
            "target_track_id": target.id,
            "src_bars": [src_start_bar, src_end_bar],
            "dest_bars": [dest_bar, dest_end_bar],
            "gain_db": float(gain_db),
            "crossfade_ms": float(crossfade_ms),
        }
        copy_prov = Provenance(
            operation="copy_region",
            producer="copy_region",
            inputs=copy_inputs,
            params=copy_meta,
            created_at=_utc_now(),
        )
        take = self._commit_region_patch(
            target,
            dest_bar,
            dest_end_bar,
            patch,
            adapter="copy_region",
            take_params=copy_meta,
            seed=None,
            crossfade_ms=crossfade_ms,
            provenance=copy_prov,
        )
        if pin:
            self.set_pin(target.id, dest_bar, dest_end_bar, lock_audio=True, lock_symbolic=False)
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        return take

    # ── Assembly, Bounce & Projections ─────────────────────────────────

    def total_bars(self) -> int:
        end = 1
        for s in self.data.grid.sections:
            end = max(end, s.end_bar)
        for t in self.data.tracks:
            for c in t.clips:
                end = max(end, c.end_bar)
        return max(end, 2)

    def assemble_track_audio(self, track: Track, start_bar: int, end_bar: int) -> np.ndarray:
        s0, s1 = self.beat_grid.bar_range_to_samples(start_bar, end_bar)
        buf = np.zeros((s1 - s0, 2), dtype=np.float32)
        for clip in track.clips:
            if not clip.overlaps(start_bar, end_bar):
                continue
            take = self.data.takes[clip.active_take_id]
            audio, _ = self.store.get_audio(take.artifact_sha256, take.artifact_ext)
            cs0, cs1 = self.beat_grid.bar_range_to_samples(clip.start_bar, clip.end_bar)
            ov0, ov1 = max(s0, cs0), min(s1, cs1)
            src_a, src_b = ov0 - cs0, ov1 - cs0
            dst_a, dst_b = ov0 - s0, ov1 - s0
            clipped = fit_to_samples(audio, cs1 - cs0)
            buf[dst_a:dst_b] = clipped[src_a:src_b]
        return buf

    def bounce(
        self,
        output_path: Path | str | None = None,
        *,
        start_bar: int = 1,
        end_bar: int | None = None,
        export_stems: bool = False,
    ) -> dict[str, Any]:
        end_bar = end_bar or self.total_bars()
        total_samples = self.beat_grid.bar_range_duration_samples(start_bar, end_bar)
        tracks_audio: list[tuple[np.ndarray, TrackMix]] = []
        stem_outputs: dict[str, str] = {}

        out = Path(output_path) if output_path else self.bounces_dir / f"mix-rev-{self.data.revision:04d}.wav"
        bounce_inputs: list[ProvenanceInput] = []
        tracks_mix_snapshot: dict[str, Any] = {}
        any_solo = any(t.mix.solo for t in self.data.tracks)
        for track in self.data.tracks:
            ta = self.assemble_track_audio(track, start_bar, end_bar)
            tracks_audio.append((ta, track.mix))
            active_in_mix = (track.mix.solo if any_solo else not track.mix.mute)
            tracks_mix_snapshot[track.id] = {**track.mix.to_dict(), "active_in_mix": active_in_mix}
            if active_in_mix:
                for clip in track.clips:
                    if clip.overlaps(start_bar, end_bar):
                        tk = self.data.takes.get(clip.active_take_id)
                        bounce_inputs.append(
                            ProvenanceInput(
                                kind="take",
                                ref=clip.active_take_id,
                                role=f"track:{track.id}",
                                sha256=tk.artifact_sha256 if tk else None,
                                range_bars=[clip.start_bar, clip.end_bar],
                            )
                        )
            if export_stems:
                stem_path = out.parent / f"{out.stem}-{track.id}{out.suffix}"
                write_audio_file(stem_path, ta, self.data.sample_rate)
                stem_outputs[track.id] = str(stem_path)

        mixed = bounce_tracks(tracks_audio, total_samples)
        write_audio_file(out, mixed, self.data.sample_rate)
        bounce_metrics = compute_metrics(mixed, self.data.sample_rate)
        bounce_prov = Provenance(
            operation="bounce",
            producer="daw_core",
            inputs=bounce_inputs,
            params={
                "bars": [start_bar, end_bar],
                "export_stems": bool(export_stems),
                "revision": int(self.data.revision),
                "tracks_mix": tracks_mix_snapshot,
            },
            created_at=_utc_now(),
        )
        prov_sidecar = out.with_suffix(out.suffix + ".provenance.json")
        prov_sidecar.write_text(
            json.dumps(
                {
                    "output": str(out),
                    "project_id": self.data.id,
                    "project_name": self.data.name,
                    "revision": int(self.data.revision),
                    "bars": [start_bar, end_bar],
                    "metrics": bounce_metrics,
                    "stems": stem_outputs,
                    "provenance": bounce_prov.to_dict(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        self.data.bounces.append(
            {
                "output": str(out),
                "provenance_file": str(prov_sidecar),
                "bars": [start_bar, end_bar],
                "revision": int(self.data.revision),
                "provenance": bounce_prov.to_dict(),
            }
        )
        return {
            "output": str(out),
            "bars": [start_bar, end_bar],
            "metrics": bounce_metrics,
            "stems": stem_outputs,
            "provenance": bounce_prov.to_dict(),
            "provenance_file": str(prov_sidecar),
        }

    # ── Universal Provenance & Lineage Queries ─────────────────────────

    def _effective_take_provenance(self, take: Take) -> dict[str, Any]:
        """Return explicit provenance dict for a take, or synthesize one for legacy takes."""
        if take.provenance is not None:
            return take.provenance.to_dict()
        inputs: list[dict[str, Any]] = []
        if take.parent_take_id:
            ptk = self.data.takes.get(take.parent_take_id)
            inputs.append(
                ProvenanceInput(
                    kind="take",
                    ref=take.parent_take_id,
                    role="parent",
                    sha256=ptk.artifact_sha256 if ptk else None,
                ).to_dict()
            )
        clean_params = {k: v for k, v in take.params.items() if not str(k).startswith("_")}
        return Provenance(
            operation="legacy_take",
            producer=take.adapter,
            model=str(take.params.get("config_path") or take.params.get("backend") or "") or None,
            lora=str(take.params.get("lora_path") or "") or None,
            inputs=[ProvenanceInput.from_dict(i) for i in inputs],
            params=clean_params,
            seed=take.seed,
            created_at=take.created_at,
        ).to_dict()

    def trace_lineage(self, take_id: str, *, max_depth: int = 16) -> dict[str, Any]:
        """Recursively trace the provenance lineage DAG of a take back to all source inputs."""
        if take_id not in self.data.takes:
            raise KeyError(f"Unknown take_id: {take_id!r}")

        def _walk(tid: str, depth: int, seen: set[str]) -> dict[str, Any]:
            tk = self.data.takes[tid]
            prov = self._effective_take_provenance(tk)
            node: dict[str, Any] = {
                "take_id": tk.id,
                "artifact_sha256": tk.artifact_sha256,
                "adapter": tk.adapter,
                "seed": tk.seed,
                "created_at": tk.created_at,
                "provenance": prov,
                "ancestors": [],
            }
            if depth >= max_depth:
                return node
            parent_ids: list[str] = []
            if tk.parent_take_id and tk.parent_take_id in self.data.takes:
                parent_ids.append(tk.parent_take_id)
            for inp in prov.get("inputs", []):
                if inp.get("kind") == "take":
                    ref = str(inp.get("ref", ""))
                    if ref in self.data.takes and ref not in parent_ids:
                        parent_ids.append(ref)
            for pid in parent_ids:
                if pid in seen:
                    node["ancestors"].append({"take_id": pid, "cycle": True})
                else:
                    node["ancestors"].append(_walk(pid, depth + 1, seen | {pid}))
            return node

        return _walk(take_id, 0, {take_id})

    def get_provenance(
        self,
        *,
        take_id: str | None = None,
        clip_id: str | None = None,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        """Inspect provenance for a specific take, clip, track, or the entire project."""
        if take_id is not None:
            return {"kind": "take", "lineage": self.trace_lineage(take_id)}

        if clip_id is not None:
            for tr in self.data.tracks:
                for cl in tr.clips:
                    if cl.id == clip_id:
                        return {
                            "kind": "clip",
                            "track_id": tr.id,
                            "clip_id": cl.id,
                            "bars": [cl.start_bar, cl.end_bar],
                            "active_take_id": cl.active_take_id,
                            "lineage": self.trace_lineage(cl.active_take_id),
                            "all_takes": [
                                {
                                    "take_id": tid,
                                    "active": tid == cl.active_take_id,
                                    "provenance": self._effective_take_provenance(self.data.takes[tid]),
                                }
                                for tid in cl.takes
                                if tid in self.data.takes
                            ],
                        }
            raise KeyError(f"Unknown clip_id: {clip_id!r}")

        if track_id is not None:
            tr = self.data.get_track(track_id)
            return {
                "kind": "track",
                "track_id": tr.id,
                "name": tr.name,
                "role": tr.role,
                "identity_provenance": tr.identity.provenance.to_dict() if tr.identity.provenance else None,
                "symbolic_provenance": tr.symbolic.provenance.to_dict() if tr.symbolic.provenance else None,
                "clips": [
                    {
                        "clip_id": cl.id,
                        "bars": [cl.start_bar, cl.end_bar],
                        "active_take_id": cl.active_take_id,
                        "provenance": self._effective_take_provenance(self.data.takes[cl.active_take_id]),
                    }
                    for cl in tr.clips
                    if cl.active_take_id in self.data.takes
                ],
            }

        return {
            "kind": "project",
            "project_id": self.data.id,
            "name": self.data.name,
            "revision": int(self.data.revision),
            "project_provenance": self.data.provenance.to_dict() if self.data.provenance else None,
            "tracks": [self.get_provenance(track_id=tr.id) for tr in self.data.tracks],
            "bounces": list(self.data.bounces),
        }

    def export_abc(
        self,
        *,
        vocal_track_id: str | None = None,
        ins_track_id: str | None = None,
        start_bar: int = 1,
        end_bar: int | None = None,
        include_chords: bool = True,
    ) -> str:
        end_bar = end_bar or self.total_bars()
        v_notes = load_symbolic_lane(self.data.get_track(vocal_track_id), self.store).notes if vocal_track_id else []
        i_notes = load_symbolic_lane(self.data.get_track(ins_track_id), self.store).notes if ins_track_id else []
        return export_yue2_abc(
            self.beat_grid,
            start_bar=start_bar,
            end_bar=end_bar,
            vocal_notes=v_notes,
            ins_notes=i_notes,
            include_chords=include_chords,
        )

    def status(self) -> dict[str, Any]:
        conflicts = recompute_staleness(self.data, self.store)
        head = self._load_history_head()
        return {
            "id": self.data.id,
            "name": self.data.name,
            "revision": self.data.revision,
            "can_undo": len(head["undo_stack"]) > 1,
            "can_redo": len(head["redo_stack"]) > 0,
            "sample_rate": self.data.sample_rate,
            "ppq": self.data.ppq,
            "key": self.data.grid.key,
            "bpm": self.data.grid.tempo_events[0].bpm,
            "total_bars": self.total_bars() - 1,
            "chords_count": len(self.data.grid.chords),
            "sections": [s.to_dict() for s in self.data.grid.sections],
            "tracks": [
                {
                    "id": t.id,
                    "name": t.name,
                    "role": t.role,
                    "renderer": t.default_renderer.adapter,
                    "identity_type": t.identity.type,
                    "abc_artifact": t.symbolic.abc_artifact,
                    "pins": [p.to_dict() for p in t.pins],
                    "clips": [
                        {
                            "id": c.id,
                            "bars": [c.start_bar, c.end_bar],
                            "active_take_id": c.active_take_id,
                            "takes": list(c.takes),
                            "takes_count": len(c.takes),
                            "stale": c.stale,
                            "stale_reasons": c.stale_reasons,
                        }
                        for c in t.clips
                    ],
                }
                for t in self.data.tracks
            ],
            "pinned_conflicts": conflicts,
            "adapters": self.registry.summary(),
        }
