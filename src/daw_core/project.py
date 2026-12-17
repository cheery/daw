"""High-level Project API coordinating grid, store, graph, audio engine, and adapters."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .audio import bounce_tracks, compute_metrics, fit_to_samples, splice_region
from .graph import (
    check_can_mutate_audio,
    check_can_mutate_symbolic,
    compute_region_deps,
    load_abc_score,
    load_symbolic_lane,
    recompute_staleness,
)
from .grid import BeatGrid, export_yue2_abc
from .protocols import AdapterRegistry, GenerateRequest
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
        data = ProjectData(id=slug, name=name, sample_rate=sample_rate, ppq=ppq, grid=grid)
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

    def _write_manifest(self, *, bump_revision: bool = True) -> None:
        if bump_revision:
            self.data.revision += 1
        raw = json.dumps(self.data.to_dict(), indent=2, ensure_ascii=False) + "\n"
        rev_path = self.history_dir / f"rev-{self.data.revision:04d}.json"
        if not rev_path.exists():
            rev_path.write_text(raw, encoding="utf-8")
        manifest = self.root / "project.json"
        tmp = manifest.with_suffix(".json.tmp")
        tmp.write_text(raw, encoding="utf-8")
        tmp.replace(manifest)

    def save(self) -> int:
        self._last_pinned_conflicts = recompute_staleness(self.data, self.store)
        self._write_manifest(bump_revision=True)
        return self.data.revision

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
    ) -> str:
        """Replace symbolic notes and/or lyrics inside [start_bar, end_bar) on a track."""
        track = self.data.get_track(track_id)
        check_can_mutate_symbolic(track, start_bar, end_bar)
        t0, t1 = self.beat_grid.bar_range_to_ticks(start_bar, end_bar)
        lane = load_symbolic_lane(track, self.store)

        if notes is not None:
            kept_notes = [n for n in lane.notes if not (t0 <= n.start_tick < t1)]
            lane.notes = kept_notes + list(notes)
        if lyrics is not None:
            kept_lyrics = [l for l in lane.lyrics if not (t0 <= l.start_tick < t1)]
            lane.lyrics = kept_lyrics + list(lyrics)

        lane.ppq = self.data.ppq
        digest = self.store.put_json(lane.to_dict())
        track.symbolic.notes_artifact = digest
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
        if abc_text is None:
            track.symbolic.abc_artifact = None
            digest: str | None = None
        else:
            if not abc_text.strip():
                raise ValueError("abc_text must be non-empty (pass None to clear)")
            digest = self.store.put_text(abc_text, ext="abc")
            track.symbolic.abc_artifact = digest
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

        track.identity = TrackIdentity(
            type="audio_anchor",
            artifact_sha256=digest,
            anchor_range_bars=[start_bar, end_bar],
            prompt=prompt,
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
        )
        self.data.takes[take_id] = take
        clip = Clip(id=_new_id(f"clip-{track_id}"), start_bar=start_bar, end_bar=end_bar, active_take_id=take_id)
        track.clips = [c for c in track.clips if not c.overlaps(start_bar, end_bar)] + [clip]
        track.clips.sort(key=lambda c: c.start_bar)
        if pin:
            self.set_pin(track_id, start_bar, end_bar, lock_audio=True, lock_symbolic=False)
        return clip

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
            abc=abc,
        )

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
    ) -> Take:
        """Render [start_bar, end_bar) on a track, preserving untouched audio outside the range."""
        track = self.data.get_track(track_id)
        check_can_mutate_audio(track, start_bar, end_bar)

        adapter_name = adapter or track.default_renderer.adapter
        gen = self.registry.get_generator(adapter_name)

        stored_abc = load_abc_score(track, self.store)
        req = self._build_generate_request(track, start_bar, end_bar, params=params, seed=seed, abc=stored_abc)
        duration_samples = req.duration_samples
        res = gen.generate(req)
        patch_audio = fit_to_samples(res.audio, duration_samples)

        extra_take_params: dict[str, Any] = {}
        rendered_abc = res.extra_artifacts.get("abc")
        if isinstance(rendered_abc, str) and rendered_abc.strip():
            extra_take_params["_abc_artifact"] = self.store.put_text(rendered_abc, ext="abc")

        # Check if [start_bar, end_bar) falls strictly inside an existing single clip -> splice non-destructively!
        enclosing = next((c for c in track.clips if c.start_bar <= start_bar and c.end_bar >= end_bar), None)
        if enclosing is not None and (enclosing.start_bar < start_bar or enclosing.end_bar > end_bar):
            prev_take = self.data.takes[enclosing.active_take_id]
            base_audio, _ = self.store.get_audio(prev_take.artifact_sha256, prev_take.artifact_ext)
            clip_s0, _ = self.beat_grid.bar_range_to_samples(enclosing.start_bar, enclosing.end_bar)
            edit_s0, edit_s1 = self.beat_grid.bar_range_to_samples(start_bar, end_bar)
            xf_samples = int(round((crossfade_ms / 1000.0) * self.data.sample_rate))
            spliced = splice_region(
                base_audio,
                patch_audio,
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
                adapter=res.adapter,
                params={
                    **res.params,
                    **extra_take_params,
                    "_spliced_bars": [start_bar, end_bar],
                    "_crossfade_ms": crossfade_ms,
                    "_deps_components": deps_components,
                },
                seed=res.seed,
                deps_hash=deps_hash,
                parent_take_id=prev_take.id,
                created_at=_utc_now(),
                metrics=compute_metrics(spliced, self.data.sample_rate),
            )
            self.data.takes[take_id] = take
            enclosing.takes.append(take_id)
            enclosing.active_take_id = take_id
            enclosing.stale = False
            enclosing.stale_reasons = []
            return take

        # Otherwise create or replace the clip covering [start_bar, end_bar)
        digest, ext = self.store.put_audio(patch_audio, self.data.sample_rate)
        deps_hash, deps_components = compute_region_deps(self.data, track, start_bar, end_bar, self.store)
        existing_exact = next((c for c in track.clips if c.start_bar == start_bar and c.end_bar == end_bar), None)
        parent_id = existing_exact.active_take_id if existing_exact else None
        take_id = _new_id("take")
        take = Take(
            id=take_id,
            artifact_sha256=digest,
            artifact_ext=ext,
            adapter=res.adapter,
            params={**res.params, **extra_take_params, "_deps_components": deps_components},
            seed=res.seed,
            deps_hash=deps_hash,
            parent_take_id=parent_id,
            created_at=_utc_now(),
            metrics=compute_metrics(patch_audio, self.data.sample_rate),
        )
        self.data.takes[take_id] = take
        if existing_exact is not None:
            existing_exact.takes.append(take_id)
            existing_exact.active_take_id = take_id
            existing_exact.stale = False
            existing_exact.stale_reasons = []
        else:
            clip = Clip(id=_new_id(f"clip-{track_id}"), start_bar=start_bar, end_bar=end_bar, active_take_id=take_id)
            track.clips = [c for c in track.clips if not c.overlaps(start_bar, end_bar)] + [clip]
            track.clips.sort(key=lambda c: c.start_bar)
        return take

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
        for track in self.data.tracks:
            ta = self.assemble_track_audio(track, start_bar, end_bar)
            tracks_audio.append((ta, track.mix))
            if export_stems:
                stem_path = out.parent / f"{out.stem}-{track.id}{out.suffix}"
                write_audio_file(stem_path, ta, self.data.sample_rate)
                stem_outputs[track.id] = str(stem_path)

        mixed = bounce_tracks(tracks_audio, total_samples)
        write_audio_file(out, mixed, self.data.sample_rate)
        return {
            "output": str(out),
            "bars": [start_bar, end_bar],
            "metrics": compute_metrics(mixed, self.data.sample_rate),
            "stems": stem_outputs,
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
        return {
            "id": self.data.id,
            "name": self.data.name,
            "revision": self.data.revision,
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
