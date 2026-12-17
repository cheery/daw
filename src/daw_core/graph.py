"""Dependency hashing, pin mask enforcement, and staleness tracking."""
from __future__ import annotations

from typing import Any

from .grid import BeatGrid
from .schema import Clip, PinnedRegionError, ProjectData, SymbolicLane, Track
from .store import ArtifactStore, canonical_json_bytes, sha256_bytes


def is_audio_pinned(track: Track, start_bar: int, end_bar: int) -> bool:
    return any(p.lock_audio and p.overlaps(start_bar, end_bar) for p in track.pins)


def is_symbolic_pinned(track: Track, start_bar: int, end_bar: int) -> bool:
    return any(p.lock_symbolic and p.overlaps(start_bar, end_bar) for p in track.pins)


def check_can_mutate_audio(track: Track, start_bar: int, end_bar: int) -> None:
    for p in track.pins:
        if p.lock_audio and p.overlaps(start_bar, end_bar):
            raise PinnedRegionError(
                f"Track {track.id!r} audio is pinned in bars [{p.start_bar}, {p.end_bar}); "
                f"cannot mutate [{start_bar}, {end_bar})"
            )


def check_can_mutate_symbolic(track: Track, start_bar: int, end_bar: int) -> None:
    for p in track.pins:
        if p.lock_symbolic and p.overlaps(start_bar, end_bar):
            raise PinnedRegionError(
                f"Track {track.id!r} symbolic lane is pinned in bars [{p.start_bar}, {p.end_bar}); "
                f"cannot mutate [{start_bar}, {end_bar})"
            )


def load_symbolic_lane(track: Track, store: ArtifactStore) -> SymbolicLane:
    if not track.symbolic.notes_artifact:
        return SymbolicLane()
    return SymbolicLane.from_dict(store.get_json(track.symbolic.notes_artifact))


def load_abc_score(track: Track, store: ArtifactStore) -> str | None:
    if not track.symbolic.abc_artifact:
        return None
    return store.get_text(track.symbolic.abc_artifact, ext="abc")


def compute_region_deps(
    project: ProjectData,
    track: Track,
    start_bar: int,
    end_bar: int,
    store: ArtifactStore,
) -> tuple[str, dict[str, str]]:
    """Compute a deterministic dependency hash and per-component digests for a region."""
    beat_grid = BeatGrid(project.grid, project.ppq, project.sample_rate)
    t0, t1 = beat_grid.bar_range_to_ticks(start_bar, end_bar)

    grid_slice = {
        "key": project.grid.key,
        "ppq": project.ppq,
        "tempo_events": [e.to_dict() for e in project.grid.tempo_events if e.tick < t1],
        "time_signatures": [ts.to_dict() for ts in project.grid.time_signatures if ts.bar < end_bar],
    }

    # Active chord at t0 (if any) plus all chord changes inside [t0, t1)
    prior_chords = [c for c in project.grid.chords if c.tick <= t0]
    active_chords = ([prior_chords[-1]] if prior_chords else []) + [
        c for c in project.grid.chords if t0 < c.tick < t1
    ]
    chords_slice = [c.to_dict() for c in active_chords]

    lane = load_symbolic_lane(track, store)
    notes_slice = [n.to_dict() for n in lane.notes if n.start_tick < t1 and n.end_tick > t0]
    lyrics_slice = [l.to_dict() for l in lane.lyrics if t0 <= l.start_tick < t1]
    symbolic_slice = {
        "notes": notes_slice,
        "lyrics": lyrics_slice,
        "abc_artifact": track.symbolic.abc_artifact,
    }

    components = {
        "grid": sha256_bytes(canonical_json_bytes(grid_slice))[:16],
        "chords": sha256_bytes(canonical_json_bytes(chords_slice))[:16],
        "symbolic": sha256_bytes(canonical_json_bytes(symbolic_slice))[:16],
        "identity": sha256_bytes(canonical_json_bytes(track.identity.to_dict()))[:16],
        "renderer": sha256_bytes(canonical_json_bytes(track.default_renderer.to_dict()))[:16],
    }
    combined = sha256_bytes(canonical_json_bytes(components))
    return combined, components


def recompute_staleness(project: ProjectData, store: ArtifactStore) -> list[dict[str, Any]]:
    """Recompute staleness across all clips; returns a list of pinned conflicts."""
    pinned_conflicts: list[dict[str, Any]] = []
    for track in project.tracks:
        for clip in track.clips:
            take = project.takes.get(clip.active_take_id)
            if take is None or not take.deps_hash:
                clip.stale = False
                clip.stale_reasons = []
                continue
            # Ingested recordings are source audio, not derived from symbolic/chords unless re-rendered.
            if take.adapter == "ingest_audio":
                clip.stale = False
                clip.stale_reasons = []
                continue
            expected_hash, current_components = compute_region_deps(
                project, track, clip.start_bar, clip.end_bar, store
            )
            if expected_hash == take.deps_hash:
                clip.stale = False
                clip.stale_reasons = []
                continue

            old_components = take.params.get("_deps_components", {})
            reasons: list[str] = []
            for key, cur_val in current_components.items():
                if old_components.get(key) != cur_val:
                    reasons.append(f"{key} changed in bars {clip.start_bar}..{clip.end_bar - 1}")
            if not reasons:
                reasons.append(f"upstream dependencies changed in bars {clip.start_bar}..{clip.end_bar - 1}")

            if is_audio_pinned(track, clip.start_bar, clip.end_bar):
                clip.stale = False
                clip.stale_reasons = []
                pinned_conflicts.append(
                    {
                        "track_id": track.id,
                        "clip_id": clip.id,
                        "bars": [clip.start_bar, clip.end_bar],
                        "reasons": reasons,
                    }
                )
            else:
                clip.stale = True
                clip.stale_reasons = reasons
    return pinned_conflicts
