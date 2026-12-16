"""Tests for pin enforcement, pin trimming, staleness propagation, and take history."""
from __future__ import annotations

import pytest

from daw_adapters import default_registry
from daw_core import ChordEvent, NoteEvent, PinnedRegionError, Project


def test_pins_and_staleness_lifecycle(tmp_path):
    proj = Project.init(tmp_path / "song.daw", name="Pin Test", bpm=120.0, registry=default_registry())
    proj.add_track("keys", "Keys", role="keys", adapter="builtin_synth")
    proj.edit_chords(
        1,
        9,
        [
            ChordEvent(proj.beat_grid.bar_to_tick(1), "C"),
            ChordEvent(proj.beat_grid.bar_to_tick(5), "F"),
        ],
    )
    t1 = proj.render_region("keys", 1, 5)
    t2 = proj.render_region("keys", 5, 9)
    proj.save()

    # Pin bars 1..5 (audio + symbolic)
    proj.set_pin("keys", 1, 5, lock_audio=True, lock_symbolic=True)

    # Attempting to mutate pinned audio or symbolic raises PinnedRegionError
    with pytest.raises(PinnedRegionError):
        proj.render_region("keys", 2, 4)
    with pytest.raises(PinnedRegionError):
        proj.edit_symbolic("keys", 1, 5, notes=[NoteEvent("n1", 0, 960, 60)])

    # Changing chords in bars 5..9 marks clip [5,9) stale, leaves pinned [1,5) clean
    conflicts = proj.edit_chords(5, 9, [ChordEvent(proj.beat_grid.bar_to_tick(5), "Dm7")])
    assert conflicts == []
    keys = proj.data.get_track("keys")
    clip_1_5 = next(c for c in keys.clips if c.start_bar == 1)
    clip_5_9 = next(c for c in keys.clips if c.start_bar == 5)
    assert clip_1_5.stale is False
    assert clip_5_9.stale is True
    assert any("chords" in r for r in clip_5_9.stale_reasons)

    # Changing chords in pinned bars 1..5 reports a pinned conflict without marking stale
    conflicts = proj.edit_chords(1, 5, [ChordEvent(proj.beat_grid.bar_to_tick(1), "Cmaj7")])
    assert len(conflicts) == 1
    assert conflicts[0]["track_id"] == "keys"
    assert clip_1_5.stale is False

    # Re-render stale clip [5,9) -> creates second take, clears stale flag
    t3 = proj.render_region("keys", 5, 9)
    assert t3.parent_take_id == t2.id
    assert clip_5_9.stale is False
    assert len(clip_5_9.takes) == 2

    # Switch back to earlier take non-destructively -> becomes stale again against new chords
    proj.select_take("keys", clip_5_9.id, t2.id)
    assert clip_5_9.active_take_id == t2.id
    assert clip_5_9.stale is True

    # Unpinning middle bars [2,4) splits pin [1,5) into [1,2) and [4,5)
    removed = proj.unpin("keys", 2, 4)
    assert removed == 1
    assert [(p.start_bar, p.end_bar) for p in keys.pins] == [(1, 2), (4, 5)]

    # Saving writes immutable revision snapshots
    rev = proj.save()
    assert (proj.root / "history" / f"rev-{rev:04d}.json").is_file()
    assert t1.id in Project.open(proj.root, registry=default_registry()).data.takes
