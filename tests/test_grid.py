"""Tests for BeatGrid timing math and native YuE2 ABC projection."""
from __future__ import annotations

import pytest

from daw_core import BeatGrid, ChordEvent, Grid, NoteEvent, Section, TempoEvent, TimeSignature, export_yue2_abc


def test_bar_tick_conversion_with_meter_changes():
    grid = Grid(
        tempo_events=[TempoEvent(0, 120.0)],
        time_signatures=[
            TimeSignature(1, 4, 4),  # 4 quarter notes = 3840 ticks
            TimeSignature(3, 3, 4),  # 3 quarter notes = 2880 ticks
            TimeSignature(5, 6, 8),  # 3 quarter notes = 2880 ticks
        ],
    )
    bg = BeatGrid(grid, ppq=960, sample_rate=48000)

    assert bg.bar_to_tick(1) == 0
    assert bg.bar_to_tick(2) == 3840
    assert bg.bar_to_tick(3) == 7680
    assert bg.bar_to_tick(4) == 7680 + 2880
    assert bg.bar_to_tick(5) == 7680 + 2 * 2880
    assert bg.bar_to_tick(6) == 7680 + 3 * 2880

    for tick in (0, 960, 3840, 7680 + 960, 7680 + 2880 + 480):
        bar, beat = bg.tick_to_bar_beat(tick)
        assert bg.bar_beat_to_tick(bar, beat) == tick


def test_multi_tempo_seconds_roundtrip():
    grid = Grid(
        tempo_events=[
            TempoEvent(0, 120.0),      # 0.5 s / quarter -> 2.0 s for 4 quarters (3840 ticks)
            TempoEvent(3840, 60.0),    # 1.0 s / quarter -> 4.0 s for next 4 quarters
        ]
    )
    bg = BeatGrid(grid, ppq=960, sample_rate=48000)

    assert bg.tick_to_seconds(3840) == pytest.approx(2.0)
    assert bg.tick_to_seconds(7680) == pytest.approx(6.0)
    assert bg.seconds_to_tick(2.0) == 3840
    assert bg.seconds_to_tick(4.0) == 3840 + 1920
    assert bg.tick_to_sample(3840) == 96000


def test_export_yue2_abc_chords_and_ties():
    grid = Grid(
        tempo_events=[TempoEvent(0, 96.0)],
        sections=[Section("Verse", 1, 3)],
        chords=[
            ChordEvent(0, "C"),
            ChordEvent(1920, "Am7"),  # Beat 3 inside bar 1 splits held whole note
            ChordEvent(3840, "G7"),
        ],
    )
    bg = BeatGrid(grid, ppq=960, sample_rate=48000)
    vocal_notes = [
        NoteEvent("n1", start_tick=0, duration_ticks=3840, pitch=64),  # E4 held whole bar across C -> Am7
    ]
    ins_notes = [
        NoteEvent("i1", start_tick=3840, duration_ticks=1920, pitch=67),  # G4 half note in bar 2
    ]
    abc = export_yue2_abc(bg, start_bar=1, end_bar=3, vocal_notes=vocal_notes, ins_notes=ins_notes)

    assert "Q:1/4=96" in abc
    assert "L:1/16" in abc
    assert "% verse" in abc
    assert '"C"E8-"Am7"E8|"G7"z16|' in abc
    assert "Z|G8z8|" in abc
