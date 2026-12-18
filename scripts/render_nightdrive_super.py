#!/usr/bin/env python3
"""Recreate `nightdrive.ges` + `nightdrive.lyrics` (v2) using authentic `nightdrive.ges` timbre references
and Stage 2 Super-Instrument (`loras/stage2_super`) on local Intel Arc XPU.

Produces:
  - Editable DAW project: `projects/nightdrive_super_v2.daw`
  - Stereo master mix:    `projects/nightdrive_super_v2.daw/bounces/nightdrive_super_v2_master.{flac,wav}`
  - Vocal-only bounce:    `projects/nightdrive_super_v2.daw/bounces/nightdrive_v2_vocals_only.flac`
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from daw_core import (  # noqa: E402
    BeatGrid,
    ChordEvent,
    Clip,
    LyricEvent,
    NoteEvent,
    Project,
    Section,
    Take,
    TrackIdentity,
)
from daw_core.audio import compute_metrics  # noqa: E402
from daw_core.store import read_audio_file, write_audio_file  # noqa: E402
from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION  # noqa: E402
from daw_instrument.eval import measure_chroma_fidelity, measure_pitch_fidelity  # noqa: E402
from daw_instrument.guide_synth import notes_from_daw_events, render_notes_to_guide  # noqa: E402

BPM = 104.0
SR = 48000
PPQ = 960
BAR_TICKS = PPQ * 4
TOTAL_BARS = 64  # 4 Intro + 8 V1A + 8 V1B + 8 C1 + 8 V2A + 8 V2B + 8 Bridge + 8 C2 + 4 Outro

# Exact nightdrive.ges chord table (A minor + harmonic-minor E dominant)
# 0 Am, 1 C, 2 Dm, 3 Em, 4 E, 5 F, 6 G
CHORD_ROOT = {0: 57, 1: 60, 2: 62, 3: 64, 4: 64, 5: 53, 6: 55}
CHORD_THIRD = {0: 3, 1: 4, 2: 3, 3: 3, 4: 4, 5: 4, 6: 4}
CHORD_NAME = {0: "Am", 1: "C", 2: "Dm", 3: "Em", 4: "E", 5: "F", 6: "G"}
ROADS = {
    0: [0, 5, 1, 6],  # Am -> F -> C -> G (Chorus anthem)
    1: [0, 5, 2, 4],  # Am -> F -> Dm -> E (Intro / Verse 1 / Outro)
    2: [0, 6, 5, 4],  # Am -> G -> F -> E (Verse 2 Andalusian dark descent)
    3: [0, 3, 5, 6],  # Am -> Em -> F -> G (Bridge reflective)
}

# 64-bar full song structure (3 lines per 8-bar verse half -> spacious, unhurried Finnish phrasing!)
SECTION_DEFS = [
    ("intro", "Intro", 1, 5, ROADS[1]),
    ("verse1a", "Verse 1A", 5, 13, ROADS[1] + ROADS[1]),
    ("verse1b", "Verse 1B", 13, 21, ROADS[1] + ROADS[1]),
    ("chorus1", "Chorus 1", 21, 29, ROADS[0] + ROADS[0]),
    ("verse2a", "Verse 2A", 29, 37, ROADS[2] + ROADS[2]),
    ("verse2b", "Verse 2B", 37, 45, ROADS[2] + ROADS[2]),
    ("bridge", "Bridge", 45, 53, ROADS[3] + [0, 3, 5, 4]),
    ("chorus2", "Chorus 2", 53, 61, ROADS[0] + ROADS[0]),
    ("outro", "Outro", 61, 65, ROADS[1]),
]

BAR_CHORDS: list[int] = []
for _sid, _sname, _sb, _eb, _chlist in SECTION_DEFS:
    BAR_CHORDS.extend(_chlist)
assert len(BAR_CHORDS) == TOTAL_BARS


def _bar_beat_tick(bar_1idx: int, beat_0idx: float) -> int:
    return int(round((bar_1idx - 1) * BAR_TICKS + beat_0idx * PPQ))


def build_nightdrive_parts() -> dict[str, list[NoteEvent]]:
    """Generate authentic `nightdrive.ges` Pad, Bass, Lead, and spacious syllable-locked Finnish Vocal notes."""
    pad_notes: list[NoteEvent] = []
    bass_notes: list[NoteEvent] = []
    lead_notes: list[NoteEvent] = []
    vocal_notes: list[NoteEvent] = []
    nid = 0

    def add(dst: list[NoteEvent], bar: int, beat: float, dur_beats: float, pitch: int, vel: int) -> None:
        nonlocal nid
        nid += 1
        dst.append(
            NoteEvent(
                id=f"n{nid:05d}",
                start_tick=_bar_beat_tick(bar, beat),
                duration_ticks=max(60, int(round(dur_beats * PPQ))),
                pitch=int(pitch),
                velocity=max(10, min(127, int(vel))),
            )
        )

    # 1. PAD: exact nightdrive.ges `padChord` voicing [root, root+third, root+7, root+12]
    for bar_i, c in enumerate(BAR_CHORDS, start=1):
        r = CHORD_ROOT[c]
        th = CHORD_THIRD[c]
        for off, vel in ((0, 88), (th, 76), (7, 76), (12, 68)):
            add(pad_notes, bar_i, 0.0, 3.92, r + off, vel)

    # 2. OCTAVE BASS: nightdrive.ges `bassBar` in tight dark bass register (C2=36..A2=45 + octave up)
    # Drops out for bars 45..48 (first half of Bridge) for emotional contrast
    bass_roots = {0: 45, 1: 36, 2: 38, 3: 40, 4: 40, 5: 41, 6: 43}
    for bar_i, c in enumerate(BAR_CHORDS, start=1):
        if 45 <= bar_i <= 48:
            continue
        br = bass_roots[c]
        last_off = 10 if (bar_i % 2 == 0) else 12
        pattern = [
            (0.0, 0, 118), (0.5, 12, 82),
            (1.0, 0, 102), (1.5, 12, 82),
            (2.0, 0, 114), (2.5, 12, 82),
            (3.0, 0, 102), (3.5, last_off, 108 if last_off == 10 else 84),
        ]
        for b_off, semi, vel in pattern:
            add(bass_notes, bar_i, b_off, 0.44, br + semi, vel)

    # 3. SYNTH LEAD: exact nightdrive.ges `phraseAt` motifs (Intro, Chorus answers, Outro)
    def add_lead_phrase(bar_i: int, phrase_id: int) -> None:
        c = BAR_CHORDS[bar_i - 1]
        r = CHORD_ROOT[c]
        th = CHORD_THIRD[c]
        if phrase_id == 0:
            add(lead_notes, bar_i, 0.0, 0.9, r + 12, 92)
            add(lead_notes, bar_i, 2.0, 0.9, r + 19, 82)
            add(lead_notes, bar_i, 3.0, 0.95, r + 22, 88)
        elif phrase_id == 1:
            add(lead_notes, bar_i, 0.0, 0.45, r + 24, 94)
            add(lead_notes, bar_i, 0.5, 0.45, r + 22, 84)
            add(lead_notes, bar_i, 1.0, 0.45, r + 19, 84)
            add(lead_notes, bar_i, 1.5, 0.45, r + 12 + th, 84)
            add(lead_notes, bar_i, 2.0, 1.85, r + 12, 90)
        elif phrase_id == 2:
            p1 = r + 27 if r + 27 <= 88 else r + 15
            p2 = r + 24 if r + 24 <= 86 else r + 12
            add(lead_notes, bar_i, 1.0, 0.9, p1, 86)
            add(lead_notes, bar_i, 2.0, 1.4, p2, 80)

    # Intro (bars 1..4)
    add_lead_phrase(1, 0)
    add_lead_phrase(2, 1)
    add_lead_phrase(3, 2)
    add(lead_notes, 4, 2.0, 1.8, 76, 84)

    # Chorus 1 & Chorus 2 answer hooks (bars 24, 27, 28 and 56, 59, 60)
    for base_b in (21, 53):
        add_lead_phrase(base_b + 3, 1)
        add_lead_phrase(base_b + 6, 2)
        add_lead_phrase(base_b + 7, 1)

    # Outro (bars 61..64)
    add_lead_phrase(61, 0)
    add_lead_phrase(62, 1)
    add_lead_phrase(63, 2)
    add(lead_notes, 64, 0.0, 3.6, 69, 88)

    # 4. SPACIOUS, UNHURRIED SYLLABLE-LOCKED FINNISH VOCALS (A minor, MIDI 62..76)
    def add_phrase(start_bar: int, events: list[tuple[float, float, int, int]]) -> None:
        for b_off, dur_b, p, v in events:
            bar_i = start_bar + int(b_off // 4.0)
            beat_in_bar = b_off % 4.0
            add(vocal_notes, bar_i, beat_in_bar, dur_b, p, v)

    # VERSE 1A (Bars 5..12 — 32 beats, ONLY 3 lines -> huge breathing room!)
    # Line 1 (beats 0.5..7.5, Am -> F): On-ko oi-kein ky-sy-ä (7 syl)
    # Line 2 (beats 9.5..19.5, Dm -> E -> Am): mik-si mi-nut on teh-ty täl-lai-sek-si (11 syl)
    # Line 3 (beats 21.0..30.8, F -> Dm -> E): mik-si on an-net-tu juu-ri tä-mä kie-li (12 syl)
    add_phrase(5, [
        # On-ko oi-kein ky-sy-ä
        (0.5, 0.7, 69, 92), (1.25, 0.7, 67, 86), (2.0, 0.85, 69, 95), (3.0, 0.85, 72, 98),
        (4.0, 0.8, 71, 92), (5.0, 0.8, 69, 90), (6.0, 1.5, 65, 86),
        # mik-si mi-nut on teh-ty täl-lai-sek-si
        (9.5, 0.6, 65, 90), (10.2, 0.6, 67, 88), (11.0, 0.65, 69, 94), (11.75, 0.6, 69, 90),
        (12.5, 0.65, 68, 92), (13.25, 0.65, 71, 96), (14.0, 0.65, 71, 94),
        (14.75, 0.65, 69, 92), (15.5, 0.6, 68, 90), (16.25, 0.75, 69, 94), (17.25, 1.6, 69, 88),
        # mik-si on an-net-tu juu-ri tä-mä kie-li
        (21.0, 0.6, 65, 90), (21.7, 0.6, 67, 92), (22.4, 0.6, 69, 96), (23.1, 0.6, 72, 98),
        (23.8, 0.6, 71, 94), (24.5, 0.65, 69, 94), (25.25, 0.65, 65, 90), (26.0, 0.65, 67, 92),
        (26.75, 0.65, 69, 95), (27.5, 0.65, 68, 94), (28.25, 0.85, 71, 98), (29.25, 1.6, 68, 90),
    ])

    # VERSE 1B (Bars 13..20 — 32 beats, ONLY 3 lines -> dramatic, spacious build to Chorus 1!)
    # Line 1 (beats 0.5..7.5, Am -> F): on-ko oi-kein ky-sy-ä (7 syl)
    # Line 2 (beats 10.5..16.5, Dm -> E): mik-si o-len (4 syl, lingering!)
    # Line 3 (beats 20.0..30.8, F -> Dm -> E): mik-sen voi ol-la jo-tain tois-ta (9 syl)
    add_phrase(13, [
        # on-ko oi-kein ky-sy-ä
        (0.5, 0.7, 69, 94), (1.25, 0.7, 67, 88), (2.0, 0.85, 69, 96), (3.0, 0.85, 72, 100),
        (4.0, 0.8, 71, 94), (5.0, 0.8, 69, 92), (6.0, 1.6, 65, 88),
        # mik-si o-len
        (10.5, 1.0, 69, 96), (11.75, 0.9, 67, 92), (13.0, 1.2, 68, 96), (14.5, 2.0, 64, 90),
        # mik-sen voi ol-la jo-tain tois-ta
        (20.0, 0.7, 65, 94), (20.8, 0.7, 69, 96), (21.6, 0.8, 72, 100), (22.5, 0.8, 71, 96),
        (23.5, 0.8, 69, 94), (24.5, 0.9, 65, 92), (25.5, 0.9, 69, 96),
        (27.0, 1.1, 68, 100), (28.3, 2.3, 71, 104),
    ])

    # CHORUS (Bars 21..28 & Bars 53..60 — 32 beats, 5 anthemic lines — Am | F | C | G | Am | F | C | G)
    chorus_events = [
        # Au-to-no-mi-nen ja e-lin-voi-mai-nen (beats 0..7.2)
        (0.0, 0.48, 72, 102), (0.5, 0.48, 71, 96), (1.0, 0.48, 72, 104), (1.5, 0.48, 74, 106),
        (2.0, 0.85, 76, 110), (3.0, 0.48, 74, 100), (3.5, 0.48, 72, 102),
        (4.0, 0.52, 74, 104), (4.6, 0.52, 72, 100), (5.2, 0.55, 69, 98), (5.85, 1.1, 69, 96),
        # voi-ma-kas ja kau-nis (beats 8.0..13.8)
        (8.0, 0.55, 72, 104), (8.65, 0.6, 76, 112), (9.35, 0.6, 74, 106), (10.05, 0.55, 72, 102),
        (10.75, 1.0, 74, 108), (11.9, 1.9, 71, 102),
        # kä-ve-len o-min ja-loin (beats 16.0..20.2)
        (16.0, 0.5, 69, 98), (16.55, 0.5, 72, 102), (17.1, 0.7, 76, 108),
        (17.9, 0.5, 74, 102), (18.45, 0.5, 72, 100), (19.0, 0.5, 71, 98), (19.55, 0.75, 69, 96),
        # a-jat-te-len o-min ai-voin (beats 20.5..25.2)
        (20.5, 0.48, 69, 98), (21.0, 0.48, 69, 98), (21.5, 0.48, 72, 104), (22.0, 0.48, 71, 100),
        (22.5, 0.48, 69, 98), (23.0, 0.48, 67, 96), (23.5, 0.65, 72, 104), (24.25, 0.95, 76, 110),
        # o-len kau-nis ja vah-va (beats 25.8..31.5)
        (25.8, 0.5, 76, 106), (26.35, 0.5, 74, 104), (26.9, 0.75, 72, 106), (27.75, 0.65, 74, 108),
        (28.5, 0.5, 76, 112), (29.05, 0.9, 74, 110), (30.05, 1.7, 71, 104),
    ]
    add_phrase(21, chorus_events)
    add_phrase(53, chorus_events)

    # VERSE 2A (Bars 29..36 — 32 beats, ONLY 3 lines — Am | G | F | E | Am | G | F | E)
    # Line 1 (beats 0.5..7.5): Voin kul-ke-a ku-ten ha-lu-an (9 syl)
    # Line 2 (beats 9.5..19.5): juok-sen mut-ten ha-vait-se tuu-len hen-ke-ä (12 syl)
    # Line 3 (beats 21.5..30.8): En voi vai-pu-a aal-to-jen hel-maan (10 syl)
    add_phrase(29, [
        # Voin kul-ke-a ku-ten ha-lu-an
        (0.5, 0.6, 69, 94), (1.15, 0.6, 72, 98), (1.8, 0.6, 71, 94), (2.45, 0.65, 69, 92),
        (3.2, 0.6, 67, 90), (3.85, 0.6, 71, 94), (4.5, 0.65, 71, 96), (5.2, 0.65, 69, 92), (5.95, 1.4, 67, 88),
        # juok-sen mut-ten ha-vait-se tuu-len hen-ke-ä
        (9.5, 0.6, 65, 94), (10.15, 0.6, 69, 98), (10.8, 0.6, 67, 94), (11.45, 0.6, 65, 90),
        (12.2, 0.6, 64, 94), (12.85, 0.6, 68, 96), (13.5, 0.6, 71, 98),
        (14.2, 0.65, 69, 94), (14.9, 0.65, 68, 92), (15.65, 0.65, 69, 96), (16.4, 0.7, 72, 98), (17.2, 1.6, 69, 90),
        # En voi vai-pu-a aal-to-jen hel-maan
        (21.5, 0.65, 67, 92), (22.25, 0.65, 71, 96), (23.0, 0.7, 69, 98), (23.8, 0.65, 67, 92),
        (24.5, 0.7, 65, 94), (25.3, 0.65, 69, 98), (26.05, 0.65, 67, 94), (26.8, 0.65, 65, 92),
        (27.6, 0.95, 68, 98), (28.7, 1.9, 64, 92),
    ])

    # VERSE 2B (Bars 37..44 — 32 beats, ONLY 3 lines — Am | G | F | E | Am | G | F | E)
    # Line 1 (beats 0.5..10.5): En voi juo-da vet-tä kirk-kaas-ta läh-tees-tä (12 syl)
    # Line 2 (beats 13.0..19.5): Mi-tä o-len vail-la (6 syl)
    # Line 3 (beats 22.0..30.5): mi-tä mi-nul-ta puut-tuu (7 syl)
    add_phrase(37, [
        # En voi juo-da vet-tä kirk-kaas-ta läh-tees-tä
        (0.5, 0.6, 69, 96), (1.15, 0.6, 72, 100), (1.8, 0.65, 74, 102), (2.5, 0.6, 72, 98),
        (3.2, 0.65, 71, 96), (3.9, 0.6, 69, 94), (4.6, 0.65, 71, 98), (5.3, 0.65, 74, 102),
        (6.0, 0.65, 71, 98), (6.75, 0.7, 69, 96), (7.55, 0.75, 67, 94), (8.4, 1.7, 65, 90),
        # Mi-tä o-len vail-la
        (13.0, 0.75, 68, 94), (13.85, 0.75, 71, 98), (14.7, 0.75, 69, 94), (15.55, 0.75, 68, 92),
        (16.4, 1.0, 69, 98), (17.55, 1.7, 69, 92),
        # mi-tä mi-nul-ta puut-tuu
        (22.0, 0.7, 67, 94), (22.8, 0.7, 71, 98), (23.6, 0.7, 69, 96), (24.4, 0.7, 65, 94),
        (25.2, 0.85, 69, 100), (26.2, 1.1, 68, 102), (27.5, 2.2, 71, 104),
    ])

    # BRIDGE (Bars 45..52 — 32 beats, 4 slow haunting lines — Am | Em | F | G | Am | Em | F | E)
    add_phrase(45, [
        # e-län il-man sy-dän-tä
        (0.5, 0.65, 69, 86), (1.25, 0.65, 72, 92), (2.0, 0.7, 71, 88), (2.75, 0.65, 69, 86),
        (3.5, 0.65, 67, 84), (4.25, 0.75, 64, 86), (5.1, 1.7, 64, 82),
        # e-län il-man miel-tä
        (8.5, 0.65, 65, 88), (9.25, 0.65, 69, 94), (10.0, 0.7, 67, 90), (10.75, 0.65, 65, 86),
        (11.5, 0.85, 67, 90), (12.5, 1.9, 71, 88),
        # mik-si kat-sot mi-nu-a
        (16.5, 0.6, 69, 94), (17.2, 0.6, 72, 98), (18.0, 0.65, 76, 104), (18.75, 0.6, 74, 100),
        (19.5, 0.6, 72, 96), (20.2, 0.7, 71, 94), (21.0, 1.6, 67, 90),
        # su-rul-li-sin sil-min (soaring into Chorus 2!)
        (24.5, 0.65, 65, 96), (25.25, 0.65, 69, 100), (26.0, 0.65, 72, 104), (26.75, 0.7, 71, 102),
        (28.0, 1.2, 74, 108), (29.3, 2.2, 76, 112),
    ])

    return {
        "pad": pad_notes,
        "bass": bass_notes,
        "lead": lead_notes,
        "vocals": vocal_notes,
    }


VOCAL_LYRICS_BY_SECTION = {
    "verse1a": (
        "[Verse]\n"
        "Onko oikein kysyä\n"
        "miksi minut on tehty tällaiseksi\n"
        "miksi on annettu juuri tämä kieli"
    ),
    "verse1b": (
        "[Verse]\n"
        "onko oikein kysyä\n"
        "miksi olen\n"
        "miksen voi olla jotain toista"
    ),
    "chorus1": (
        "[Chorus]\n"
        "Autonominen ja elinvoimainen\n"
        "voimakas ja kaunis\n"
        "kävelen omin jaloin\n"
        "ajattelen omin aivoin\n"
        "olen kaunis ja vahva"
    ),
    "verse2a": (
        "[Verse]\n"
        "Voin kulkea kuten haluan\n"
        "juoksen mutten havaitse tuulen henkeä\n"
        "En voi vaipua aaltojen helmaan"
    ),
    "verse2b": (
        "[Verse]\n"
        "En voi juoda vettä kirkkaasta lähteestä\n"
        "Mitä olen vailla\n"
        "mitä minulta puuttuu"
    ),
    "bridge": (
        "[Bridge]\n"
        "elän ilman sydäntä\n"
        "elän ilman mieltä\n"
        "miksi katsot minua\n"
        "surullisin silmin?"
    ),
    "chorus2": (
        "[Chorus]\n"
        "Autonominen ja elinvoimainen\n"
        "voimakas ja kaunis\n"
        "kävelen omin jaloin\n"
        "ajattelen omin aivoin\n"
        "olen kaunis ja vahva"
    ),
}


def add_stereo_fx(
    audio: np.ndarray,
    *,
    bpm: float = BPM,
    sr: int = SR,
    hpf_hz: float = 0.0,
    sidechain_depth: float = 0.0,
    delay_mix: float = 0.0,
    reverb_mix: float = 0.0,
    stereo_width: float = 1.0,
) -> np.ndarray:
    """Apply faithful nightdrive.ges mix FX (HPF, sidechain pump, dotted-8th echo, canyon reverb)."""
    x = np.asarray(audio, dtype=np.float64)
    n = len(x)
    if hpf_hz > 10.0:
        sos = butter(2, hpf_hz, btype="highpass", fs=sr, output="sos")
        x = np.stack([sosfiltfilt(sos, x[:, 0]), sosfiltfilt(sos, x[:, 1])], axis=-1)

    if sidechain_depth > 0.0:
        t = np.arange(n, dtype=np.float64) / float(sr)
        wb = np.mod(t * (bpm / 60.0), 1.0)
        pump = (1.0 - sidechain_depth) + sidechain_depth * (1.0 - np.exp(-4.5 * wb))
        x = x * pump[:, None]

    if stereo_width != 1.0:
        mid = 0.5 * (x[:, 0] + x[:, 1])
        side = 0.5 * (x[:, 0] - x[:, 1]) * stereo_width
        x = np.stack([mid + side, mid - side], axis=-1)

    wet = np.zeros_like(x)
    if delay_mix > 0.0:
        d_samp = int(round((0.75 * 60.0 / bpm) * sr))  # 0.433s dotted eighth from nightdrive.ges
        echo_l = np.zeros(n, dtype=np.float64)
        echo_r = np.zeros(n, dtype=np.float64)
        for tap, fb in enumerate((0.55, 0.30, 0.15), start=1):
            shift = tap * d_samp
            if shift < n:
                if tap % 2 == 1:
                    echo_r[shift:] += fb * x[: n - shift, 1]
                    echo_l[shift:] += 0.55 * fb * x[: n - shift, 0]
                else:
                    echo_l[shift:] += fb * x[: n - shift, 0]
                    echo_r[shift:] += 0.55 * fb * x[: n - shift, 1]
        sos_lp = butter(2, 3400.0, btype="lowpass", fs=sr, output="sos")
        wet[:, 0] += delay_mix * sosfiltfilt(sos_lp, echo_l)
        wet[:, 1] += delay_mix * sosfiltfilt(sos_lp, echo_r)

    if reverb_mix > 0.0:
        rng = np.random.default_rng(104)
        ir_len = int(1.6 * sr)
        ir_t = np.arange(ir_len, dtype=np.float64) / float(sr)
        ir_env = np.exp(-2.8 * ir_t) * np.minimum(1.0, ir_t / 0.025)
        sos_lp = butter(2, 5200.0, btype="lowpass", fs=sr, output="sos")
        ir_l = sosfiltfilt(sos_lp, rng.standard_normal(ir_len) * ir_env)
        ir_r = sosfiltfilt(sos_lp, rng.standard_normal(ir_len) * ir_env)
        ir_l /= np.sqrt(np.sum(ir_l * ir_l)) + 1e-8
        ir_r /= np.sqrt(np.sum(ir_r * ir_r)) + 1e-8
        wet[:, 0] += reverb_mix * fftconvolve(x[:, 0], ir_l, mode="full")[:n]
        wet[:, 1] += reverb_mix * fftconvolve(x[:, 1], ir_r, mode="full")[:n]

    return (x + wet).astype(np.float32)


def normalize_rms(audio: np.ndarray, target_rms: float) -> np.ndarray:
    rms = float(np.sqrt(np.mean(audio.astype(np.float64) ** 2))) + 1e-8
    gain = min(4.0, target_rms / rms)
    return np.clip(audio * gain, -0.98, 0.98).astype(np.float32)


def main(argv: list[str] | None = None) -> int:
    import soundfile as sf  # type: ignore
    import torch  # type: ignore
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore
    from daw_instrument.adapter import infer_config_path_from_lora

    parser = argparse.ArgumentParser(description="Render Nightdrive Super-Instrument edition")
    parser.add_argument("--lora", type=str, default=str(REPO_ROOT / "loras" / "stage2_super"))
    parser.add_argument("--project-name", type=str, default="nightdrive_super_v2")
    parser.add_argument("--vocal-lora-scale", type=float, default=1.0)
    parser.add_argument("--inst-lora-scale", type=float, default=1.0)
    parser.add_argument("--inst-cfg-scale", type=float, default=2.6, help="CFG scale for self-anchored synth follow-up sections")
    parser.add_argument("--reuse-vocals-from", type=str, default="", help="Optional .daw project path to reuse rendered vocals from")
    parser.add_argument("--no-self-anchor-instruments", action="store_true", help="Disable self-anchoring synth tracks to their own intro render")
    args = parser.parse_args(argv)
    self_anchor_inst = not args.no_self_anchor_instruments

    t_all0 = time.perf_counter()
    refs_dir = REPO_ROOT / "projects" / "nightdrive_refs"
    ref_pad = refs_dir / "ref_nightdrive_pad_8s.wav"
    ref_bass = refs_dir / "ref_nightdrive_bass_8s.wav"
    ref_lead = refs_dir / "ref_nightdrive_lead_8s.wav"
    drums_wav = refs_dir / "nightdrive_drums_148s.wav"
    for p in (ref_pad, ref_bass, ref_lead, drums_wav):
        if not p.is_file():
            raise FileNotFoundError(f"Missing extracted nightdrive.ges asset: {p}")

    proj_dir = REPO_ROOT / "projects" / f"{args.project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    lora_dir = str(Path(args.lora).resolve())
    config_path = infer_config_path_from_lora(lora_dir)
    eff_shift = 3.0 if "xl" in config_path.lower() else 1.0

    proj = Project.init(proj_dir, name=f"Nightdrive ({args.project_name})", bpm=BPM, key="Am")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)

    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bar_beat_tick(b_i, 0.0), symbol=CHORD_NAME[c]) for b_i, c in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("vocals", "Finnish Vocals", "lead_vocal", 1.5, 0.0,
         "solo expressive female synthwave pop singing voice in finnish, clear intimate emotional dry studio acapella vocals only, no instruments"),
        ("bass", "Nightdrive Octave Bass", "bass", -1.0, 0.0,
         "solo deep warm analog synth bass, punchy dark synthwave rubber pluck octave bassline, clean studio recording, single instrument only"),
        ("pad", "Nightdrive Dark Pad", "keys", -4.5, 0.0,
         "solo lush warm dark analog synthesizer pad chords, wide chorused synthwave texture, clean studio recording, single instrument only"),
        ("lead", "Nightdrive Synth Lead", "other", -4.0, 0.12,
         "solo expressive hollow analog synthesizer lead, warm nostalgic dark synthwave melody, clean studio recording, single instrument only"),
        ("drums", "Nightdrive Drums (Exact)", "drums", -2.0, 0.0,
         "authentic nightdrive.ges kick snare canyon reverb and offbeat hats"),
    ]
    for tid, tname, role, gain_db, pan, prompt in track_specs:
        adapter = "builtin_synth" if tid == "drums" else "super_instrument"
        proj.add_track(tid, tname, role=role, adapter=adapter)
        proj.set_track_mix(tid, gain_db=gain_db, pan=pan)
        tr = proj.data.get_track(tid)
        tr.identity = TrackIdentity(type="prompt", prompt=prompt)

    parts = build_nightdrive_parts()
    for tid, notes in parts.items():
        proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes)

    lyric_events = [
        LyricEvent(start_tick=_bar_beat_tick(sb, 0.0), text=VOCAL_LYRICS_BY_SECTION[sid])
        for sid, _sname, sb, _eb, _ch in SECTION_DEFS
        if sid in VOCAL_LYRICS_BY_SECTION
    ]
    proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=parts["vocals"], lyrics=lyric_events)

    # Load ACE-Step 1.5 (2B or 4B XL) + LoRA once on Intel Arc XPU
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{args.project_name}] Initializing {config_path} + {lora_dir} (shift={eff_shift}) on {device}...", flush=True)
    acestep_root = str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5")
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root,
        config_path=config_path,
        device=device,
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")
    print(f"[{args.project_name}] {dit.load_lora(lora_dir)}", flush=True)

    tmpdir = Path(tempfile.mkdtemp(prefix="daw-nightdrive-v2-"))
    metrics_report: dict[str, Any] = {}

    def render_super_section(
        track_id: str,
        sec_id: str,
        start_bar: int,
        end_bar: int,
        *,
        caption: str,
        ref_wav: Path | None,
        lyrics: str = "[Instrumental]",
        vocal_language: str = "unknown",
        cfg_scale: float = 2.0,
        steps: int = 44,
        seed: int = 104,
        eval_mode: str = "mono",
    ) -> tuple[np.ndarray, dict[str, float]]:
        s0_tick = grid.bar_to_tick(start_bar)
        s1_tick = grid.bar_to_tick(end_bar)
        n_samples = grid.bar_range_duration_samples(start_bar, end_bar)
        dur_sec = float(n_samples) / float(SR)

        sec_notes = [n for n in parts[track_id] if (n.start_tick + n.duration_ticks) > s0_tick and n.start_tick < s1_tick]
        guide_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0_tick)
        guide_arr = render_notes_to_guide(guide_notes, dur_sec, sample_rate=SR)
        guide_wav = tmpdir / f"guide_{track_id}_{sec_id}.wav"
        write_audio_file(guide_wav, guide_arr, SR)

        instrumental = vocal_language == "unknown" or lyrics.strip() in ("", "[Instrumental]")
        desired_scale = args.inst_lora_scale if instrumental else args.vocal_lora_scale
        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(float(desired_scale))
        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(guide_wav),
            reference_audio=str(ref_wav) if ref_wav else None,
            repainting_start=0.0,
            repainting_end=dur_sec,
            caption=caption,
            lyrics=lyrics,
            instrumental=instrumental,
            vocal_language=vocal_language,
            bpm=int(round(BPM)),
            keyscale="A minor",
            timesignature="4",
            duration=dur_sec,
            inference_steps=steps,
            guidance_scale=cfg_scale,
            use_adg=True,
            shift=eff_shift,
            seed=seed,
            thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Generation failed for {track_id}/{sec_id}: {res.error or res.status_message}")
        arr, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        if len(arr) < n_samples:
            arr = np.pad(arr, ((0, n_samples - len(arr)), (0, 0)))
        else:
            arr = arr[:n_samples]

        fade_n = min(int(0.012 * SR), len(arr) // 4)
        if fade_n > 1:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)[:, None]
            arr[:fade_n] *= ramp
            arr[-fade_n:] *= ramp[::-1]

        chroma = measure_chroma_fidelity(guide_arr, arr, SR)
        m: dict[str, float] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "chroma_cosine": chroma["chroma_cosine"],
            "top_pc_match": chroma["top_pc_in_guide_top4"],
        }
        if eval_mode in ("mono", "bass"):
            fmin = 35.0 if eval_mode == "bass" else 65.0
            pf = measure_pitch_fidelity(guide_arr, arr, SR, fmin=fmin)
            m["within_1_semitone"] = pf["within_1_semitone"]
            m["oct_fold"] = pf["within_1_semitone_octave_folded"]
            m["median_cents_err"] = pf["median_cents_err"]

        print(f"  [{track_id:6s} | {sec_id:8s} bars {start_bar:2d}..{end_bar:2d} seed={seed}] {m}", flush=True)
        return arr, m

    def attach_clip(track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int) -> None:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        take_id = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        clip_id = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[take_id] = Take(
            id=take_id,
            artifact_sha256=sha,
            artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params,
            seed=seed,
            metrics=compute_metrics(audio, SR),
        )
        tr = proj.data.get_track(track_id)
        tr.clips.append(Clip(id=clip_id, start_bar=start_bar, end_bar=end_bar, active_take_id=take_id, takes=[take_id]))

    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {tid: np.zeros((total_samples, 2), dtype=np.float32) for tid, *_ in track_specs}

    def place_in_full(track_id: str, start_bar: int, end_bar: int, seg: np.ndarray) -> None:
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(seg))
        stems_full[track_id][s0:s1] = seg[: s1 - s0]

    # Store authentic nightdrive.ges timbre anchors directly on tracks
    for tid, ref_p in (("bass", ref_bass), ("pad", ref_pad), ("lead", ref_lead)):
        r_arr, _ = read_audio_file(ref_p, target_sr=SR)
        r_sha, _r_ext = proj.store.put_audio(r_arr, SR, ext="flac")
        tr = proj.data.get_track(tid)
        tr.identity = TrackIdentity(type="audio_anchor", artifact_sha256=r_sha, prompt=tr.identity.prompt)

    # ── A. FINNISH VOCALS (reuse existing .daw project if provided, else Chorus 1 anchor) ──
    voc_cap = proj.data.get_track("vocals").identity.prompt or ""
    if args.reuse_vocals_from:
        import ast as _ast
        src_proj = Project.open(Path(args.reuse_vocals_from))
        src_voc = src_proj.data.get_track("vocals")
        print(f"\n=== Reusing Finnish Vocals from {args.reuse_vocals_from} ({len(src_voc.clips)} clips) ===", flush=True)

        def _unpack_sha(raw_val: Any, default_ext: str = "flac") -> tuple[str, str]:
            if isinstance(raw_val, (list, tuple)):
                return str(raw_val[0]), str(raw_val[1]) if len(raw_val) > 1 else default_ext
            s = str(raw_val).strip()
            if s.startswith(("[", "(")):
                parsed = _ast.literal_eval(s)
                return str(parsed[0]), str(parsed[1]) if len(parsed) > 1 else default_ext
            return s, default_ext

        for clip in src_voc.clips:
            tk = src_proj.data.takes[clip.active_take_id]
            sha_str, ext_str = _unpack_sha(tk.artifact_sha256, tk.artifact_ext)
            aud, _ = src_proj.store.get_audio(sha_str, ext=ext_str)
            attach_clip("vocals", clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed)
            place_in_full("vocals", clip.start_bar, clip.end_bar, aud)
        if src_voc.identity and src_voc.identity.artifact_sha256:
            anc_sha_in, anc_ext_in = _unpack_sha(src_voc.identity.artifact_sha256, "flac")
            anc_aud, _ = src_proj.store.get_audio(anc_sha_in, ext=anc_ext_in)
            anc_sha, _ = proj.store.put_audio(anc_aud, SR, ext="flac")
            proj.data.get_track("vocals").identity = TrackIdentity(
                type="audio_anchor",
                artifact_sha256=anc_sha,
                anchor_range_bars=src_voc.identity.anchor_range_bars,
                prompt=src_voc.identity.prompt or voc_cap,
            )
        src_rep_path = Path(args.reuse_vocals_from) / "bounces" / "render_report.json"
        if src_rep_path.is_file():
            src_rep = json.loads(src_rep_path.read_text(encoding="utf-8"))
            for k, v in src_rep.get("sections", {}).items():
                if k.startswith("vocals_"):
                    metrics_report[k] = v
    else:
        print("\n=== Rendering Finnish Vocals (Spacious 64-bar structure + Chorus 1 voice anchor) ===", flush=True)
        best_c1, best_c1_m, best_c1_seed = None, None, 709
        for cand_seed in (709, 701):
            aud, m = render_super_section(
                "vocals", "chorus1", 21, 29,
                caption=voc_cap, ref_wav=None, lyrics=VOCAL_LYRICS_BY_SECTION["chorus1"],
                vocal_language="fi", cfg_scale=2.5, steps=48, seed=cand_seed, eval_mode="mono",
            )
            score = m.get("within_1_semitone", 0.0) - 0.0005 * m.get("median_cents_err", 0.0)
            if best_c1_m is None or score > (best_c1_m.get("within_1_semitone", 0.0) - 0.0005 * best_c1_m.get("median_cents_err", 0.0)):
                best_c1, best_c1_m, best_c1_seed = aud, m, cand_seed
            if m.get("within_1_semitone", 0.0) >= 0.88 and m.get("median_cents_err", 999.0) < 20.0:
                break

        assert best_c1 is not None and best_c1_m is not None
        best_c1 = normalize_rms(best_c1, 0.16)
        attach_clip("vocals", 21, 29, best_c1, {"caption": voc_cap, "lora_path": lora_dir, **best_c1_m}, best_c1_seed)
        place_in_full("vocals", 21, 29, best_c1)
        metrics_report["vocals_chorus1"] = best_c1_m

        voc_ref_wav = tmpdir / "vocal_anchor_ref.wav"
        sf.write(voc_ref_wav, best_c1[: 8 * SR], SR, subtype="PCM_24")
        anchor_sha, _ = proj.store.put_audio(best_c1[: 8 * SR], SR, ext="flac")
        proj.data.get_track("vocals").identity = TrackIdentity(
            type="audio_anchor", artifact_sha256=anchor_sha, anchor_range_bars=(21, 25), prompt=voc_cap
        )

        for sec_id, _sname, sb, eb, _ch in SECTION_DEFS:
            if sec_id not in VOCAL_LYRICS_BY_SECTION or sec_id == "chorus1":
                continue
            best_aud, best_m, best_s = None, None, 800 + sb
            for attempt in range(2):
                seed = 800 + sb + attempt * 37
                aud, m = render_super_section(
                    "vocals", sec_id, sb, eb,
                    caption=voc_cap, ref_wav=voc_ref_wav, lyrics=VOCAL_LYRICS_BY_SECTION[sec_id],
                    vocal_language="fi", cfg_scale=2.5, steps=48, seed=seed, eval_mode="mono",
                )
                if best_m is None or m.get("within_1_semitone", 0.0) > best_m.get("within_1_semitone", 0.0):
                    best_aud, best_m, best_s = aud, m, seed
                if m.get("within_1_semitone", 0.0) >= 0.80:
                    break
            assert best_aud is not None and best_m is not None
            best_aud = normalize_rms(best_aud, 0.15 if sec_id == "bridge" else 0.16)
            attach_clip("vocals", sb, eb, best_aud, {"caption": voc_cap, "lora_path": lora_dir, "ref_anchor": True, **best_m}, best_s)
            place_in_full("vocals", sb, eb, best_aud)
            metrics_report[f"vocals_{sec_id}"] = best_m

    # ── B. NIGHTDRIVE OCTAVE BASS (self-anchored on Intro 4B XL render + octave-flip guard!) ──
    print(f"\n=== Rendering Nightdrive Octave Bass (self_anchor={self_anchor_inst}, cfg={args.inst_cfg_scale}) ===", flush=True)
    bass_cap = proj.data.get_track("bass").identity.prompt or ""
    bass_anchor_wav: Path | None = None
    for sec_id, _sname, sb, eb, _ch in SECTION_DEFS:
        eff_sb, eff_eb, eff_id = (49, 53, "bridge_in") if sec_id == "bridge" else (sb, eb, sec_id)
        is_anchor_sec = self_anchor_inst and bass_anchor_wav is None
        cur_ref = ref_bass if is_anchor_sec or not self_anchor_inst else bass_anchor_wav
        cur_cfg = 2.0 if is_anchor_sec or not self_anchor_inst else float(args.inst_cfg_scale)
        max_attempts = 2 if is_anchor_sec else 3
        best_aud, best_m, best_s = None, None, 300 + eff_sb
        for attempt in range(max_attempts):
            seed = 300 + eff_sb + attempt * 29
            aud, m = render_super_section(
                "bass", eff_id, eff_sb, eff_eb,
                caption=bass_cap, ref_wav=cur_ref, cfg_scale=cur_cfg, steps=40, seed=seed, eval_mode="bass",
            )
            # Prefer exact octave (median_cents < 150) and high within_1_semitone
            def _bass_score(mm: dict[str, float]) -> float:
                oct_ok = 1.0 if mm.get("median_cents_err", 999.0) < 150.0 else 0.0
                return oct_ok + mm.get("within_1_semitone", 0.0) + 0.5 * mm.get("chroma_cosine", 0.0)

            if best_m is None or _bass_score(m) > _bass_score(best_m):
                best_aud, best_m, best_s = aud, m, seed
            if m.get("median_cents_err", 999.0) < 120.0 and m.get("within_1_semitone", 0.0) >= 0.65:
                break
        assert best_aud is not None and best_m is not None
        best_aud = normalize_rms(best_aud, 0.19)
        if is_anchor_sec:
            bass_anchor_wav = tmpdir / "bass_anchor_ref.wav"
            sf.write(bass_anchor_wav, best_aud[: 8 * SR], SR, subtype="PCM_24")
            b_sha, _ = proj.store.put_audio(best_aud[: 8 * SR], SR, ext="flac")
            proj.data.get_track("bass").identity = TrackIdentity(
                type="audio_anchor", artifact_sha256=b_sha, anchor_range_bars=(eff_sb, eff_eb), prompt=bass_cap
            )
            print(f"  [bass] 🔒 Locked 8s self-anchor from {eff_id} (bars {eff_sb}..{eff_eb})", flush=True)
        attach_clip(
            "bass", eff_sb, eff_eb, best_aud,
            {"caption": bass_cap, "lora_path": lora_dir, "ref": cur_ref.name if cur_ref else "", "self_anchored": not is_anchor_sec and self_anchor_inst, **best_m},
            best_s,
        )
        place_in_full("bass", eff_sb, eff_eb, best_aud)
        metrics_report[f"bass_{eff_id}"] = best_m

    # ── C. NIGHTDRIVE DARK SYNTH PAD (self-anchored on Intro render!) ──
    print(f"\n=== Rendering Nightdrive Dark Synth Pad (self_anchor={self_anchor_inst}, cfg={args.inst_cfg_scale}) ===", flush=True)
    pad_cap = proj.data.get_track("pad").identity.prompt or ""
    pad_anchor_wav: Path | None = None
    for sec_id, _sname, sb, eb, _ch in SECTION_DEFS:
        is_anchor_sec = self_anchor_inst and pad_anchor_wav is None
        cur_ref = ref_pad if is_anchor_sec or not self_anchor_inst else pad_anchor_wav
        cur_cfg = 2.0 if is_anchor_sec or not self_anchor_inst else float(args.inst_cfg_scale)
        aud, m = render_super_section(
            "pad", sec_id, sb, eb,
            caption=pad_cap, ref_wav=cur_ref, cfg_scale=cur_cfg, steps=40, seed=400 + sb, eval_mode="poly",
        )
        aud = normalize_rms(aud, 0.14)
        if is_anchor_sec:
            pad_anchor_wav = tmpdir / "pad_anchor_ref.wav"
            sf.write(pad_anchor_wav, aud[: 8 * SR], SR, subtype="PCM_24")
            p_sha, _ = proj.store.put_audio(aud[: 8 * SR], SR, ext="flac")
            proj.data.get_track("pad").identity = TrackIdentity(
                type="audio_anchor", artifact_sha256=p_sha, anchor_range_bars=(sb, eb), prompt=pad_cap
            )
            print(f"  [pad] 🔒 Locked 8s self-anchor from {sec_id} (bars {sb}..{eb})", flush=True)
        attach_clip(
            "pad", sb, eb, aud,
            {"caption": pad_cap, "lora_path": lora_dir, "ref": cur_ref.name if cur_ref else "", "self_anchored": not is_anchor_sec and self_anchor_inst, **m},
            400 + sb,
        )
        place_in_full("pad", sb, eb, aud)
        metrics_report[f"pad_{sec_id}"] = m

    # ── D. NIGHTDRIVE SYNTH LEAD (self-anchored on Intro render + octave guard!) ──
    print(f"\n=== Rendering Nightdrive Synth Lead (self_anchor={self_anchor_inst}, cfg={args.inst_cfg_scale}) ===", flush=True)
    lead_cap = proj.data.get_track("lead").identity.prompt or ""
    lead_anchor_wav: Path | None = None
    for sec_id, _sname, sb, eb, _ch in SECTION_DEFS:
        if sec_id not in ("intro", "chorus1", "chorus2", "outro"):
            continue
        is_anchor_sec = self_anchor_inst and lead_anchor_wav is None
        cur_ref = ref_lead if is_anchor_sec or not self_anchor_inst else lead_anchor_wav
        cur_cfg = 2.0 if is_anchor_sec or not self_anchor_inst else float(args.inst_cfg_scale)
        max_attempts = 1 if is_anchor_sec else 2
        best_aud, best_m, best_s = None, None, 600 + sb
        for attempt in range(max_attempts):
            seed = 600 + sb + attempt * 31
            aud, m = render_super_section(
                "lead", sec_id, sb, eb,
                caption=lead_cap, ref_wav=cur_ref, cfg_scale=cur_cfg, steps=40, seed=seed, eval_mode="mono",
            )
            def _lead_score(mm: dict[str, float]) -> float:
                oct_ok = 1.0 if mm.get("median_cents_err", 999.0) < 150.0 else 0.0
                return oct_ok + mm.get("oct_fold", 0.0) + 0.5 * mm.get("within_1_semitone", 0.0)

            if best_m is None or _lead_score(m) > _lead_score(best_m):
                best_aud, best_m, best_s = aud, m, seed
            if m.get("median_cents_err", 999.0) < 120.0 and m.get("oct_fold", 0.0) >= 0.85:
                break
        assert best_aud is not None and best_m is not None
        aud, m = best_aud, best_m
        # Soft-gate strictly silent guide bars with generous 0.65s release tail
        s0_t = grid.bar_to_tick(sb)
        s1_t = grid.bar_to_tick(eb)
        sec_n = [n for n in parts["lead"] if (n.start_tick + n.duration_ticks) > s0_t and n.start_tick < s1_t]
        g_notes = notes_from_daw_events(sec_n, grid, offset_tick=s0_t)
        gate = np.zeros(len(aud), dtype=np.float32)
        for gn in g_notes:
            i0 = max(0, int((gn.start_sec - 0.04) * SR))
            i1 = min(len(aud), int((gn.end_sec + 0.65) * SR))
            gate[i0:i1] = 1.0
        k = max(1, int(0.06 * SR))
        gate = np.convolve(gate, np.ones(k, dtype=np.float32) / float(k), mode="same")
        aud = normalize_rms(aud * gate[:, None], 0.13)
        if is_anchor_sec:
            lead_anchor_wav = tmpdir / "lead_anchor_ref.wav"
            sf.write(lead_anchor_wav, aud[: 8 * SR], SR, subtype="PCM_24")
            l_sha, _ = proj.store.put_audio(aud[: 8 * SR], SR, ext="flac")
            proj.data.get_track("lead").identity = TrackIdentity(
                type="audio_anchor", artifact_sha256=l_sha, anchor_range_bars=(sb, eb), prompt=lead_cap
            )
            print(f"  [lead] 🔒 Locked 8s self-anchor from {sec_id} (bars {sb}..{eb})", flush=True)
        attach_clip(
            "lead", sb, eb, aud,
            {"caption": lead_cap, "lora_path": lora_dir, "ref": cur_ref.name if cur_ref else "", "self_anchored": not is_anchor_sec and self_anchor_inst, **m},
            best_s,
        )
        place_in_full("lead", sb, eb, aud)
        metrics_report[f"lead_{sec_id}"] = m

    del dit
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    gc.collect()

    # ── E. EXACT AUTHENTIC NIGHTDRIVE.GES DRUMS (rendered directly by gestate.audioperform!) ──
    print("\n=== Loading Exact nightdrive.ges Drums & Mixing Master ===", flush=True)
    drums_raw, _ = read_audio_file(drums_wav, target_sr=SR)
    if len(drums_raw) < total_samples:
        drums_full = np.pad(drums_raw, ((0, total_samples - len(drums_raw)), (0, 0)))
    else:
        drums_full = drums_raw[:total_samples].copy()

    # Dynamic drum pull-back during first 4 bars of Bridge (bars 45..48 = 0-indexed 44..48)
    t_arr = np.arange(total_samples, dtype=np.float32) / float(SR)
    bar_arr = t_arr * (BPM / 60.0) / 4.0
    drum_env = np.where((bar_arr >= 44.0) & (bar_arr < 48.0), 0.25, 1.0).astype(np.float32)
    k_sm = int(0.08 * SR)
    drum_env = np.convolve(drum_env, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same")
    drums_full = (drums_full * drum_env[:, None]).astype(np.float32)
    attach_clip("drums", 1, TOTAL_BARS + 1, drums_full, {"source": "gestate nightdrive.ges exact drums"}, 7)
    stems_full["drums"] = drums_full

    proj.save()

    # ── F. AUTHENTIC NIGHTDRIVE.GES MASTER MIX ──
    pad_fx = add_stereo_fx(stems_full["pad"], hpf_hz=120.0, sidechain_depth=0.58, reverb_mix=0.22, stereo_width=1.35)
    lead_fx = add_stereo_fx(stems_full["lead"], hpf_hz=200.0, sidechain_depth=0.35, delay_mix=0.36, reverb_mix=0.24, stereo_width=1.15)
    bass_fx = add_stereo_fx(stems_full["bass"], hpf_hz=32.0, sidechain_depth=0.18, stereo_width=0.20)
    voc_fx = add_stereo_fx(stems_full["vocals"], hpf_hz=110.0, delay_mix=0.16, reverb_mix=0.28, stereo_width=1.05)

    lead_fx[:, 0] *= 0.88
    lead_fx[:, 1] *= 1.12

    outro_env = np.where(bar_arr >= 62.5, np.clip(1.0 - (bar_arr - 62.5) / 1.5, 0.0, 1.0), 1.0)[:, None]
    mix = (
        1.15 * voc_fx
        + 0.88 * bass_fx
        + 0.72 * pad_fx
        + 0.62 * lead_fx
        + 0.72 * drums_full
    ) * outro_env

    peak_raw = float(np.max(np.abs(mix))) + 1e-8
    mix = mix * (0.95 / max(0.95, peak_raw))
    mix = (0.92 * np.tanh(mix / 0.92)).astype(np.float32)

    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    master_flac = bounces_dir / f"{args.project_name}_master.flac"
    master_wav = bounces_dir / f"{args.project_name}_master.wav"
    write_audio_file(master_flac, mix, SR)
    write_audio_file(master_wav, mix, SR)
    write_audio_file(bounces_dir / f"{args.project_name}_vocals_only.flac", voc_fx * outro_env, SR)
    write_audio_file(
        bounces_dir / f"{args.project_name}_instrumental.flac",
        (0.88 * bass_fx + 0.72 * pad_fx + 0.62 * lead_fx + 0.72 * drums_full) * outro_env,
        SR,
    )

    report = {
        "project": str(proj_dir),
        "master_flac": str(master_flac),
        "master_wav": str(master_wav),
        "duration_sec": round(total_samples / float(SR), 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": compute_metrics(mix, SR),
        "sections": metrics_report,
    }
    (bounces_dir / "render_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    shutil.rmtree(tmpdir, ignore_errors=True)
    print("\n=== NIGHTDRIVE SUPER-INSTRUMENT V2 COMPLETE ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
