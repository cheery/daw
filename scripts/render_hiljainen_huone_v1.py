"""Hiljainen huone v1 — Wistful Finnish Evening Indie built from `projects/piano.daw`!

Built directly around the user's exact 30-note 8-bar piano melody from `projects/piano.daw`
(120 BPM, C# major / Db major), expanded into a full 2:08 (64-bar) intimate evening indie track:
  - Warm intimate acoustic felt/grand piano (exact user melody in Intro, Verses & Outro)
  - Prominent warm melodic indie electric/fretless bass
  - Soft brushed evening indie drums (silent in Intro/Outro, gentle pulse in Choruses/V2/Bridge)
  - Delicate warm chamber strings blooming softly in Choruses & Bridge
  - Intimate Finnish male indie vocals rendered via 4B XL + Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`)
    with 1-to-1 syllable-to-note guide melodies and `[Chorus]` tags for silky-clear singing.
"""
from __future__ import annotations

import gc
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5"))

import numpy as np
import soundfile as sf
import torch

from daw_core import (
    BeatGrid,
    ChordEvent,
    Clip,
    LyricEvent,
    NoteEvent,
    Project,
    Provenance,
    ProvenanceInput,
    Section,
    Take,
    TrackIdentity,
)
from daw_core.audio import compute_metrics
from daw_core.store import read_audio_file, write_audio_file
from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION
from daw_instrument.eval import measure_chroma_fidelity, measure_pitch_fidelity
from daw_instrument.guide_synth import GuideNote, notes_from_daw_events, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from render_musta_joulu import _install_xpu_vram_patch, _norm_rms, _soft_gate
from upgrade_musta_joulu_v5_phonetic import apply_subtle_vocal_room

BPM = 120.0  # Exact match to projects/piano.daw! 64 bars = 128.00s (2:08)
SR = 48000
PPQ = 960
BAR_TICKS = PPQ * 4
TOTAL_BARS = 64

# Exact 8-bar (30-note) piano motif extracted verbatim from projects/piano.daw!
# Each tuple: (bar_offset_0..7, beat, dur_beats, midi_pitch, velocity)
USER_PIANO_MOTIF: list[tuple[int, float, float, int, int]] = [
    (0, 0.0, 1.0, 68, 92), (0, 1.0, 1.0, 66, 88), (0, 2.0, 1.0, 65, 86), (0, 3.0, 1.0, 68, 90),
    (1, 0.0, 1.0, 61, 86), (1, 1.0, 1.0, 63, 86), (1, 2.0, 1.8, 65, 90),
    (2, 0.0, 1.0, 66, 90), (2, 1.0, 1.0, 65, 86), (2, 2.0, 1.0, 63, 84), (2, 3.0, 1.0, 66, 88),
    (3, 0.0, 1.0, 60, 84), (3, 1.0, 1.0, 61, 86), (3, 2.0, 1.8, 63, 88),
    (4, 0.0, 1.0, 61, 88), (4, 1.0, 0.5, 65, 86), (4, 1.5, 0.5, 63, 84), (4, 2.0, 1.0, 65, 88), (4, 3.0, 1.0, 61, 84),
    (5, 0.0, 1.0, 68, 92), (5, 1.0, 1.0, 66, 88), (5, 2.0, 1.8, 65, 88),
    (6, 0.0, 1.0, 63, 86), (6, 1.0, 0.5, 66, 88), (6, 1.5, 0.5, 65, 84), (6, 2.0, 1.0, 66, 88), (6, 3.0, 1.0, 63, 84),
    (7, 0.0, 1.0, 70, 94), (7, 1.0, 1.0, 68, 90), (7, 2.0, 1.9, 66, 88),
]

# Warm C# major (Db major) indie chord palette: (bass_root, piano_lh_mid_voicing, strings_voicing)
CHORDS: dict[str, tuple[int, list[int], list[int]]] = {
    "C#":    (37, [49, 53, 56], [61, 65, 68]),      # C#2 | C#3 F3 G#3
    "A#m7":  (34, [46, 53, 56], [61, 65, 70]),      # A#1 | A#2 F3 G#3
    "F#":    (42, [54, 58, 61], [66, 70, 73]),      # F#2 | F#3 A#3 C#4
    "G#7":   (44, [51, 56, 60], [63, 68, 72]),      # G#2 | D#3 G#3 C4
    "D#m7":  (39, [51, 54, 58], [63, 66, 70]),      # D#2 | D#3 F#3 A#3
    "Fm7":   (41, [53, 56, 60], [65, 68, 72]),      # F2  | F3 G#3 C4
    "G#":    (44, [51, 56, 60], [63, 68, 72]),      # G#2 | D#3 G#3 C4
}

SECTION_DEFS: list[tuple[str, str, int, int, list[str]]] = [
    ("intro",   "1. Intro (Piano & Basso)",    1,  9, ["C#", "A#m7", "F#", "G#7", "C#", "Fm7", "D#m7", "G#7"]),
    ("verse1",  "2. Säkeistö 1",               9, 17, ["C#", "A#m7", "F#", "G#7", "C#", "Fm7", "D#m7", "G#7"]),
    ("chorus1", "3. Kertosäe 1",              17, 25, ["F#", "G#", "A#m7", "F#", "D#m7", "G#7", "C#", "G#7"]),
    ("verse2",  "4. Säkeistö 2",              25, 33, ["C#", "A#m7", "F#", "G#7", "C#", "Fm7", "D#m7", "G#7"]),
    ("chorus2", "5. Kertosäe 2",              33, 41, ["F#", "G#", "A#m7", "F#", "D#m7", "G#7", "C#", "G#7"]),
    ("bridge",  "6. Silta",                   41, 49, ["A#m7", "F#", "D#m7", "G#7", "A#m7", "F#", "D#m7", "G#7"]),
    ("chorus3", "7. Kertosäe 3",              49, 57, ["F#", "G#", "A#m7", "F#", "D#m7", "G#7", "C#", "G#7"]),
    ("outro",   "8. Outro (Hiljainen ilta)",  57, 65, ["C#", "A#m7", "F#", "G#7", "C#", "Fm7", "D#m7", "C#"]),
]

BAR_CHORDS: list[str] = []
for _sid, _sname, _sb, _eb, chs in SECTION_DEFS:
    BAR_CHORDS.extend(chs)
assert len(BAR_CHORDS) == TOTAL_BARS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bt(bar: int, beat0: float) -> int:
    return int(round((bar - 1) * BAR_TICKS + beat0 * PPQ))


# =====================================================================
# INTIMATE FINNISH EVENING INDIE VOCALS — 1-to-1 SYLLABLE-TO-NOTE MAP!
# =====================================================================

VOCAL_CAP_INTIMATE = (
    "solo warm intimate wistful male indie folk pop singing voice in finnish, "
    "gentle velvety smooth legato evening ballad delivery, natural human breath and phrasing, "
    "crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
)

VOCAL_CAP_CHORUS = (
    "solo warm expressive emotional male indie pop singing voice in finnish, "
    "lush tender smooth legato chorus melody, sincere nostalgic Scandinavian indie ballad tone, "
    "crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
)

# Chorus melody (31 notes = 31 syllables):
# Täs-sä hil-jai-ses-sa huo-nees-sa (9) | ai-ka py-säh-tyy het-kek-si (8)
# En tar-vit-se e-nem-pää (7)           | kuin tä-män il-lan rau-han (7)
CHORUS_NOTES_BASE: list[tuple[float, float, int, int]] = [
    # Bar 1-2 (F# -> G#): Täs-sä hil-jai-ses-sa huo-nees-sa
    (0.0, 0.75, 61, 96), (0.8, 0.75, 63, 98),
    (1.6, 0.75, 66, 104), (2.4, 0.75, 65, 102), (3.2, 0.75, 63, 100), (4.0, 0.75, 61, 98),
    (4.8, 0.90, 63, 104), (5.75, 0.85, 65, 104), (6.65, 1.15, 63, 98),
    # Bar 3-4 (A#m7 -> F#): ai-ka py-säh-tyy het-kek-si
    (8.0, 0.85, 61, 98), (8.9, 0.85, 65, 104),
    (9.8, 0.80, 68, 108), (10.65, 0.80, 66, 104), (11.5, 0.90, 65, 102),
    (12.5, 0.85, 63, 100), (13.4, 0.85, 65, 102), (14.3, 1.35, 61, 98),
    # Bar 5-6 (D#m7 -> G#7): En tar-vit-se e-nem-pää
    (16.0, 0.90, 58, 98), (16.95, 0.85, 61, 102), (17.85, 0.85, 63, 104), (18.75, 0.85, 66, 108),
    (19.7, 0.95, 65, 106), (20.7, 0.95, 63, 104), (21.7, 1.85, 65, 108),
    # Bar 7-8 (C# -> G#7): kuin tä-män il-lan rau-han
    (24.0, 0.85, 61, 98), (24.9, 0.85, 63, 100), (25.8, 0.85, 65, 104),
    (26.7, 0.95, 63, 102), (27.7, 0.95, 61, 100),
    (28.7, 1.15, 60, 100), (29.9, 1.85, 61, 96),
]

CHORUS_NOTES_LIFTED: list[tuple[float, float, int, int]] = [
    (b0, bd, (p + 3 if (18.5 <= b0 <= 22.0 and p == 65) else p), min(114, v + 4))
    for b0, bd, p, v in CHORUS_NOTES_BASE
]

VOCAL_SECTIONS: list[dict[str, Any]] = [
    {
        "key": "v1_verse1",
        "start_bar": 9,
        "end_bar": 17,
        "seed": 7101,
        "caption": VOCAL_CAP_INTIMATE,
        "lyrics": (
            "[Chorus]\n"
            "Valo viipyy ikkunalla\n"
            "hiljaa laskeutuu jo ilta\n"
            "Kello lyö ja kahvi jäähtyy\n"
            "kaikki kiire katoaa"
        ),
        "notes": [
            # Bar 9-10 (C# -> A#m7): Va-lo vii-pyy ik-ku-nal-la (8 syl, echoing user's G#-F#-F motif!)
            (0.0, 0.85, 61, 92), (0.9, 0.85, 65, 96),
            (1.8, 0.90, 68, 100), (2.75, 0.90, 66, 98),
            (3.7, 0.80, 65, 96), (4.55, 0.80, 61, 92), (5.4, 0.85, 63, 94), (6.3, 1.35, 65, 96),
            # Bar 11-12 (F# -> G#7): hil-jaa las-keu-tuu jo il-ta (8 syl)
            (8.0, 0.85, 66, 98), (8.9, 0.85, 65, 96),
            (9.8, 0.80, 63, 94), (10.65, 0.85, 66, 98), (11.55, 0.90, 65, 96),
            (12.5, 0.75, 60, 92), (13.3, 0.85, 61, 94), (14.2, 1.45, 63, 94),
            # Bar 13-14 (C# -> Fm7): Kel-lo lyö ja kah-vi jääh-tyy (8 syl)
            (16.0, 0.85, 61, 94), (16.9, 0.85, 65, 98), (17.8, 0.90, 63, 96), (18.75, 0.75, 65, 98),
            (19.6, 0.85, 68, 102), (20.5, 0.85, 66, 98), (21.4, 0.95, 65, 98), (22.4, 1.30, 63, 96),
            # Bar 15-16 (D#m7 -> G#7): kaik-ki kii-re ka-to-aa (7 syl)
            (24.0, 0.90, 63, 96), (24.95, 0.85, 66, 100),
            (25.85, 0.90, 65, 98), (26.8, 0.90, 63, 96),
            (27.8, 0.95, 66, 100), (28.8, 1.00, 65, 98), (29.85, 1.85, 63, 94),
        ],
    },
    {
        "key": "v2_chorus1",
        "start_bar": 17,
        "end_bar": 25,
        "seed": 7202,
        "caption": VOCAL_CAP_CHORUS,
        "lyrics": (
            "[Chorus]\n"
            "Tässä hiljaisessa huoneessa\n"
            "aika pysähtyy hetkeksi\n"
            "En tarvitse enempää\n"
            "kuin tämän illan rauhan"
        ),
        "notes": CHORUS_NOTES_BASE,
    },
    {
        "key": "v3_verse2",
        "start_bar": 25,
        "end_bar": 33,
        "seed": 7303,
        "caption": VOCAL_CAP_INTIMATE,
        "lyrics": (
            "[Chorus]\n"
            "Sade piirtää viivoja lasiin\n"
            "katulamput syttyvät yöhön\n"
            "Varjot pitenevät lattialla\n"
            "mutta täällä on lämmin"
        ),
        "notes": [
            # Bar 25-26: Sa-de piir-tää vii-vo-ja la-siin (9 syl)
            (0.0, 0.75, 61, 94), (0.8, 0.75, 65, 98), (1.6, 0.80, 68, 102), (2.45, 0.80, 66, 100),
            (3.3, 0.75, 65, 98), (4.1, 0.75, 63, 96), (4.9, 0.75, 61, 94), (5.7, 0.85, 63, 96), (6.6, 1.15, 65, 98),
            # Bar 27-28: ka-tu-lam-put syt-ty-vät yö-hön (9 syl)
            (8.0, 0.75, 66, 100), (8.8, 0.75, 65, 98), (9.6, 0.75, 63, 96), (10.4, 0.75, 66, 100),
            (11.2, 0.75, 65, 98), (12.0, 0.75, 63, 96), (12.8, 0.75, 60, 94), (13.6, 0.85, 61, 96), (14.5, 1.25, 63, 96),
            # Bar 29-30: Var-jot pi-te-ne-vät lat-ti-al-la (10 syl)
            (16.0, 0.70, 61, 96), (16.75, 0.70, 65, 100), (17.5, 0.70, 63, 98), (18.25, 0.70, 65, 100),
            (19.0, 0.70, 68, 104), (19.75, 0.70, 66, 102), (20.5, 0.70, 65, 100), (21.25, 0.70, 63, 98),
            (22.0, 0.75, 65, 100), (22.8, 1.00, 63, 96),
            # Bar 31-32: mut-ta tääl-lä on läm-min (7 syl)
            (24.2, 0.85, 63, 98), (25.1, 0.85, 66, 102), (26.0, 0.90, 65, 100), (26.95, 0.85, 63, 98),
            (27.85, 0.85, 66, 102), (28.75, 1.00, 65, 100), (29.8, 1.90, 63, 96),
        ],
    },
    {
        "key": "v4_chorus2",
        "start_bar": 33,
        "end_bar": 41,
        "seed": 7404,
        "caption": VOCAL_CAP_CHORUS,
        "lyrics": (
            "[Chorus]\n"
            "Tässä hiljaisessa huoneessa\n"
            "aika pysähtyy hetkeksi\n"
            "En tarvitse enempää\n"
            "kuin tämän illan rauhan"
        ),
        "notes": CHORUS_NOTES_LIFTED,
    },
    {
        "key": "v5_bridge",
        "start_bar": 41,
        "end_bar": 49,
        "seed": 7505,
        "caption": VOCAL_CAP_CHORUS,
        "lyrics": (
            "[Chorus]\n"
            "Kaikki sanat mitä en sanonut\n"
            "jäävät leijumaan ilmaan\n"
            "Yö ottaa ne hiljaa vastaan\n"
            "eikä pyydä selitystä"
        ),
        "notes": [
            # Bar 41-42 (A#m7 -> F#): Kaik-ki sa-nat mi-tä en sa-no-nut (10 syl)
            (0.0, 0.70, 61, 98), (0.75, 0.70, 65, 102), (1.5, 0.75, 68, 106), (2.3, 0.75, 66, 104),
            (3.1, 0.70, 65, 102), (3.85, 0.70, 63, 100), (4.6, 0.65, 61, 98),
            (5.3, 0.75, 66, 106), (6.1, 0.75, 65, 104), (6.9, 0.95, 63, 100),
            # Bar 43-44 (D#m7 -> G#7): jää-vät lei-ju-maan il-maan (7 syl)
            (8.2, 0.90, 63, 100), (9.15, 0.90, 66, 104),
            (10.1, 0.90, 68, 108), (11.05, 0.85, 66, 104), (11.95, 0.95, 65, 104),
            (13.0, 1.15, 63, 102), (14.2, 1.55, 65, 104),
            # Bar 45-46 (A#m7 -> F#): Yö ot-taa ne hil-jaa vas-taan (8 syl)
            (16.0, 0.95, 68, 108), (17.0, 0.85, 66, 106), (17.9, 0.85, 65, 104), (18.8, 0.75, 61, 100),
            (19.65, 0.90, 66, 106), (20.6, 0.90, 65, 104), (21.55, 0.95, 63, 102), (22.55, 1.25, 61, 100),
            # Bar 47-48 (D#m7 -> G#7): ei-kä pyy-dä se-li-tys-tä (8 syl)
            (24.0, 0.85, 63, 102), (24.9, 0.85, 66, 106),
            (25.8, 0.85, 65, 104), (26.7, 0.85, 63, 102),
            (27.6, 0.85, 65, 106), (28.5, 0.85, 63, 104), (29.4, 0.95, 61, 102), (30.4, 1.40, 60, 100),
        ],
    },
    {
        "key": "v6_chorus3",
        "start_bar": 49,
        "end_bar": 57,
        "seed": 7606,
        "caption": VOCAL_CAP_CHORUS,
        "lyrics": (
            "[Chorus]\n"
            "Tässä hiljaisessa huoneessa\n"
            "aika pysähtyy hetkeksi\n"
            "En tarvitse enempää\n"
            "kuin tämän illan rauhan"
        ),
        "notes": CHORUS_NOTES_LIFTED,
    },
    {
        "key": "v7_outro",
        "start_bar": 61,
        "end_bar": 65,
        "seed": 7707,
        "caption": VOCAL_CAP_INTIMATE,
        "lyrics": (
            "[Chorus]\n"
            "Valo viipyy ikkunalla\n"
            "kaikki kiire katoaa"
        ),
        "notes": [
            # 16 beats (8.0s): tender closing reprise resolving peacefully onto C#4 (61)!
            (0.0, 0.85, 61, 88), (0.9, 0.85, 65, 92),
            (1.8, 0.90, 68, 94), (2.75, 0.90, 66, 90),
            (3.7, 0.85, 65, 90), (4.6, 0.85, 63, 88), (5.5, 0.90, 61, 86), (6.45, 1.25, 65, 88),
            # kaik-ki kii-re ka-to-aa
            (8.2, 0.90, 63, 88), (9.15, 0.90, 66, 92),
            (10.1, 0.95, 65, 90), (11.1, 0.95, 63, 88),
            (12.1, 1.00, 65, 90), (13.15, 1.05, 63, 88), (14.25, 1.65, 61, 86),
        ],
    },
]


# =====================================================================
# SOFT BRUSHED EVENING INDIE DRUMS (SILENT IN INTRO & OUTRO)
# =====================================================================

def _synth_evening_indie_drums(total_samples: int) -> np.ndarray:
    rng = np.random.default_rng(12088)
    out = np.zeros((total_samples, 2), dtype=np.float32)
    spb = 60.0 / BPM

    def add_hit(beat_abs: float, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
        i0 = int(round(beat_abs * spb * SR))
        if i0 < 0 or i0 >= total_samples:
            return
        n = min(len(sig), total_samples - i0)
        gl = gain * math.sqrt(max(0.0, 0.5 * (1.0 - pan)))
        gr = gain * math.sqrt(max(0.0, 0.5 * (1.0 + pan)))
        out[i0 : i0 + n, 0] += sig[:n] * gl
        out[i0 : i0 + n, 1] += sig[:n] * gr

    # Warm soft muffled indie kick (woody, round, non-aggressive)
    tk = np.arange(int(0.24 * SR), dtype=np.float32) / SR
    kf = 48.0 + 62.0 * np.exp(-tk * 38.0)
    kick = (np.sin(2.0 * np.pi * np.cumsum(kf) / SR) * np.exp(-tk * 15.0)).astype(np.float32)

    # Gentle wooden cross-stick rimshot
    tr = np.arange(int(0.07 * SR), dtype=np.float32) / SR
    rim = ((0.65 * np.sin(2.0 * np.pi * 820.0 * tr) + 0.35 * np.sin(2.0 * np.pi * 1680.0 * tr)) * np.exp(-tr * 65.0)).astype(np.float32)

    # Soft brushed snare sweep
    tb = np.arange(int(0.22 * SR), dtype=np.float32) / SR
    bn = rng.standard_normal(len(tb)).astype(np.float32)
    # gentle band-limited noise via simple smoothing
    bn_s = np.convolve(bn, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    brush = (bn_s * np.minimum(1.0, tb / 0.025) * np.exp(-tb * 14.0) * 0.45
             + 0.25 * np.sin(2.0 * np.pi * 175.0 * tb) * np.exp(-tb * 22.0)).astype(np.float32)

    # Whisper-soft brushed shaker/hat
    th = np.arange(int(0.08 * SR), dtype=np.float32) / SR
    hn = rng.standard_normal(len(th)).astype(np.float32)
    shaker = (np.diff(hn, prepend=0.0) * 0.14 * np.minimum(1.0, th / 0.015) * np.exp(-th * 42.0)).astype(np.float32)

    # Warm cymbal swell / gentle crash
    tc = np.arange(int(1.6 * SR), dtype=np.float32) / SR
    cn = rng.standard_normal(len(tc)).astype(np.float32)
    swell = (np.diff(cn, prepend=0.0) * 0.12 * np.minimum(1.0, tc / 0.06) * np.exp(-tc * 2.1)).astype(np.float32)

    for bar in range(1, TOTAL_BARS + 1):
        b0 = (bar - 1) * 4.0
        # Bars 1..16 (Intro + Verse 1): completely acoustic piano + bass only!
        if bar <= 16:
            continue
        # Bars 57..64 (Outro): fades completely out (just one gentle swell at bar 57)
        if bar >= 57:
            if bar == 57:
                add_hit(b0 + 0.0, swell, 0.45, 0.15)
            continue

        is_chorus = (17 <= bar <= 24) or (33 <= bar <= 40) or (49 <= bar <= 56)
        is_bridge = 41 <= bar <= 48

        if bar in (17, 33, 41, 49):
            add_hit(b0 + 0.0, swell, 0.55 if is_chorus else 0.45, -0.18 if bar % 4 == 1 else 0.18)

        # Gentle indie heartbeat groove
        add_hit(b0 + 0.0, kick, 0.62 if is_chorus else 0.50, 0.0)
        add_hit(b0 + 2.5, kick, 0.46 if is_chorus else 0.36, 0.0)

        if is_chorus or is_bridge:
            add_hit(b0 + 1.0, brush, 0.52, -0.05)
            add_hit(b0 + 3.0, brush, 0.56, 0.05)
            add_hit(b0 + 3.0, rim, 0.25, -0.10)
        else:
            # Verse 2: intimate cross-stick rimshot + whisper shaker
            add_hit(b0 + 1.0, rim, 0.42, -0.08)
            add_hit(b0 + 3.0, rim, 0.46, 0.08)

        for k in range(8):
            vel_h = 0.28 if k % 2 == 0 else 0.16
            add_hit(b0 + k * 0.5, shaker, vel_h if is_chorus else vel_h * 0.72, 0.22)

    return np.tanh(out * 1.02).astype(np.float32)


# =====================================================================
# SCORE BUILDER — FAITHFUL TO USER'S `piano.daw` + MELODIC INDIE BASS
# =====================================================================

def build_score() -> dict[str, list[NoteEvent]]:
    tracks: dict[str, list[NoteEvent]] = {
        "piano": [],
        "bass": [],
        "strings_pad": [],
        "vocals": [],
    }

    def add_n(tid: str, bar: int, beat0: float, dur_b: float, pitch: int, vel: int = 88) -> None:
        tracks[tid].append(
            NoteEvent(
                id=f"{tid}_{len(tracks[tid]) + 1:04d}",
                start_tick=_bt(bar, beat0),
                duration_ticks=max(80, int(round(dur_b * PPQ))),
                pitch=int(pitch),
                velocity=int(vel),
            )
        )

    def add_user_piano_motif(start_bar: int, vel_scale: float = 1.0) -> None:
        for b_off, bt, dur_b, p, v in USER_PIANO_MOTIF:
            add_n("piano", start_bar + b_off, bt, dur_b, p, max(48, min(115, int(round(v * vel_scale)))))

    # Embed user's EXACT 30-note piano motif in Intro (1..8), Verse 1 (9..16), Verse 2 (25..32), and Outro (57..64)!
    add_user_piano_motif(1, vel_scale=1.00)
    add_user_piano_motif(9, vel_scale=0.80)   # softer under Verse 1 vocals
    add_user_piano_motif(25, vel_scale=0.82)  # softer under Verse 2 vocals
    add_user_piano_motif(57, vel_scale=0.92)  # tender return in Outro

    for bar in range(1, TOTAL_BARS + 1):
        sym = BAR_CHORDS[bar - 1]
        root, piano_lh, str_v = CHORDS[sym]
        next_sym = BAR_CHORDS[bar] if bar < TOTAL_BARS else "C#"
        next_root = CHORDS[next_sym][0]

        # 1. PIANO LEFT HAND + CHORUS/BRIDGE ARPEGGIOS
        if bar <= 8 or (9 <= bar <= 16) or (25 <= bar <= 32) or bar >= 57:
            # Gentle warm left-hand chords supporting user's exact right-hand melody!
            lh_vel = 74 if bar <= 8 or bar >= 57 else 68
            if bar == 64:
                # Final tender resolving C# major chord!
                for p in (49, 53, 56, 61):
                    add_n("piano", bar, 0.0, 3.9, p, 78)
            else:
                add_n("piano", bar, 0.0, 3.7, piano_lh[0], lh_vel)
                add_n("piano", bar, 0.0, 3.7, piano_lh[2], lh_vel - 6)
                add_n("piano", bar, 2.0, 1.8, piano_lh[1], lh_vel - 8)
        elif (17 <= bar <= 24) or (33 <= bar <= 40) or (49 <= bar <= 56):
            # Chorus: flowing warm indie piano arpeggios + rich chords!
            arp = [piano_lh[0], piano_lh[1], piano_lh[2], piano_lh[0] + 12,
                   piano_lh[2], piano_lh[1], piano_lh[0] + 12, piano_lh[1] + 12]
            for k in range(8):
                add_n("piano", bar, k * 0.5, 0.90, arp[k], 84 if k % 4 == 0 else 74)
        else:
            # Bridge (41..48): expressive rolling broken chords
            for p in piano_lh:
                add_n("piano", bar, 0.0, 1.9, p, 82)
            add_n("piano", bar, 2.0, 0.9, piano_lh[0] + 12, 80)
            add_n("piano", bar, 3.0, 0.9, piano_lh[1] + 12, 78)

        # 2. MELODIC INDIE ELECTRIC BASS (stars alongside the piano!)
        if bar <= 4:
            # Bars 1..4: solo intimate piano opening, then bass glides in warmly on bar 5!
            pass
        elif 5 <= bar <= 8:
            # Intro second half: warm, deep, breathing bass entrance!
            add_n("bass", bar, 0.0, 2.8, root, 92)
            add_n("bass", bar, 3.0, 0.9, root + 7 if bar < 8 else 44, 86)
        elif (9 <= bar <= 16) or (25 <= bar <= 32):
            # Verses: warm melodic bass weaving gentle passing tones & fifths!
            add_n("bass", bar, 0.0, 1.8, root, 96)
            add_n("bass", bar, 2.0, 0.9, root + 7, 88)
            # Smooth stepwise passing note into next bar's root
            pass_note = next_root - 1 if next_root > root else next_root + 2
            add_n("bass", bar, 3.0, 0.9, pass_note if bar % 2 == 0 else root + 12, 86)
        elif (17 <= bar <= 24) or (33 <= bar <= 40) or (49 <= bar <= 56):
            # Choruses: rich, soulful rhythmic indie bass groove with melodic fills!
            add_n("bass", bar, 0.0, 1.35, root, 104)
            add_n("bass", bar, 1.5, 0.90, root + 7, 94)
            add_n("bass", bar, 2.5, 0.90, root + (12 if bar % 2 == 1 else 5), 96)
            lead_n = next_root - 2 if (next_root - root) > 2 else root + 7
            add_n("bass", bar, 3.5, 0.45, lead_n, 92)
        elif 41 <= bar <= 48:
            # Bridge: deep expressive sustained melodic bass with gentle octaves
            add_n("bass", bar, 0.0, 1.85, root, 102)
            add_n("bass", bar, 2.0, 0.95, root + 12, 94)
            add_n("bass", bar, 3.0, 0.95, root + 7, 92)
        else:
            # Outro (57..64): warm, tender bass fading gracefully to final C#2
            if bar < 64:
                add_n("bass", bar, 0.0, 2.8, root, 86)
                add_n("bass", bar, 3.0, 0.9, root + 7, 78)
            else:
                add_n("bass", bar, 0.0, 3.9, 37, 84)

        # 3. SUBTLE WARM CHAMBER STRINGS (blooming in Choruses & Bridge only!)
        if (17 <= bar <= 24) or (33 <= bar <= 40) or (41 <= bar <= 56):
            vel_s = 74 if (17 <= bar <= 24) else (84 if (33 <= bar <= 48) else 90)
            for p in str_v:
                add_n("strings_pad", bar, 0.0, 3.85, p, vel_s)
        elif bar == 57:
            for p in str_v:
                add_n("strings_pad", bar, 0.0, 3.5, p, 64)

    # 4. VOCAL SYMBOLIC NOTES
    for sec in VOCAL_SECTIONS:
        sb = sec["start_bar"]
        for b0, bd, pitch, vel in sec["notes"]:
            add_n("vocals", sb + int(b0 // 4.0), b0 % 4.0, bd, pitch, vel)

    for lst in tracks.values():
        lst.sort(key=lambda n: n.start_tick)
    return tracks


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    turbo_lora = REPO_ROOT / "loras" / "stage2_turbo_super"
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"
    acestep_root = str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5")

    project_name = "hiljainen_huone_v1"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(
        proj_dir,
        name="Hiljainen huone (Ilta-Indie, pohjana piano.daw)",
        bpm=BPM,
        key="C#",
    )
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("drums",       "Brushed Evening Indie Drums",     "drums",      -4.2,  0.00,
         "soft warm brushed acoustic indie folk drums"),
        ("piano",       "Intimate Felt Grand Piano",       "keys",       -1.2, -0.14,
         "solo warm intimate felt acoustic grand piano, rich mellow woody nostalgic evening tone, gentle expressive dynamics, clean studio recording, single instrument only"),
        ("bass",        "Warm Melodic Indie Bass",         "bass",        0.2,  0.06,
         "solo warm round melodic indie electric bass guitar, smooth woody precision bass fingerstyle tone with gentle slides, intimate studio recording, single instrument only"),
        ("strings_pad", "Intimate Evening Chamber Strings","strings",    -5.8,  0.18,
         "solo warm soft intimate chamber strings ensemble, gentle muted cello and violins evening pad, lush subtle studio recording, single instrument only"),
        ("vocals",      "Hiljainen huone (Stage 5 FI)",    "lead_vocal",  2.4,  0.00,
         VOCAL_CAP_INTIMATE),
    ]
    for tid, tname, role, gain_db, pan, prompt in track_specs:
        proj.add_track(tid, tname, role=role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=gain_db, pan=pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=prompt)

    score = build_score()
    for tid, notes in score.items():
        if tid == "vocals":
            lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_SECTIONS]
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes, lyrics=lyrs)
        else:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes)

    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {tid: np.zeros((total_samples, 2), dtype=np.float32) for tid, *_ in track_specs}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-hiljainen-v1-"))
    metrics_report: dict[str, Any] = {}

    def attach_clip(
        track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int | None, prov: Provenance
    ) -> str:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        tk_id = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        cid = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[tk_id] = Take(
            id=tk_id, artifact_sha256=sha, artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params, seed=seed, metrics=compute_metrics(audio, SR), provenance=prov,
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=cid, start_bar=start_bar, end_bar=end_bar, active_take_id=tk_id, takes=[tk_id])
        )
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(audio))
        stems_full[track_id][s0:s1] += audio[: s1 - s0]
        return tk_id

    def make_guide(tid: str, sb: int, eb: int, *, att_ms: float = 8.0, rel_ms: float = 18.0) -> tuple[np.ndarray, int, float, list[NoteEvent]]:
        s0 = grid.bar_to_tick(sb)
        s1 = grid.bar_to_tick(eb)
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in score[tid] if (n.start_tick + n.duration_ticks) > s0 and n.start_tick < s1]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0)
        return render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=att_ms, release_ms=rel_ms), n_samp, dur, sec_notes

    # 1. Soft brushed indie drums
    attach_clip(
        "drums", 1, TOTAL_BARS + 1, _synth_evening_indie_drums(total_samples), {"mode": "brushed_evening_indie_drums"}, 12088,
        Provenance(operation="render_region", producer="builtin_synth", params={"bpm": BPM}, seed=12088, created_at=_utc_now()),
    )

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"

    # 2. STAGE A: 2B Turbo Instruments (`piano`, `bass`, `strings_pad`)
    print(f"\n=== STAGE A: Hiljainen huone — 2B Turbo Indie Instruments ({device}) ===", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root, config_path="acestep-v15-turbo", device=device, use_flash_attention=False, compile_model=False
    )
    if not ok:
        raise RuntimeError(msg)
    print(dit.load_lora(str(turbo_lora.resolve())), flush=True)
    if hasattr(dit, "set_lora_scale"):
        dit.set_lora_scale(1.0)

    def run_gen(
        tag: str, src_arr: np.ndarray, rep_s: float, rep_e: float, cap: str,
        *, lyrics: str = "[Instrumental]", lang: str = "unknown", ref_wav: Path | None = None,
        steps: int = 8, cfg_scale: float = 1.0, use_adg: bool = False, seed: int = 100
    ) -> tuple[np.ndarray, float]:
        dur = float(len(src_arr)) / float(SR)
        src_wav = tmpdir / f"src_{tag}_{seed}.wav"
        write_audio_file(src_wav, src_arr, SR)
        t0 = time.perf_counter()
        inst = lang == "unknown" or lyrics.strip() in ("", "[Instrumental]")
        params = GenerationParams(
            task_type="lego", instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav), reference_audio=str(ref_wav) if ref_wav else None,
            repainting_start=rep_s, repainting_end=min(rep_e, dur),
            caption=cap, lyrics=lyrics, instrumental=inst, vocal_language=lang,
            bpm=int(round(BPM)), keyscale="C# major", timesignature="4", duration=dur,
            inference_steps=steps, guidance_scale=cfg_scale, use_adg=use_adg, shift=3.0, seed=seed, thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Gen failed {tag}: {res.error or res.status_message}")
        arr, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        arr = arr[: len(src_arr)] if len(arr) >= len(src_arr) else np.pad(arr, ((0, len(src_arr) - len(arr)), (0, 0)))
        return arr, round(time.perf_counter() - t0, 1)

    inst_rms = {"piano": 0.140, "bass": 0.165, "strings_pad": 0.105}
    for idx, tid in enumerate(("piano", "bass", "strings_pad"), start=1):
        cap = proj.data.get_track(tid).identity.prompt or ""
        g1, n1, d1, notes1 = make_guide(tid, 1, 33)
        a1, dt1 = run_gen(f"{tid}_h1", g1, 0.0, d1, cap, steps=8, cfg_scale=1.0, use_adg=False, seed=7100 + idx * 41)
        ch1 = measure_chroma_fidelity(g1, a1, SR)
        a1 = _norm_rms(_soft_gate(a1, notes1, grid, 1, release_sec=0.80), inst_rms[tid]) if notes1 else np.zeros((n1, 2), dtype=np.float32)
        attach_clip(
            tid, 1, 33, a1, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 7100 + idx * 41,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[1, 33])],
                       params={"steps": 8, "caption": cap}, seed=7100 + idx * 41, created_at=_utc_now()),
        )
        anc_wav: Path | None = None
        if notes1 and float(np.sqrt(np.mean(a1.astype(np.float64) ** 2))) > 0.01:
            best_s, best_r = 0, 0.0
            win_n = 6 * SR
            for st in range(0, max(1, len(a1) - win_n), 2 * SR):
                r = float(np.sqrt(np.mean(a1[st : st + win_n].astype(np.float64) ** 2)))
                if r > best_r:
                    best_r, best_s = r, st
            anc_wav = tmpdir / f"anc_{tid}.wav"
            sf.write(anc_wav, a1[best_s : min(len(a1), best_s + win_n)], SR, subtype="PCM_24")

        g2, n2, d2, notes2 = make_guide(tid, 33, TOTAL_BARS + 1)
        a2, dt2 = run_gen(f"{tid}_h2", g2, 0.0, d2, cap, ref_wav=anc_wav, steps=8, cfg_scale=1.0, use_adg=False, seed=7200 + idx * 41)
        ch2 = measure_chroma_fidelity(g2, a2, SR)
        a2 = _norm_rms(_soft_gate(a2, notes2, grid, 33, release_sec=0.80), inst_rms[tid]) if notes2 else np.zeros((n2, 2), dtype=np.float32)
        attach_clip(
            tid, 33, TOTAL_BARS + 1, a2, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 7200 + idx * 41,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[33, TOTAL_BARS + 1])],
                       params={"steps": 8, "caption": cap}, seed=7200 + idx * 41, created_at=_utc_now()),
        )
        metrics_report[tid] = {
            "h1_chroma": round(ch1["chroma_cosine"], 3), "h1_sec": dt1,
            "h2_chroma": round(ch2["chroma_cosine"], 3), "h2_sec": dt2,
        }
        print(f"  [turbo inst | {tid:12s}] h1={dt1}s(ch={ch1['chroma_cosine']:.3f}) h2={dt2}s(ch={ch2['chroma_cosine']:.3f})", flush=True)

    # Cleanly unload 2B Turbo before loading 4B XL + Stage 5 Dual-LoRA
    del dit
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    # 3. STAGE B: 4B XL + Stage 5 Dual-LoRA Intimate Finnish Evening Indie Vocals
    print(f"\n=== STAGE B: Hiljainen huone — 4B XL + Stage 5 Dual-LoRA ({len(VOCAL_SECTIONS)} vocal sections) ===", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root, config_path="acestep-v15-xl-base", device=device, use_flash_attention=False, compile_model=False
    )
    if not ok:
        raise RuntimeError(msg)
    load_info = load_super_lora(dit, s5_lora, decoder_scale=0.82, lyric_scale=1.0)
    print(f"Loaded Stage 5 Dual-LoRA: {json.dumps(load_info)}", flush=True)

    sec_per_beat = 60.0 / BPM
    for sec in VOCAL_SECTIONS:
        key = sec["key"]
        sb, eb = sec["start_bar"], sec["end_bar"]
        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(0.82)
        set_lyric_encoder_lora_scale(dit, 1.0)

        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        g_notes = [
            GuideNote(b0 * sec_per_beat, (b0 + bd) * sec_per_beat, int(p), float(vel) / 127.0)
            for b0, bd, p, vel in sec["notes"]
        ]
        guide = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=10.0, release_ms=18.0)

        min_dur = 10.0
        if dur < min_dur:
            src_arr = np.pad(guide, ((0, int(round((min_dur - dur) * SR))), (0, 0)))
        else:
            src_arr = guide

        arr, dt = run_gen(
            key, src_arr, 0.0, dur, sec["caption"],
            lyrics=sec["lyrics"], lang="fi", ref_wav=None,
            steps=32, cfg_scale=2.6, use_adg=True, seed=int(sec["seed"]),
        )
        arr = arr[:n_samp]

        pf = measure_pitch_fidelity(guide, arr, SR, fmin=70.0)
        s0_t, s1_t = grid.bar_to_tick(sb), grid.bar_to_tick(eb)
        sec_notes = [n for n in score["vocals"] if (n.start_tick + n.duration_ticks) > s0_t and n.start_tick < s1_t]
        arr = _soft_gate(arr, sec_notes, grid, sb, release_sec=0.65)
        arr = _norm_rms(arr, 0.160 if key == "v7_outro" else 0.175)
        arr = apply_subtle_vocal_room(arr, SR, wet=0.14)

        attach_clip(
            "vocals", sb, eb, arr,
            {
                "config_path": "acestep-v15-xl-base",
                "lora": "stage5_fi_vocal_xl",
                "decoder_scale": 0.82,
                "lyric_lora_scale": 1.0,
                "steps": 32,
                "cfg_scale": 2.6,
                "use_adg": True,
                "vocal_language": "fi",
                "caption": sec["caption"],
                "lyrics": sec["lyrics"],
            },
            int(sec["seed"]),
            Provenance(
                operation="render_region",
                producer="super_instrument",
                model="acestep-v15-xl-base",
                lora=str(s5_lora),
                inputs=[ProvenanceInput(kind="symbolic", ref=f"vocals:{sb}-{eb}", role="symbolic_guide", range_bars=[sb, eb])],
                params={"key": key, "steps": 32, "cfg_scale": 2.6, "decoder_scale": 0.82, "lyric_lora_scale": 1.0},
                seed=int(sec["seed"]),
                created_at=_utc_now(),
            ),
        )
        oct_f = float(pf.get("within_1_semitone_octave_folded", 0.0))
        metrics_report[key] = {"sec": dt, "oct_fold": round(oct_f, 3)}
        print(f"  [stage5 | {key:12s} {sb:2d}..{eb:2d}] {dt}s oct_fold={oct_f:.3f}", flush=True)

    proj.data.get_track("vocals").clips.sort(key=lambda c: c.start_bar)

    # 4. Warm Intimate Indie Master Mixdown & Bounce
    mix = np.zeros((total_samples, 2), dtype=np.float64)
    for tr in proj.data.tracks:
        st = stems_full[tr.id].astype(np.float64)
        g = 10.0 ** (tr.mix.gain_db / 20.0)
        p = float(tr.mix.pan)
        gl = g * math.sqrt(max(0.0, 0.5 * (1.0 - p))) * math.sqrt(2.0)
        gr = g * math.sqrt(max(0.0, 0.5 * (1.0 + p))) * math.sqrt(2.0)
        mix[:, 0] += st[:, 0] * gl
        mix[:, 1] += st[:, 1] * gr

    # Gentle fade-out on last 1.5s of bar 64
    fade_n = int(1.5 * SR)
    mix[-fade_n:, :] *= np.linspace(1.0, 0.0, fade_n)[:, None]

    peak = float(np.max(np.abs(mix)))
    if peak > 0.88:
        mix = np.tanh(mix / (peak * 0.92)) * 0.88
    master = mix.astype(np.float32)

    bounces = proj_dir / "bounces"
    bounces.mkdir(parents=True, exist_ok=True)
    master_wav = bounces / f"{project_name}_master.wav"
    master_flac = bounces / f"{project_name}_master.flac"
    master_mp3 = bounces / f"{project_name}_master.mp3"
    sf.write(master_wav, master, SR, subtype="PCM_24")
    sf.write(master_flac, master, SR, format="FLAC", subtype="PCM_24")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(master_wav), "-b:a", "256k", str(master_mp3)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    proj.save()
    shutil.rmtree(tmpdir, ignore_errors=True)

    m_metrics = compute_metrics(master, SR)
    summary = {
        "project": str(proj_dir),
        "master_wav": str(master_wav),
        "master_mp3": str(master_mp3),
        "duration_sec": round(total_samples / SR, 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": m_metrics,
        "tracks": metrics_report,
    }
    print("\n=== HILJAINEN HUONE v1 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
