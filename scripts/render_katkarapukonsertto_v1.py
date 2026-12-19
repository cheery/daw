"""Katkarapukonsertto nro 1 ("Mahdoton Pyrstö") — 1:48 (72 bars @ 160 BPM) Impossible Vocal Concerto!

A virtuosic Baroque-Metal / Prog-Opera shrimp concerto in D harmonic minor designed to be
physically impossible for any human singer to perform:
  - 4-octave vocal span (abyssal D2=38 to whistle-register F6=89)
  - Instantaneous 2.5-octave leaps inside single Finnish words
  - Literal 4-octave syllable-to-syllable hocket ping-pong (D2 <-> D6/F6)
  - Breathless 160 BPM Finnish shrimp tongue-twister coloratura
  - Simultaneous 2-voice contrapuntal speed-fugue at 160 BPM (2.5 octaves apart)
  - 3-octave solo chromatic/arpeggio cadenza

Architecture:
  - Custom 160 BPM Baroque-Metal drums + tuned orchestral timpani (D2/A2/Bb2) + shrimp-splash coda
  - 3 cohesive orchestral/metal stems rendered via 2B Turbo (`stage2_turbo_super`, 8 steps) on local XPU:
      `bass_brass`, `harpsichord_lead`, `strings_orch`
  - 2 superhuman Finnish vocal tracks rendered via 4B XL + Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`, 32 steps):
      `voc_coloratura` (extreme whistle-soprano coloratura, A3..F6)
      `voc_subbass`    (abyssal basso profundo & fugue counterpoint, D2..Bb3)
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

BPM = 160.0  # 1 beat = 0.375s, 1 bar = 1.50s, 72 bars = 108.00 seconds (1:48)
SR = 48000
PPQ = 960
BAR_TICKS = PPQ * 4
TOTAL_BARS = 72

# Dramatic D harmonic minor Baroque-Metal chord palette
CHORDS: dict[str, tuple[int, list[int]]] = {
    "Dm":    (38, [62, 65, 69, 74]),
    "Gm":    (43, [55, 62, 67, 70]),
    "A7":    (45, [57, 61, 64, 67]),
    "Bb":    (46, [58, 62, 65, 70]),
    "C#dim": (37, [61, 64, 67, 70]),
    "Edim":  (40, [64, 67, 70, 73]),
    "F":     (41, [53, 60, 65, 69]),
    "C":     (36, [60, 64, 67, 72]),
    "Eb":    (39, [63, 67, 70, 75]),
}

SECTION_DEFS: list[tuple[str, str, int, int, list[str]]] = [
    ("overture",   "1. Barokki-alkusoitto",             1,  9, ["Dm", "A7", "Dm", "C#dim", "Dm", "Gm", "A7", "Dm"]),
    ("aria",       "2. Kuningattaren katkarapu-aaria",  9, 17, ["Dm", "Bb", "Gm", "A7", "Dm", "C#dim", "Gm", "A7"]),
    ("twister",    "3. Kielenkääntäjän rapuralli",     17, 25, ["Dm", "A7", "Bb", "A7", "Gm", "Dm", "Edim", "A7"]),
    ("hocket",     "4. Neljän oktaavin hyppy",         25, 33, ["Dm", "C#dim", "Dm", "A7", "Bb", "Gm", "A7", "Dm"]),
    ("abyss",      "5. Syvänmeren sub-basso",          33, 41, ["Dm", "Dm", "Bb", "Gm", "Eb", "C#dim", "A7", "Dm"]),
    ("fugue",      "6. Katkarapufuuga",                41, 49, ["Dm", "Gm", "A7", "Dm", "Bb", "Edim", "A7", "Dm"]),
    ("cadenza",    "7. Mahdoton kadenssi",             49, 57, ["Dm", "C#dim", "Gm", "A7", "Bb", "Edim", "A7", "A7"]),
    ("finale",     "8. Suuri katkarapufinaali",        57, 65, ["Dm", "Bb", "Gm", "A7", "Dm", "F", "Gm", "A7"]),
    ("coda",       "9. Kooda — Äänialan räjähdys",     65, 73, ["Dm", "Eb", "C#dim", "A7", "Dm", "Dm", "Dm", "Dm"]),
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
# TWO SUPERHUMAN VOCAL TRACKS:
#   1) voc_coloratura — Extreme Operatic Coloratura Soprano (A3..F6)
#   2) voc_subbass    — Abyssal Basso Profundo & Fugue Bass (D2..Bb3)
# =====================================================================

SOPRANO_CAP_ARIA = (
    "solo virtuosic extreme operatic coloratura soprano singing voice in finnish, "
    "blistering staccato Queen of the Night arpeggios, impossible rapid multi-octave leaps up to whistle register, "
    "crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
)

SOPRANO_CAP_FAST = (
    "solo hyper-virtuosic athletic operatic soprano singing voice in finnish, "
    "lightning-fast breathless staccato coloratura tongue-twister delivery with extreme pitch leaps, "
    "crystal clear native finnish pronunciation, clean dry studio acapella singing vocals only, no instruments"
)

BASS_CAP_SPOKEN = (
    "solo theatrical abyssal deep bass male spoken word voice in finnish, "
    "dramatic ominous concert announcement, crystal clear native finnish pronunciation, "
    "dry studio vocal only, no singing, no instruments"
)

BASS_CAP_OPERA = (
    "solo thunderous abyssal operatic basso profundo male singing voice in finnish, "
    "subterranean deep resonant bass register with razor-sharp staccato power, "
    "crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
)

VOCAL_CLIPS: list[dict[str, Any]] = [
    # --- SECTION 1 (bars 5..9): Dramatic spoken bass warning ---
    {
        "track": "voc_subbass",
        "key": "b1_warning",
        "start_bar": 5,
        "end_bar": 9,
        "spoken": True,
        "lora_scale": 0.72,
        "cfg": 2.4,
        "seed": 9101,
        "caption": BASS_CAP_SPOKEN,
        "lyrics": "[Spoken Word]\nVaroitus. Ihminen ei pysty tähän.\nKatkarapu alkaa!",
        "notes": [
            # 16 beats total (6.0s): dramatic low narration
            (0.0, 0.7, 45, 92), (0.8, 0.7, 43, 90), (1.6, 1.0, 41, 88),
            (3.2, 0.6, 45, 94), (3.9, 0.6, 44, 92), (4.6, 0.6, 43, 90),
            (5.3, 0.5, 41, 90), (5.9, 0.6, 43, 92), (6.6, 0.6, 41, 90),
            (7.3, 0.7, 40, 92), (8.1, 1.1, 38, 96),
            # Kat-ka-ra-pu al-kaa!
            (10.0, 0.6, 45, 112), (10.7, 0.6, 45, 112), (11.4, 0.6, 48, 114),
            (12.1, 0.7, 50, 116), (13.0, 0.9, 45, 118), (14.0, 1.6, 38, 120),
        ],
    },
    # --- SECTION 2 (bars 9..17): Impossible Queen-of-the-Night Coloratura Aria ---
    {
        "track": "voc_coloratura",
        "key": "s2_aria",
        "start_bar": 9,
        "end_bar": 17,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9202,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": (
            "[Chorus]\n"
            "Katkarapu ui syvyyksissä\n"
            "pyrstö potkii tahtiin\n"
            "Kitiinikuori kimaltaa\n"
            "kun nousee korkeuteen!"
        ),
        "notes": [
            # Bar 9-10: Kat-ka-ra-pu ui sy-vyyk-sis-sä (2-octave leap on syllable 2!)
            (0.0, 0.85, 62, 112), (0.9, 0.85, 86, 122), (1.8, 0.85, 81, 116), (2.7, 0.85, 77, 114),
            (3.7, 0.70, 74, 112), (4.5, 0.75, 77, 114), (5.3, 0.80, 81, 118), (6.2, 0.80, 86, 122), (7.1, 0.75, 81, 114),
            # Bar 11-12: pyrs-tö pot-kii tah-tiin (22-semitone plunge & rocket rebound!)
            (8.2, 0.90, 82, 118), (9.2, 0.85, 62, 112), (10.2, 0.90, 82, 120),
            (11.2, 0.90, 79, 116), (12.2, 1.10, 81, 118), (13.4, 2.00, 85, 122),
            # Bar 13-14: Ki-tii-ni-kuo-ri ki-mal-taa (blistering staccato descending/ascending arpeggio)
            (16.0, 0.70, 86, 120), (16.8, 0.70, 85, 118), (17.6, 0.70, 81, 116), (18.4, 0.75, 77, 114),
            (19.2, 0.75, 74, 112), (20.1, 0.80, 77, 116), (21.0, 0.85, 81, 120), (22.0, 1.40, 86, 124),
            # Bar 15-16: kun nou-see kor-keu-teen! (rocket to F6!)
            (24.0, 0.80, 69, 112), (24.9, 0.90, 74, 116), (25.9, 0.90, 81, 120),
            (26.9, 1.00, 86, 122), (28.0, 1.10, 88, 124), (29.2, 2.50, 89, 126),
        ],
    },
    # --- SECTION 3 (bars 17..25): Breathless 160 BPM Finnish Tongue-Twister ---
    {
        "track": "voc_coloratura",
        "key": "s3_twister",
        "start_bar": 17,
        "end_bar": 25,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9303,
        "caption": SOPRANO_CAP_FAST,
        "lyrics": (
            "[Chorus]\n"
            "Katkarapu rapuralli\n"
            "kuoritut ja keitetyt\n"
            "tuntosarvi tremolo\n"
            "pyrstöpotku polyfonia\n"
            "syvämeren sinfonia!"
        ),
        "notes": [
            # Bar 17-18: Kat-ka-ra-pu ra-pu-ral-li (zig-zag 1.5-octave leaps!)
            (0.0, 0.65, 74, 116), (0.7, 0.65, 86, 120), (1.4, 0.65, 77, 114), (2.1, 0.65, 81, 118),
            (3.0, 0.65, 69, 114), (3.7, 0.65, 85, 120), (4.4, 0.65, 76, 114), (5.1, 0.75, 81, 118),
            # Bar 19-20: kuo-ri-tut ja kei-te-tyt
            (6.5, 0.65, 70, 114), (7.2, 0.65, 82, 120), (7.9, 0.65, 74, 114), (8.6, 0.55, 77, 116),
            (9.4, 0.65, 69, 114), (10.1, 0.65, 81, 120), (10.8, 0.75, 85, 122),
            # Bar 21-22: tun-to-sar-vi tre-mo-lo
            (12.2, 0.65, 79, 118), (12.9, 0.65, 67, 112), (13.6, 0.65, 82, 120), (14.3, 0.65, 74, 114),
            (15.2, 0.65, 86, 122), (15.9, 0.65, 81, 118), (16.6, 0.75, 86, 122),
            # Bar 23-24: pyrs-tö-pot-ku po-ly-fo-ni-a
            (18.0, 0.60, 74, 116), (18.65, 0.60, 77, 116), (19.3, 0.60, 81, 118), (19.95, 0.60, 86, 122),
            (20.7, 0.60, 70, 114), (21.35, 0.60, 76, 116), (22.0, 0.60, 79, 118), (22.65, 0.60, 85, 122), (23.3, 0.65, 81, 118),
            # Bar 25 (beats 24..32): sy-vä-me-ren sin-fo-ni-a!
            (24.5, 0.65, 74, 116), (25.2, 0.65, 77, 118), (25.9, 0.65, 81, 120), (26.6, 0.65, 85, 122),
            (27.5, 0.70, 86, 124), (28.3, 0.70, 88, 124), (29.1, 0.70, 89, 126), (29.9, 1.80, 86, 126),
        ],
    },
    {
        "track": "voc_subbass",
        "key": "b3_twister_echo",
        "start_bar": 17,
        "end_bar": 25,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9304,
        "caption": BASS_CAP_OPERA,
        "lyrics": "[Chorus]\nKatkarapu!\nKeitetty!\nPyrstöpotku!\nSinfonia!",
        "notes": [
            # Syncopated thunderous bass hits underneath the soprano tongue-twister
            (5.5, 0.6, 38, 116), (6.1, 0.6, 41, 116), (6.7, 0.6, 45, 118), (7.3, 0.8, 38, 120),
            (11.5, 0.7, 46, 116), (12.3, 0.7, 45, 118), (13.1, 0.9, 43, 118),
            (17.5, 0.6, 43, 116), (18.1, 0.6, 46, 118), (18.7, 0.6, 45, 118), (19.3, 0.8, 38, 120),
            (28.0, 0.7, 45, 120), (28.8, 0.7, 43, 120), (29.6, 0.7, 41, 122), (30.4, 1.4, 38, 124),
        ],
    },
    # --- SECTION 4 (bars 25..33): LITERAL 4-OCTAVE IMPOSSIBLE HOCKET (D2 <-> D6/F6!) ---
    {
        "track": "voc_subbass",
        "key": "b4_hocket",
        "start_bar": 25,
        "end_bar": 33,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9405,
        "caption": BASS_CAP_OPERA,
        "lyrics": "[Chorus]\nKatkarapu!\nSyvä meri!\nPohjasta!\nKatkarapu!",
        "notes": [
            # Beats 0..3.8: Kat-ka-ra-pu! (abyssal D2 = 38!)
            (0.0, 0.75, 38, 122), (0.8, 0.75, 41, 120), (1.6, 0.75, 45, 122), (2.4, 1.20, 38, 124),
            # Beats 8..11.8: Sy-vä me-ri! (D2..C#2!)
            (8.0, 0.80, 38, 122), (8.9, 0.80, 41, 120), (9.8, 0.80, 40, 120), (10.7, 1.10, 37, 124),
            # Beats 16..18.5: Poh-jas-ta! (Bb2 -> D2)
            (16.0, 0.70, 46, 122), (16.8, 0.70, 43, 120), (17.6, 0.90, 38, 124),
            # Beats 24..27.5: Kat-ka-ra-pu! (D2 thunder)
            (24.0, 0.75, 45, 122), (24.8, 0.75, 41, 122), (25.6, 0.75, 40, 122), (26.4, 1.60, 38, 126),
        ],
    },
    {
        "track": "voc_coloratura",
        "key": "s4_hocket",
        "start_bar": 25,
        "end_bar": 33,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9406,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": "[Chorus]\nKorkealle!\nTähtiin asti!\nTaivaaseen!\nMahdoton katkarapu!",
        "notes": [
            # Beats 4..7.8: Kor-ke-al-le! (D6 = 86, 4 FULL OCTAVES above bass D2!)
            (4.0, 0.75, 86, 124), (4.8, 0.75, 85, 122), (5.6, 0.75, 88, 124), (6.4, 1.20, 86, 126),
            # Beats 12..15.8: Täh-tiin as-ti! (A5 -> F6!)
            (12.0, 0.80, 81, 122), (12.9, 0.80, 86, 124), (13.8, 0.80, 88, 124), (14.7, 1.10, 89, 126),
            # Beats 19..23.5: Tai-vaa-seen! (leaping D5 -> D6 -> F6)
            (19.2, 0.80, 74, 118), (20.1, 0.90, 86, 124), (21.1, 1.80, 89, 126),
            # Beats 26.5..32: Mah-do-ton kat-ka-ra-pu! (overlapping bass by 4 full octaves!)
            (26.5, 0.65, 81, 120), (27.2, 0.65, 85, 122), (27.9, 0.65, 86, 124),
            (28.6, 0.65, 74, 118), (29.3, 0.65, 81, 122), (30.0, 0.70, 86, 124), (30.8, 1.10, 89, 126),
        ],
    },
    # --- SECTION 5 (bars 33..41): Abyssal Sub-Bass Heavy Drop + High Soprano Descant ---
    {
        "track": "voc_subbass",
        "key": "b5_abyss",
        "start_bar": 33,
        "end_bar": 41,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9507,
        "caption": BASS_CAP_OPERA,
        "lyrics": (
            "[Chorus]\n"
            "Kymmenen jalkaa pohjamudassa\n"
            "pimeän meren kuningas\n"
            "Keitettynä punainen\n"
            "elävänä läpinäkyvä!"
        ),
        "notes": [
            # Bar 33-34: Kym-me-nen jal-kaa poh-ja-mu-das-sa
            (0.0, 0.70, 38, 118), (0.75, 0.70, 38, 116), (1.5, 0.70, 41, 118),
            (2.3, 0.80, 45, 120), (3.2, 0.80, 43, 118),
            (4.1, 0.70, 41, 116), (4.85, 0.70, 40, 116), (5.6, 0.70, 38, 118), (6.35, 0.70, 37, 118), (7.1, 0.85, 38, 120),
            # Bar 35-36: pi-me-än me-ren ku-nin-gas
            (8.5, 0.80, 46, 118), (9.4, 0.80, 45, 116), (10.3, 0.80, 43, 118),
            (11.3, 0.80, 41, 116), (12.2, 0.80, 43, 118), (13.1, 0.80, 45, 120), (14.0, 0.80, 43, 118), (14.9, 1.00, 38, 120),
            # Bar 37-38: Kei-tet-ty-nä pu-nai-nen
            (16.5, 0.85, 39, 118), (17.4, 0.85, 43, 118), (18.3, 0.85, 46, 120), (19.2, 0.85, 43, 118),
            (20.3, 0.90, 45, 120), (21.3, 0.90, 41, 118), (22.3, 1.30, 37, 122),
            # Bar 39-40: e-lä-vä-nä lä-pi-nä-ky-vä!
            (24.0, 0.75, 45, 120), (24.8, 0.75, 43, 118), (25.6, 0.75, 41, 118), (26.4, 0.75, 40, 118),
            (27.3, 0.75, 38, 120), (28.1, 0.75, 41, 120), (28.9, 0.75, 45, 122), (29.7, 0.75, 40, 120), (30.5, 1.40, 38, 124),
        ],
    },
    {
        "track": "voc_coloratura",
        "key": "s5_descant",
        "start_bar": 37,
        "end_bar": 41,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9508,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": "[Chorus]\nPunainen! Läpinäkyvä!\nKorkealla laulaa katkarapu!",
        "notes": [
            # 16 beats (bars 37..41): ethereal piercing high soprano descant over abyssal bass!
            (0.5, 0.85, 82, 112), (1.4, 0.85, 87, 118), (2.3, 1.30, 86, 116),
            (4.2, 0.65, 81, 114), (4.9, 0.65, 85, 118), (5.6, 0.65, 86, 120), (6.3, 0.65, 88, 122), (7.0, 1.10, 86, 118),
            # Kor-ke-al-la lau-laa kat-ka-ra-pu!
            (8.6, 0.65, 81, 116), (9.3, 0.65, 86, 122), (10.0, 0.65, 85, 118), (10.7, 0.65, 81, 116),
            (11.5, 0.75, 86, 122), (12.3, 0.75, 88, 124),
            (13.2, 0.60, 86, 122), (13.85, 0.60, 88, 124), (14.5, 0.60, 89, 126), (15.15, 0.80, 86, 124),
        ],
    },
    # --- SECTION 6 (bars 41..49): IMPOSSIBLE TWO-VOICE BAROQUE SPEED FUGUE ---
    {
        "track": "voc_subbass",
        "key": "b6_fugue",
        "start_bar": 41,
        "end_bar": 49,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9609,
        "caption": BASS_CAP_OPERA,
        "lyrics": (
            "[Chorus]\n"
            "Kitiini kilisee, pyrstö räjähtää\n"
            "katkarapuparvi pyörii ympyrää\n"
            "kukaan ihminen ei hengitä näin\n"
            "katkarapu lentää ylöspäin!"
        ),
        "notes": [
            # Fugue leader (beats 0..28, sharp baroque contour in D3..Bb3)
            (0.0, 0.65, 50, 116), (0.7, 0.65, 53, 116), (1.4, 0.65, 57, 118),
            (2.1, 0.65, 55, 116), (2.8, 0.65, 53, 116), (3.5, 0.65, 52, 116),
            (4.2, 0.65, 50, 116), (4.9, 0.65, 49, 118), (5.6, 0.65, 50, 118), (6.3, 0.65, 55, 118), (7.0, 0.85, 57, 120),
            # kat-ka-ra-pu-par-vi pyö-rii ym-py-rää
            (8.2, 0.60, 50, 116), (8.85, 0.60, 53, 116), (9.5, 0.60, 57, 118), (10.15, 0.60, 58, 120),
            (10.8, 0.60, 57, 118), (11.45, 0.60, 53, 116), (12.1, 0.65, 52, 116), (12.8, 0.65, 49, 118),
            (13.5, 0.65, 50, 118), (14.2, 0.65, 53, 118), (14.9, 0.80, 50, 120),
            # ku-kaan ih-mi-nen ei hen-gi-tä näin
            (16.0, 0.65, 46, 116), (16.7, 0.65, 50, 118), (17.4, 0.65, 53, 118), (18.1, 0.65, 55, 118),
            (18.8, 0.65, 52, 116), (19.5, 0.65, 55, 118), (20.2, 0.65, 57, 120), (20.9, 0.65, 55, 118), (21.6, 0.65, 52, 118), (22.3, 0.85, 49, 120),
            # kat-ka-ra-pu len-tää y-lös-päin!
            (23.5, 0.65, 45, 118), (24.2, 0.65, 49, 118), (24.9, 0.65, 52, 120), (25.6, 0.65, 55, 120),
            (26.3, 0.70, 57, 122), (27.1, 0.70, 53, 120), (27.9, 0.70, 50, 122), (28.7, 0.70, 45, 122), (29.5, 1.60, 38, 126),
        ],
    },
    {
        "track": "voc_coloratura",
        "key": "s6_fugue_canon",
        "start_bar": 41,
        "end_bar": 49,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9610,
        "caption": SOPRANO_CAP_FAST,
        "lyrics": (
            "[Chorus]\n"
            "Kitiini kilisee, pyrstö räjähtää\n"
            "katkarapuparvi pyörii ympyrää\n"
            "kukaan ihminen ei hengitä näin\n"
            "katkarapu lentää ylöspäin!"
        ),
        "notes": [
            # Enters in canon 3 beats later, 2 FULL OCTAVES HIGHER (D5..F6)!
            (3.0, 0.60, 74, 116), (3.65, 0.60, 77, 116), (4.3, 0.60, 81, 118),
            (4.95, 0.60, 79, 116), (5.6, 0.60, 77, 116), (6.25, 0.60, 76, 116),
            (6.9, 0.60, 74, 116), (7.55, 0.60, 73, 118), (8.2, 0.60, 74, 118), (8.85, 0.60, 79, 120), (9.5, 0.75, 81, 122),
            # kat-ka-ra-pu-par-vi pyö-rii ym-py-rää
            (10.6, 0.58, 74, 118), (11.2, 0.58, 77, 118), (11.8, 0.58, 81, 120), (12.4, 0.58, 82, 122),
            (13.0, 0.58, 81, 120), (13.6, 0.58, 77, 118), (14.2, 0.60, 76, 118), (14.85, 0.60, 73, 118),
            (15.5, 0.60, 74, 120), (16.15, 0.60, 81, 122), (16.8, 0.75, 86, 124),
            # ku-kaan ih-mi-nen ei hen-gi-tä näin
            (17.9, 0.60, 70, 116), (18.55, 0.60, 74, 118), (19.2, 0.60, 77, 118), (19.85, 0.60, 79, 120),
            (20.5, 0.60, 76, 118), (21.15, 0.60, 79, 120), (21.8, 0.60, 81, 122), (22.45, 0.60, 85, 124), (23.1, 0.60, 86, 124), (23.75, 0.75, 81, 122),
            # kat-ka-ra-pu len-tää y-lös-päin! (climbs to F6!)
            (24.8, 0.60, 74, 120), (25.45, 0.60, 77, 120), (26.1, 0.60, 81, 122), (26.75, 0.60, 85, 124),
            (27.4, 0.65, 86, 124), (28.1, 0.65, 88, 126), (28.8, 0.65, 86, 124), (29.5, 0.70, 88, 126), (30.3, 1.50, 89, 127),
        ],
    },
    # --- SECTION 7 (bars 49..57): SUPERHUMAN 3-OCTAVE SOLO CADENZA (A3 -> F6!) ---
    {
        "track": "voc_coloratura",
        "key": "s7_cadenza",
        "start_bar": 49,
        "end_bar": 57,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9711,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": (
            "[Chorus]\n"
            "Yksi kaksi kolme neljä\n"
            "tuhat katkarapua\n"
            "hyppää yli taivaanrannan\n"
            "laulaa yli äänen rajan\n"
            "Katkarapu!"
        ),
        "notes": [
            # Starts all the way down at A3(57) and rockets across nearly 3 octaves!
            # Yk-si kak-si kol-me nel-jä
            (0.0, 0.75, 57, 108), (0.8, 0.75, 62, 110), (1.6, 0.75, 65, 112), (2.4, 0.75, 69, 114),
            (3.2, 0.75, 73, 116), (4.0, 0.75, 74, 118), (4.8, 0.75, 77, 118), (5.6, 0.80, 81, 120),
            # tu-hat kat-ka-ra-pu-a (wild leaps 62 <-> 86!)
            (6.8, 0.70, 62, 112), (7.55, 0.70, 81, 120), (8.3, 0.70, 67, 114), (9.05, 0.70, 82, 122),
            (9.8, 0.70, 70, 114), (10.55, 0.70, 85, 122), (11.3, 0.85, 86, 124),
            # hyp-pää y-li tai-vaan-ran-nan
            (12.8, 0.70, 74, 118), (13.55, 0.70, 86, 124), (14.3, 0.70, 77, 118), (15.05, 0.70, 88, 124),
            (15.8, 0.70, 81, 120), (16.55, 0.70, 86, 124), (17.3, 0.70, 85, 122), (18.05, 0.85, 81, 120),
            # lau-laa y-li ää-nen ra-jan
            (19.5, 0.70, 70, 116), (20.25, 0.70, 76, 118), (21.0, 0.70, 79, 120), (21.75, 0.70, 82, 122),
            (22.5, 0.75, 85, 124), (23.3, 0.75, 86, 124), (24.1, 0.75, 88, 126), (24.9, 0.85, 89, 127),
            # Kat-ka-ra-pu! (final dazzling 2-octave jump into the finale!)
            (26.5, 0.85, 69, 118), (27.4, 0.85, 81, 122), (28.3, 0.90, 86, 126), (29.3, 2.40, 89, 127),
        ],
    },
    # --- SECTION 8 (bars 57..65): FULL DOUBLE-KICK BAROQUE-METAL CLIMAX (BOTH VOICES!) ---
    {
        "track": "voc_coloratura",
        "key": "s8_finale",
        "start_bar": 57,
        "end_bar": 65,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9812,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": (
            "[Chorus]\n"
            "Katkarapu on mahdoton!\n"
            "Ääni rikkoo taivaankannen!\n"
            "Pyrstö iskee salaman!\n"
            "Katkarapukonsertto soi!"
        ),
        "notes": [
            # Kat-ka-ra-pu on mah-do-ton!
            (0.0, 0.75, 74, 120), (0.8, 0.75, 86, 126), (1.6, 0.75, 81, 122), (2.4, 0.75, 77, 120),
            (3.2, 0.65, 74, 118), (4.0, 0.85, 82, 124), (4.9, 0.85, 86, 126), (5.8, 1.40, 81, 124),
            # Ää-ni rik-koo tai-vaan-kan-nen!
            (8.0, 0.80, 79, 120), (8.85, 0.80, 82, 122), (9.7, 0.80, 86, 124), (10.55, 0.80, 82, 122),
            (11.5, 0.80, 81, 122), (12.35, 0.80, 85, 124), (13.2, 0.85, 88, 126), (14.1, 1.40, 86, 126),
            # Pyrs-tö is-kee sa-la-man!
            (16.0, 0.85, 86, 124), (16.9, 0.85, 74, 118), (17.8, 0.85, 86, 124), (18.7, 0.85, 84, 122),
            (19.7, 0.85, 81, 122), (20.6, 0.85, 84, 124), (21.5, 1.50, 89, 127),
            # Kat-ka-ra-pu-kon-sert-to soi!
            (23.8, 0.70, 79, 120), (24.55, 0.70, 82, 122), (25.3, 0.70, 86, 124), (26.05, 0.70, 81, 122),
            (26.8, 0.75, 85, 124), (27.6, 0.75, 86, 126), (28.4, 0.80, 88, 126), (29.3, 2.40, 86, 127),
        ],
    },
    {
        "track": "voc_subbass",
        "key": "b8_finale",
        "start_bar": 57,
        "end_bar": 65,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9813,
        "caption": BASS_CAP_OPERA,
        "lyrics": (
            "[Chorus]\n"
            "Katkarapu on mahdoton!\n"
            "Ääni rikkoo taivaankannen!\n"
            "Pyrstö iskee salaman!\n"
            "Katkarapukonsertto soi!"
        ),
        "notes": [
            # Exact rhythmic union with soprano — 3 TO 4 OCTAVES LOWER (D2..A3)!
            (0.0, 0.75, 38, 122), (0.8, 0.75, 50, 124), (1.6, 0.75, 45, 122), (2.4, 0.75, 41, 120),
            (3.2, 0.65, 38, 120), (4.0, 0.85, 46, 122), (4.9, 0.85, 50, 124), (5.8, 1.40, 45, 124),
            # Ää-ni rik-koo tai-vaan-kan-nen!
            (8.0, 0.80, 43, 122), (8.85, 0.80, 46, 122), (9.7, 0.80, 50, 124), (10.55, 0.80, 46, 122),
            (11.5, 0.80, 45, 122), (12.35, 0.80, 49, 124), (13.2, 0.85, 52, 124), (14.1, 1.40, 50, 124),
            # Pyrs-tö is-kee sa-la-man!
            (16.0, 0.85, 50, 124), (16.9, 0.85, 38, 122), (17.8, 0.85, 50, 124), (18.7, 0.85, 48, 122),
            (19.7, 0.85, 41, 122), (20.6, 0.85, 45, 122), (21.5, 1.50, 48, 126),
            # Kat-ka-ra-pu-kon-sert-to soi!
            (23.8, 0.70, 43, 122), (24.55, 0.70, 46, 122), (25.3, 0.70, 50, 124), (26.05, 0.70, 45, 122),
            (26.8, 0.75, 45, 124), (27.6, 0.75, 43, 124), (28.4, 0.80, 40, 124), (29.3, 2.40, 38, 127),
        ],
    },
    # --- SECTION 9 (bars 65..71): FINAL 4-OCTAVE MIC-DROP CHORD (D2 + F6!) ---
    {
        "track": "voc_coloratura",
        "key": "s9_coda",
        "start_bar": 65,
        "end_bar": 71,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9914,
        "caption": SOPRANO_CAP_ARIA,
        "lyrics": "[Chorus]\nKatkarapu!\nKatkarapu!\nKatkarapuuu!",
        "notes": [
            # 24 beats (9.0s): chromatic sprint up to sustained F6 (89)!
            (0.0, 0.70, 74, 120), (0.75, 0.70, 77, 120), (1.5, 0.70, 81, 122), (2.25, 1.10, 86, 124),
            (4.5, 0.70, 75, 120), (5.25, 0.70, 79, 122), (6.0, 0.70, 82, 124), (6.75, 1.10, 87, 126),
            (10.0, 0.85, 81, 124), (10.9, 0.85, 85, 124), (11.8, 0.90, 86, 126), (12.8, 1.00, 88, 126), (13.9, 7.50, 89, 127),
        ],
    },
    {
        "track": "voc_subbass",
        "key": "b9_coda",
        "start_bar": 65,
        "end_bar": 71,
        "spoken": False,
        "lora_scale": 0.82,
        "cfg": 2.6,
        "seed": 9915,
        "caption": BASS_CAP_OPERA,
        "lyrics": "[Chorus]\nKatkarapu!\nKatkarapu!\nKatkarapuuu!",
        "notes": [
            # 24 beats (9.0s): plunges down to abyssal sustained D2 (38) — 51 SEMITONES BELOW SOPRANO F6!
            (0.0, 0.70, 50, 122), (0.75, 0.70, 45, 122), (1.5, 0.70, 41, 122), (2.25, 1.10, 38, 124),
            (4.5, 0.70, 51, 122), (5.25, 0.70, 46, 122), (6.0, 0.70, 43, 122), (6.75, 1.10, 39, 124),
            (10.0, 0.85, 45, 124), (10.9, 0.85, 43, 124), (11.8, 0.90, 41, 124), (12.8, 1.00, 40, 126), (13.9, 7.50, 38, 127),
        ],
    },
]


# =====================================================================
# CUSTOM 160 BPM BAROQUE-METAL DRUMS + TUNED TIMPANI + SHRIMP SPLASH
# =====================================================================

def _synth_baroque_metal_drums(total_samples: int) -> np.ndarray:
    rng = np.random.default_rng(16042)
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

    # 1. Tight metal double-kick
    tk = np.arange(int(0.18 * SR), dtype=np.float32) / SR
    kick_f = 52.0 + 135.0 * np.exp(-tk * 55.0)
    kick = (np.sin(2.0 * np.pi * np.cumsum(kick_f) / SR) * np.exp(-tk * 22.0)
            + 0.35 * np.sin(2.0 * np.pi * 2400.0 * tk) * np.exp(-tk * 160.0))
    kick = np.tanh(kick * 1.4).astype(np.float32)

    # 2. Crisp symphonic-metal snare
    ts = np.arange(int(0.20 * SR), dtype=np.float32) / SR
    sn_noise = rng.standard_normal(len(ts)).astype(np.float32)
    # simple high-pass for sizzle
    sn_hp = np.diff(sn_noise, prepend=0.0)
    snare = (0.55 * np.sin(2.0 * np.pi * (195.0 + 70.0 * np.exp(-ts * 45.0)) * ts) * np.exp(-ts * 24.0)
             + 0.70 * sn_hp * np.exp(-ts * 19.0))
    snare = np.tanh(snare * 1.2).astype(np.float32)

    # 3. Tight hi-hat
    th = np.arange(int(0.055 * SR), dtype=np.float32) / SR
    hh_n = rng.standard_normal(len(th)).astype(np.float32)
    hat = (np.diff(np.diff(hh_n, prepend=0.0), prepend=0.0) * 0.30 * np.exp(-th * 75.0)).astype(np.float32)

    # 4. Orchestral crash cymbal
    tc = np.arange(int(1.25 * SR), dtype=np.float32) / SR
    cr_n = rng.standard_normal(len(tc)).astype(np.float32)
    crash = (np.diff(cr_n, prepend=0.0) * 0.25 * np.exp(-tc * 2.8)).astype(np.float32)

    # 5. Tuned Baroque Timpani generator (D2=73.4Hz, A2=110Hz, Bb2=116.5Hz)
    def make_timpani(freq: float) -> np.ndarray:
        tt = np.arange(int(0.55 * SR), dtype=np.float32) / SR
        f_inst = freq * (1.0 + 0.14 * np.exp(-tt * 32.0))
        ph = 2.0 * np.pi * np.cumsum(f_inst) / SR
        body = (0.85 * np.sin(ph) + 0.35 * np.sin(1.50 * ph) * np.exp(-tt * 8.0)
                + 0.15 * np.sin(2.0 * ph) * np.exp(-tt * 14.0)) * np.exp(-tt * 6.5)
        return np.tanh(body * 1.15).astype(np.float32)

    timp_d = make_timpani(73.42)
    timp_a = make_timpani(110.00)
    timp_bb = make_timpani(116.54)

    # 6. Tiny comical shrimp-tail water plop at bar 72!
    tp = np.arange(int(0.18 * SR), dtype=np.float32) / SR
    f_plop = 320.0 * np.exp(tp * 14.5)  # upward bubble bloop!
    plop = (np.sin(2.0 * np.pi * np.cumsum(f_plop) / SR) * np.exp(-tp * 22.0) * np.minimum(1.0, tp / 0.008)).astype(np.float32)

    for bar in range(1, TOTAL_BARS + 1):
        b0 = (bar - 1) * 4.0
        # Section 1 (1..8): Overture — timpani bursts + dramatic snare roll into bar 9
        if 1 <= bar <= 4:
            add_hit(b0 + 0.0, timp_d if bar % 2 == 1 else timp_a, 0.72, -0.18)
            add_hit(b0 + 2.0, timp_a if bar % 2 == 1 else timp_d, 0.55, 0.18)
            if bar == 1:
                add_hit(b0 + 0.0, crash, 0.50, 0.15)
            for k in range(8):
                add_hit(b0 + k * 0.5, hat, 0.22, 0.25)
        elif 5 <= bar <= 8:
            # Sparse tense timpani during bass warning
            if bar in (5, 7):
                add_hit(b0 + 0.0, timp_d, 0.65, -0.12)
            if bar == 8:
                for k in range(8):
                    add_hit(b0 + k * 0.5, snare, 0.22 + 0.07 * k, 0.0)
                add_hit(b0 + 3.5, timp_a, 0.75, 0.12)
        # Section 2 (9..16): Coloratura Aria — galloping baroque double-kick & crisp snare
        elif 9 <= bar <= 16:
            if bar == 9:
                add_hit(b0 + 0.0, crash, 0.60, -0.20)
            for k in (0.0, 0.5, 1.5, 2.0, 2.5, 3.5):
                add_hit(b0 + k, kick, 0.65, 0.0)
            add_hit(b0 + 1.0, snare, 0.62, 0.02)
            add_hit(b0 + 3.0, snare, 0.66, -0.02)
            for k in range(8):
                add_hit(b0 + k * 0.5, hat, 0.28 if k % 2 == 0 else 0.18, 0.22)
        # Section 3 (17..24): Tongue-Twister — blistering double-kick 8ths!
        elif 17 <= bar <= 24:
            if bar == 17:
                add_hit(b0 + 0.0, crash, 0.65, 0.22)
            for k in range(8):
                add_hit(b0 + k * 0.5, kick, 0.62 if k % 2 == 0 else 0.44, 0.0)
                add_hit(b0 + k * 0.5, hat, 0.25, -0.22)
            add_hit(b0 + 1.0, snare, 0.68, 0.0)
            add_hit(b0 + 3.0, snare, 0.70, 0.0)
            if bar == 24:
                for k in (2.5, 3.0, 3.25, 3.5, 3.75):
                    add_hit(b0 + k, snare, 0.65, 0.0)
        # Section 4 (25..32): 4-Octave Hocket — punchy timpani accents on every leap!
        elif 25 <= bar <= 32:
            if bar % 2 == 1:
                add_hit(b0 + 0.0, timp_d, 0.80, -0.20)
                add_hit(b0 + 0.0, kick, 0.75, 0.0)
                add_hit(b0 + 2.0, snare, 0.55, 0.0)
            else:
                add_hit(b0 + 0.0, crash, 0.48, 0.25)
                add_hit(b0 + 0.0, timp_a, 0.72, 0.20)
                add_hit(b0 + 2.0, snare, 0.62, 0.0)
            for k in range(8):
                add_hit(b0 + k * 0.5, hat, 0.24, 0.20)
        # Section 5 (33..40): Heavy half-time Abyssal Sub-Bass metal drop!
        elif 33 <= bar <= 40:
            if bar in (33, 37):
                add_hit(b0 + 0.0, crash, 0.72, -0.18)
            add_hit(b0 + 0.0, kick, 0.85, 0.0)
            add_hit(b0 + 0.5, kick, 0.65, 0.0)
            add_hit(b0 + 2.0, snare, 0.82, 0.0)
            add_hit(b0 + 3.0, kick, 0.72, 0.0)
            add_hit(b0 + 0.0, timp_d if bar % 2 == 1 else timp_bb, 0.62, -0.15)
            for k in range(4):
                add_hit(b0 + k * 1.0, hat, 0.30, 0.24)
        # Section 6 (41..48): Baroque Speed Fugue — crisp harpsichord-driving snare/kick
        elif 41 <= bar <= 48:
            if bar == 41:
                add_hit(b0 + 0.0, crash, 0.58, 0.20)
            for k in (0.0, 1.5, 2.0, 3.5):
                add_hit(b0 + k, kick, 0.62, 0.0)
            add_hit(b0 + 1.0, snare, 0.60, 0.0)
            add_hit(b0 + 3.0, snare, 0.64, 0.0)
            for k in range(8):
                add_hit(b0 + k * 0.5, hat, 0.24, -0.20)
        # Section 7 (49..56): Solo Cadenza — dramatic sparse timpani thunder only, building bar 55-56!
        elif 49 <= bar <= 56:
            if bar in (49, 51, 53):
                add_hit(b0 + 0.0, timp_d if bar == 49 else timp_a, 0.68, -0.15)
            if bar == 55:
                for k in range(4):
                    add_hit(b0 + k * 1.0, timp_a, 0.55 + 0.08 * k, 0.12)
            if bar == 56:
                for k in range(8):
                    add_hit(b0 + k * 0.5, snare, 0.35 + 0.07 * k, 0.0)
                    add_hit(b0 + k * 0.5, kick, 0.45 + 0.06 * k, 0.0)
        # Section 8 (57..64): FULL DOUBLE-KICK BAROQUE-METAL CLIMAX!
        elif 57 <= bar <= 64:
            if bar in (57, 61):
                add_hit(b0 + 0.0, crash, 0.78, -0.25)
                add_hit(b0 + 0.0, crash, 0.70, 0.25)
            for k in range(8):
                add_hit(b0 + k * 0.5, kick, 0.76 if k % 2 == 0 else 0.58, 0.0)
                add_hit(b0 + k * 0.5, hat, 0.30, 0.22 if k % 2 == 0 else -0.22)
            add_hit(b0 + 1.0, snare, 0.80, 0.0)
            add_hit(b0 + 3.0, snare, 0.84, 0.0)
            add_hit(b0 + 0.0, timp_d if bar % 2 == 1 else timp_a, 0.55, -0.18)
        # Section 9 (65..72): Coda — sprint into bar 71 orchestral slam + bar 72 shrimp splash!
        else:
            if 65 <= bar <= 70:
                for k in range(8):
                    add_hit(b0 + k * 0.5, kick, 0.72, 0.0)
                add_hit(b0 + 1.0, snare, 0.76, 0.0)
                add_hit(b0 + 3.0, snare, 0.80, 0.0)
                if bar in (65, 67, 69):
                    add_hit(b0 + 0.0, crash, 0.65, 0.18)
                if bar == 70:
                    for k in range(8):
                        add_hit(b0 + k * 0.5, timp_d, 0.55 + 0.05 * k, 0.0)
            elif bar == 71:
                # HUGE FINAL BAROQUE-METAL SLAM!
                add_hit(b0 + 0.0, kick, 0.98, 0.0)
                add_hit(b0 + 0.0, snare, 0.90, 0.0)
                add_hit(b0 + 0.0, timp_d, 0.95, 0.0)
                add_hit(b0 + 0.0, crash, 0.92, -0.25)
                add_hit(b0 + 0.0, crash, 0.92, 0.25)
            elif bar == 72:
                # Comical tiny shrimp-tail water plop in dead silence!
                add_hit(b0 + 2.2, plop, 0.82, 0.0)

    return np.tanh(out * 1.08).astype(np.float32)


# =====================================================================
# VIRTUOSO BAROQUE-METAL SCORE BUILDER
# =====================================================================

def build_score() -> dict[str, list[NoteEvent]]:
    tracks: dict[str, list[NoteEvent]] = {
        "bass_brass": [],
        "harpsichord_lead": [],
        "strings_orch": [],
        "voc_coloratura": [],
        "voc_subbass": [],
    }

    def add_n(tid: str, bar: int, beat0: float, dur_b: float, pitch: int, vel: int = 104) -> None:
        tracks[tid].append(
            NoteEvent(
                id=f"{tid}_{len(tracks[tid]) + 1:04d}",
                start_tick=_bt(bar, beat0),
                duration_ticks=max(60, int(round(dur_b * PPQ))),
                pitch=int(pitch),
                velocity=int(vel),
            )
        )

    for bar in range(1, TOTAL_BARS + 1):
        sym = BAR_CHORDS[bar - 1]
        root, voicing = CHORDS[sym]
        # Baroque-style Paganini 16th/8th arpeggio notes in upper register
        arp = [voicing[0], voicing[1], voicing[2], voicing[3], voicing[2], voicing[1], voicing[3], voicing[2]]

        if 1 <= bar <= 4:
            # 1a. Blistering Paganini harpsichord + dramatic strings & bass hits
            for k in range(8):
                add_n("harpsichord_lead", bar, k * 0.5, 0.42, arp[k], 112 if k % 4 == 0 else 98)
            add_n("bass_brass", bar, 0.0, 1.8, root, 114)
            add_n("bass_brass", bar, 2.0, 1.8, root + 12, 108)
            for p in voicing[:3]:
                add_n("strings_orch", bar, 0.0, 3.8, p, 102)
        elif 5 <= bar <= 8:
            # 1b. Tense held low strings + sparse harpsichord under bass warning
            if bar in (5, 7):
                add_n("bass_brass", bar, 0.0, 3.6, root, 104)
                for p in voicing[:2]:
                    add_n("strings_orch", bar, 0.0, 3.6, p - 12, 86)
            if bar == 8:
                # Rapid ascending harpsichord sweep launching the aria!
                scale_up = [62, 64, 65, 67, 69, 70, 73, 74]
                for k, p in enumerate(scale_up):
                    add_n("harpsichord_lead", bar, k * 0.5, 0.44, p, 100 + k * 3)
        elif 9 <= bar <= 16:
            # 2. Queen-of-the-Night Coloratura Aria: crisp galloping harpsichord + staccato strings
            for k in range(8):
                add_n("harpsichord_lead", bar, k * 0.5, 0.38, arp[k], 106 if k % 2 == 0 else 94)
            for bt in (0.0, 1.5, 2.0, 3.5):
                add_n("bass_brass", bar, bt, 0.45, root, 110)
            for bt in (0.0, 1.0, 2.0, 3.0):
                add_n("strings_orch", bar, bt, 0.55, voicing[int(bt) % len(voicing)], 96)
        elif 17 <= bar <= 24:
            # 3. Breathless Tongue-Twister: rapid baroque bass ostinato + sparkling harpsichord
            for k in range(8):
                add_n("bass_brass", bar, k * 0.5, 0.36, root + (12 if k % 2 == 1 else 0), 108)
                add_n("harpsichord_lead", bar, k * 0.5, 0.34, arp[(k * 2) % len(arp)], 104)
            for p in voicing[:3]:
                add_n("strings_orch", bar, 0.0, 1.8, p, 94)
                add_n("strings_orch", bar, 2.0, 1.8, p, 94)
        elif 25 <= bar <= 32:
            # 4. 4-Octave Hocket: punchy orchestral hits on bar 1/3 leaving clean air for impossible leaps!
            add_n("bass_brass", bar, 0.0, 1.2, root, 118)
            add_n("bass_brass", bar, 2.0, 0.8, root + 7, 110)
            for k in range(4):
                add_n("harpsichord_lead", bar, k * 1.0, 0.45, voicing[k % len(voicing)] + (12 if bar % 2 == 0 else 0), 106)
            for p in voicing[:3]:
                add_n("strings_orch", bar, 0.0, 0.9, p, 108)
                add_n("strings_orch", bar, 2.0, 0.9, p, 100)
        elif 33 <= bar <= 40:
            # 5. Heavy half-time Abyssal Sub-Bass metal drop!
            add_n("bass_brass", bar, 0.0, 1.8, root, 122)
            add_n("bass_brass", bar, 2.0, 1.8, root, 118)
            for p in (voicing[0] - 12, voicing[1] - 12, voicing[2] - 12):
                add_n("strings_orch", bar, 0.0, 3.8, p, 108)
            for k in range(4):
                add_n("harpsichord_lead", bar, k * 1.0, 0.42, voicing[k % len(voicing)], 96)
        elif 41 <= bar <= 48:
            # 6. Baroque Speed Fugue: crisp staccato contrapuntal harpsichord + walking strings
            for k in range(8):
                add_n("harpsichord_lead", bar, k * 0.5, 0.36, arp[k], 108)
            for k in range(4):
                add_n("bass_brass", bar, k * 1.0, 0.65, root + (0 if k % 2 == 0 else 7), 110)
                add_n("strings_orch", bar, k * 1.0, 0.70, voicing[k % len(voicing)], 98)
        elif 49 <= bar <= 56:
            # 7. Solo Cadenza: tense held orchestral tremolo + light harpsichord punctuation
            for p in voicing[:3]:
                add_n("strings_orch", bar, 0.0, 3.8, p, 92 if bar < 55 else 112)
            if bar in (49, 51, 53, 55, 56):
                add_n("bass_brass", bar, 0.0, 1.6, root, 104 if bar < 55 else 118)
            if bar >= 55:
                for k in range(8):
                    add_n("harpsichord_lead", bar, k * 0.5, 0.40, arp[k] + (12 if bar == 56 else 0), 110)
        elif 57 <= bar <= 64:
            # 8. FULL DOUBLE-KICK BAROQUE-METAL CLIMAX!
            for k in range(8):
                add_n("bass_brass", bar, k * 0.5, 0.40, root + (7 if k % 4 == 2 else 0), 120)
                add_n("harpsichord_lead", bar, k * 0.5, 0.40, arp[k] + (12 if k % 2 == 1 else 0), 116)
            for p in voicing:
                add_n("strings_orch", bar, 0.0, 3.8, p, 114)
        else:
            # 9. Coda (bars 65..72): frantic sprint 65..70, huge slam bar 71, silence bar 72!
            if 65 <= bar <= 70:
                for k in range(8):
                    add_n("bass_brass", bar, k * 0.5, 0.40, root, 122)
                    add_n("harpsichord_lead", bar, k * 0.5, 0.38, arp[k] + (12 if bar >= 68 else 0), 118)
                for p in voicing:
                    add_n("strings_orch", bar, 0.0, 3.8, p, 116)
            elif bar == 71:
                add_n("bass_brass", bar, 0.0, 1.8, 38, 127)
                for p in (62, 65, 69, 74):
                    add_n("strings_orch", bar, 0.0, 1.8, p, 127)
                    add_n("harpsichord_lead", bar, 0.0, 1.8, p, 127)

    # Vocal symbolic notes
    for sec in VOCAL_CLIPS:
        tid = sec["track"]
        sb = sec["start_bar"]
        for b0, bd, pitch, vel in sec["notes"]:
            add_n(tid, sb + int(b0 // 4.0), b0 % 4.0, bd, pitch, vel)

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

    project_name = "katkarapukonsertto_v1"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(
        proj_dir,
        name='Katkarapukonsertto nro 1 ("Mahdoton Pyrstö")',
        bpm=BPM,
        key="Dm",
    )
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("drums",            "Baroque-Metal Drums & Timpani",   "drums",      -1.2,  0.00,
         "virtuoso baroque metal double-kick drums and orchestral timpani"),
        ("bass_brass",       "Symphonic Metal Bass & Brass",    "bass",       -1.5,  0.00,
         "solo deep punchy symphonic metal electric bass guitar and dramatic low orchestral brass stabs, tight virtuoso tone, clean studio recording, single instrument only"),
        ("harpsichord_lead", "Neoclassical Harpsichord Shred",  "keys",       -3.0, -0.24,
         "solo virtuosic baroque harpsichord and neoclassical lead guitar rapid staccato arpeggios, crisp sparkling Paganini concert tone, clean studio recording, single instrument only"),
        ("strings_orch",     "Dramatic Baroque Strings",        "strings",    -3.4,  0.24,
         "solo dramatic symphonic baroque orchestra strings ensemble, fiery spiccato and intense tremolo, lush concert hall tone, clean studio recording, single instrument only"),
        ("voc_coloratura",   "Superhuman Coloratura Soprano",   "lead_vocal",  2.2, -0.06,
         SOPRANO_CAP_ARIA),
        ("voc_subbass",      "Abyssal Basso Profundo",          "lead_vocal",  2.0,  0.06,
         BASS_CAP_OPERA),
    ]
    for tid, tname, role, gain_db, pan, prompt in track_specs:
        proj.add_track(tid, tname, role=role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=gain_db, pan=pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=prompt)

    score = build_score()
    for tid, notes in score.items():
        if tid in ("voc_coloratura", "voc_subbass"):
            lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_CLIPS if s["track"] == tid]
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes, lyrics=lyrs)
        else:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes)

    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {tid: np.zeros((total_samples, 2), dtype=np.float32) for tid, *_ in track_specs}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-katkarapu-v1-"))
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

    def make_guide(tid: str, sb: int, eb: int, *, att_ms: float = 5.0, rel_ms: float = 10.0) -> tuple[np.ndarray, int, float, list[NoteEvent]]:
        s0 = grid.bar_to_tick(sb)
        s1 = grid.bar_to_tick(eb)
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in score[tid] if (n.start_tick + n.duration_ticks) > s0 and n.start_tick < s1]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0)
        return render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=att_ms, release_ms=rel_ms), n_samp, dur, sec_notes

    # 1. Custom 160 BPM Baroque-Metal Drums + Tuned Timpani + Shrimp Plop
    attach_clip(
        "drums", 1, TOTAL_BARS + 1, _synth_baroque_metal_drums(total_samples), {"mode": "baroque_metal_timpani_drums"}, 16042,
        Provenance(operation="render_region", producer="builtin_synth", params={"bpm": BPM}, seed=16042, created_at=_utc_now()),
    )

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"

    # 2. STAGE A: 2B Turbo Instruments (~1.5 min on local Intel Arc XPU)
    print(f"\n=== STAGE A: Katkarapukonsertto — 2B Turbo Instruments ({device}) ===", flush=True)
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
            bpm=int(round(BPM)), keyscale="D minor", timesignature="4", duration=dur,
            inference_steps=steps, guidance_scale=cfg_scale, use_adg=use_adg, shift=3.0, seed=seed, thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Gen failed {tag}: {res.error or res.status_message}")
        arr, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        arr = arr[: len(src_arr)] if len(arr) >= len(src_arr) else np.pad(arr, ((0, len(src_arr) - len(arr)), (0, 0)))
        return arr, round(time.perf_counter() - t0, 1)

    inst_rms = {"bass_brass": 0.160, "harpsichord_lead": 0.130, "strings_orch": 0.125}
    for idx, tid in enumerate(("bass_brass", "harpsichord_lead", "strings_orch"), start=1):
        cap = proj.data.get_track(tid).identity.prompt or ""
        # Two 36-bar (54.0s) halves with timbre anchor continuity!
        g1, n1, d1, notes1 = make_guide(tid, 1, 37)
        a1, dt1 = run_gen(f"{tid}_h1", g1, 0.0, d1, cap, steps=8, cfg_scale=1.0, use_adg=False, seed=6100 + idx * 37)
        ch1 = measure_chroma_fidelity(g1, a1, SR)
        a1 = _norm_rms(_soft_gate(a1, notes1, grid, 1, release_sec=0.45), inst_rms[tid]) if notes1 else np.zeros((n1, 2), dtype=np.float32)
        attach_clip(
            tid, 1, 37, a1, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 6100 + idx * 37,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[1, 37])],
                       params={"steps": 8, "caption": cap}, seed=6100 + idx * 37, created_at=_utc_now()),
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

        g2, n2, d2, notes2 = make_guide(tid, 37, TOTAL_BARS + 1)
        a2, dt2 = run_gen(f"{tid}_h2", g2, 0.0, d2, cap, ref_wav=anc_wav, steps=8, cfg_scale=1.0, use_adg=False, seed=6200 + idx * 37)
        ch2 = measure_chroma_fidelity(g2, a2, SR)
        a2 = _norm_rms(_soft_gate(a2, notes2, grid, 37, release_sec=0.45), inst_rms[tid]) if notes2 else np.zeros((n2, 2), dtype=np.float32)
        attach_clip(
            tid, 37, TOTAL_BARS + 1, a2, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 6200 + idx * 37,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[37, TOTAL_BARS + 1])],
                       params={"steps": 8, "caption": cap}, seed=6200 + idx * 37, created_at=_utc_now()),
        )
        metrics_report[tid] = {"h1_chroma": round(ch1["chroma_cosine"], 3), "h1_sec": dt1, "h2_chroma": round(ch2["chroma_cosine"], 3), "h2_sec": dt2}
        print(f"  [turbo inst | {tid:16s}] h1={dt1}s(ch={ch1['chroma_cosine']:.3f}) h2={dt2}s(ch={ch2['chroma_cosine']:.3f})", flush=True)

    # Unload 2B Turbo cleanly before loading 4B XL + Stage 5 Dual-LoRA
    del dit
    gc.collect()
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    # 3. STAGE B: 4B XL + Stage 5 Dual-LoRA Superhuman Dual-Voice Finnish Vocals!
    print(f"\n=== STAGE B: Katkarapukonsertto — 4B XL + Stage 5 Dual-LoRA ({len(VOCAL_CLIPS)} impossible vocal clips) ===", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root, config_path="acestep-v15-xl-base", device=device, use_flash_attention=False, compile_model=False
    )
    if not ok:
        raise RuntimeError(msg)
    load_info = load_super_lora(dit, s5_lora, decoder_scale=0.82, lyric_scale=1.0)
    print(f"Loaded Stage 5 Dual-LoRA: {json.dumps(load_info)}", flush=True)

    sec_per_beat = 60.0 / BPM
    timbre_anchors: dict[str, Path | None] = {"voc_coloratura": None, "voc_subbass": None}

    for sec in VOCAL_CLIPS:
        tid = sec["track"]
        key = sec["key"]
        sb, eb = sec["start_bar"], sec["end_bar"]
        is_spoken = bool(sec["spoken"])

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(float(sec["lora_scale"]))
        set_lyric_encoder_lora_scale(dit, 1.0)

        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        g_notes = [
            GuideNote(
                b0 * sec_per_beat,
                (b0 + bd) * sec_per_beat,
                int(p),
                float(vel) / 127.0,
            )
            for b0, bd, p, vel in sec["notes"]
        ]
        guide = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=8.0, release_ms=14.0)

        # Pad short (<10s) clips with silence tail while keeping repainting_end=dur so lyrics fit inside dur!
        min_dur = 10.0
        if dur < min_dur:
            pad_n = int(round((min_dur - dur) * SR))
            src_arr = np.pad(guide, ((0, pad_n), (0, 0)))
        else:
            src_arr = guide

        arr, dt = run_gen(
            key, src_arr, 0.0, dur, sec["caption"],
            lyrics=sec["lyrics"], lang="fi", ref_wav=None,
            steps=32, cfg_scale=float(sec["cfg"]), use_adg=True, seed=int(sec["seed"]),
        )
        arr = arr[:n_samp]

        pf = measure_pitch_fidelity(guide, arr, SR, fmin=65.0)
        s0_t, s1_t = grid.bar_to_tick(sb), grid.bar_to_tick(eb)
        sec_notes = [n for n in score[tid] if (n.start_tick + n.duration_ticks) > s0_t and n.start_tick < s1_t]
        arr = _soft_gate(arr, sec_notes, grid, sb, release_sec=0.40)

        target_rms = 0.145 if is_spoken else (0.165 if tid == "voc_coloratura" else 0.160)
        arr = _norm_rms(arr, target_rms)

        # Capture first singing clip of each voice as clean timbre anchor!
        if (not is_spoken) and timbre_anchors.get(tid) is None and len(arr) >= 4 * SR:
            anc_p = tmpdir / f"voc_anc_{tid}.wav"
            sf.write(anc_p, arr[: min(len(arr), 8 * SR)], SR, subtype="PCM_24")
            timbre_anchors[tid] = anc_p

        arr = apply_subtle_vocal_room(arr, SR, wet=0.05 if is_spoken else 0.14)

        attach_clip(
            tid, sb, eb, arr,
            {
                "config_path": "acestep-v15-xl-base",
                "lora": "stage5_fi_vocal_xl",
                "decoder_scale": float(sec["lora_scale"]),
                "lyric_lora_scale": 1.0,
                "steps": 32,
                "cfg_scale": float(sec["cfg"]),
                "use_adg": True,
                "vocal_language": "fi",
                "caption": sec["caption"],
                "lyrics": sec["lyrics"],
                "spoken": is_spoken,
            },
            int(sec["seed"]),
            Provenance(
                operation="render_region",
                producer="super_instrument",
                model="acestep-v15-xl-base",
                lora=str(s5_lora),
                inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[sb, eb])],
                params={
                    "key": key,
                    "steps": 32,
                    "cfg_scale": float(sec["cfg"]),
                    "decoder_scale": float(sec["lora_scale"]),
                    "lyric_lora_scale": 1.0,
                },
                seed=int(sec["seed"]),
                created_at=_utc_now(),
            ),
        )
        oct_f = float(pf.get("within_1_semitone_octave_folded", 0.0))
        metrics_report[key] = {"track": tid, "sec": dt, "oct_fold": round(oct_f, 3)}
        print(f"  [stage5 | {tid:14s} | {key:15s} {sb:2d}..{eb:2d}] {dt}s oct_fold={oct_f:.3f}", flush=True)

    for vtid in ("voc_coloratura", "voc_subbass"):
        proj.data.get_track(vtid).clips.sort(key=lambda c: c.start_bar)

    # 4. Master Mixdown & Bounce
    mix = np.zeros((total_samples, 2), dtype=np.float64)
    for tr in proj.data.tracks:
        st = stems_full[tr.id].astype(np.float64)
        g = 10.0 ** (tr.mix.gain_db / 20.0)
        p = float(tr.mix.pan)
        gl = g * math.sqrt(max(0.0, 0.5 * (1.0 - p))) * math.sqrt(2.0)
        gr = g * math.sqrt(max(0.0, 0.5 * (1.0 + p))) * math.sqrt(2.0)
        mix[:, 0] += st[:, 0] * gl
        mix[:, 1] += st[:, 1] * gr

    # Soft mastering limiter with crisp headroom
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
    print("\n=== KATKARAPUKONSERTTO v1 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
