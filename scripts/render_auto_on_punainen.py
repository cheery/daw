"""Auto on punainen — 2:00 (64 bars @ 128 BPM) Chaotic / Unhinged Avant-Garde Track!

Lyrics: ONLY "Auto on punainen" delivered in 8 completely different unhinged ways over 2 minutes:
  1. Bars  1.. 9 : Kuiskattu salaliitto (Eerie conspiratorial whisper)
  2. Bars  9..17 : Ylipirteä sirkus-polkka (Manic overly cheerful circus tenor)
  3. Bars 17..25 : Oopperadiiva (Over-the-top dramatic soprano!)
  4. Bars 25..33 : Paniikkipuhe (Frantic escalating nervous rapid speech)
  5. Bars 33..41 : Apokalyptinen doom-baritoni (Slow heavy doom metal!)
  6. Bars 41..49 : Sekopäinen hyppypop (Quirky eccentric octave-leaping pop)
  7. Bars 49..57 : Kaaos-punk-sirkusfinaali (Full unhinged screaming punk climax!)
  8. Bars 57..65 : Äkillinen hiljaisuus + kuiva toteava loppukaneetti (Awkward deadpan finish + clown honk!)

Architecture:
  - Custom chaotic multi-genre drum/percussion synth (ticking clock, ska-polka, glitch-punk, doom, dead-stop)
  - 4 cohesive stems rendered via 2B Turbo (`stage2_turbo_super`, 8 steps) on local Intel Arc XPU:
      `bass`, `brass_circus`, `keys_chaos`, `gtr_punk`
  - 8 unhinged vocal personas rendered via 4B XL (`stage4_fi_xl`, 28 steps, CFG=2.5) on local Intel Arc XPU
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
from render_musta_joulu import _install_xpu_vram_patch, _norm_rms, _soft_gate
from upgrade_musta_joulu_v5_phonetic import apply_subtle_vocal_room

BPM = 128.0  # 64 bars = 256 beats = EXACTLY 120.00 seconds!
SR = 48000
PPQ = 960
BAR_TICKS = PPQ * 4
TOTAL_BARS = 64

# Chaotic chromatic / Balkan-minor / circus chord palette (key: Dm)
CHORDS: dict[str, tuple[int, list[int]]] = {
    "Dm":    (38, [62, 65, 69, 74]),
    "Eb":    (39, [63, 67, 70, 75]),
    "Gm":    (43, [55, 62, 67, 70]),
    "A7":    (45, [57, 61, 64, 67]),
    "Bb":    (46, [58, 62, 65, 70]),
    "Abdim": (44, [56, 59, 62, 68]),
    "C":     (36, [60, 64, 67, 72]),
    "F":     (41, [53, 60, 65, 69]),
    "E7":    (40, [56, 59, 62, 64]),
}

SECTION_DEFS: list[tuple[str, str, int, int, list[str]]] = [
    ("whisper",   "1. Kuiskattu salaliitto",   1,  9,  ["Dm", "Dm", "Eb", "Dm", "Dm", "Abdim", "A7", "Dm"]),
    ("circus",    "2. Sirkus-polkka",          9, 17,  ["Dm", "A7", "Dm", "Eb", "Gm", "Dm", "A7", "Dm"]),
    ("opera",     "3. Oopperadiiva",          17, 25,  ["Dm", "Bb", "Gm", "A7", "Dm", "Eb", "Abdim", "A7"]),
    ("panic",     "4. Paniikkipuhe",          25, 33,  ["Dm", "Eb", "Dm", "Abdim", "Gm", "Eb", "A7", "A7"]),
    ("doom",      "5. Doom-baritoni",         33, 41,  ["Dm", "Dm", "Eb", "Eb", "Gm", "Abdim", "A7", "Dm"]),
    ("glitchpop", "6. Sekopäinen hyppypop",   41, 49,  ["F", "C", "Dm", "Bb", "Gm", "E7", "A7", "Abdim"]),
    ("punkchaos", "7. Kaaos-punk-finaali",    49, 57,  ["Dm", "Eb", "Gm", "A7", "Dm", "Eb", "Abdim", "A7"]),
    ("deadpan",   "8. Hiljaisuus + toteama",  57, 65,  ["Dm", "Dm", "Dm", "Dm", "Dm", "Dm", "A7", "Dm"]),
]

BAR_CHORDS: list[str] = []
for _sid, _sname, _sb, _eb, chs in SECTION_DEFS:
    BAR_CHORDS.extend(chs)
assert len(BAR_CHORDS) == TOTAL_BARS


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bt(bar: int, beat0: float) -> int:
    return int(round((bar - 1) * BAR_TICKS + beat0 * PPQ))


# 8 radically different vocal personas — EVERY section says ONLY "Auto on punainen" in its own unhinged way!
VOCAL_SECTIONS: list[dict[str, Any]] = [
    {
        "key": "s1_whisper",
        "start_bar": 1,
        "end_bar": 9,
        "spoken": True,
        "lora_scale": 0.64,
        "cfg": 2.4,
        "seed": 8101,
        "caption": (
            "solo intimate eerie whispered dry male spoken word voice in finnish, conspiratorial creepy quiet human speech, "
            "clear crisp native finnish pronunciation, dry studio vocal only, no singing, no instruments"
        ),
        "lyrics": "[Spoken Word]\nAuto on punainen.\nAuto on punainen.",
        "notes": [
            # Smooth spoken phrases with creepy pauses (bars 2..4 and 5..7)
            (4.5, 2.2, 48, 72), (6.8, 3.0, 46, 70),
            (16.0, 2.0, 49, 76), (18.2, 3.2, 45, 74),
        ],
    },
    {
        "key": "s2_circus",
        "start_bar": 9,
        "end_bar": 17,
        "spoken": False,
        "lora_scale": 0.80,
        "cfg": 2.6,
        "seed": 8202,
        "caption": (
            "solo overly cheerful manic theatrical male tenor singing voice in finnish, bouncy playful unhinged circus cabaret energy, "
            "clear crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
        ),
        "lyrics": "[Verse]\nAuto on punainen!\nAuto on punainen!\nAuto on punainen!",
        "notes": [
            # Phrase 1 (bars 9..10): Au-to on pu-nai-nen!
            (0.0, 0.85, 62, 108), (0.9, 0.85, 65, 110), (1.8, 0.70, 69, 108),
            (2.6, 0.85, 67, 110), (3.5, 0.90, 65, 112), (4.5, 1.40, 62, 106),
            # Phrase 2 (bars 11..12): higher manic jump!
            (8.0, 0.85, 65, 112), (8.9, 0.85, 69, 114), (9.8, 0.70, 72, 114),
            (10.6, 0.85, 70, 112), (11.5, 0.90, 69, 114), (12.5, 1.40, 64, 108),
            # Phrase 3 (bars 13..15): descending circus flourish!
            (16.0, 0.90, 69, 116), (17.0, 0.90, 70, 118), (18.0, 0.80, 69, 114),
            (19.0, 0.90, 67, 112), (20.0, 1.00, 64, 114), (21.1, 2.40, 62, 116),
        ],
    },
    {
        "key": "s3_opera",
        "start_bar": 17,
        "end_bar": 25,
        "spoken": False,
        "lora_scale": 0.78,
        "cfg": 2.6,
        "seed": 8303,
        "caption": (
            "solo dramatic theatrical operatic female soprano singing voice in finnish, soaring classical vibrato, intense tragic opera diva, "
            "clear crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
        ),
        "lyrics": "[Chorus]\nAuto on punainen!\nAuto on punainen!",
        "notes": [
            # Sweeping tragic operatic phrase 1 (bars 17..20)
            (0.5, 2.2, 69, 110), (2.7, 1.8, 74, 116), (4.5, 1.5, 72, 112),
            (6.0, 2.0, 77, 120), (8.0, 2.2, 76, 118), (10.2, 3.0, 73, 114),
            # Soaring operatic climax phrase 2 (bars 21..24)
            (16.0, 2.0, 74, 116), (18.0, 2.0, 79, 122), (20.0, 1.6, 77, 118),
            (21.6, 2.4, 81, 125), (24.0, 2.4, 79, 120), (26.4, 4.2, 76, 118),
        ],
    },
    {
        "key": "s4_panic",
        "start_bar": 25,
        "end_bar": 33,
        "spoken": True,
        "lora_scale": 0.68,
        "cfg": 2.4,
        "seed": 8404,
        "caption": (
            "solo frantic panicked fast nervous male spoken word voice in finnish, manic rapid stressed escalating human speech, "
            "clear crisp native finnish pronunciation, dry studio vocal only, no singing, no instruments"
        ),
        "lyrics": "[Spoken Word]\nAuto on punainen! Auto on punainen!\nAuto on punainen! Auto on punainen!",
        "notes": [
            # Escalating pitch & intensity across 4 frantic bursts
            (0.5, 2.6, 53, 98), (3.4, 2.6, 56, 104),
            (8.0, 2.6, 58, 110), (11.0, 2.6, 61, 116),
            (16.0, 2.4, 62, 118), (18.8, 2.4, 65, 122),
            (24.0, 2.4, 67, 124), (26.8, 3.2, 69, 126),
        ],
    },
    {
        "key": "s5_doom",
        "start_bar": 33,
        "end_bar": 41,
        "spoken": False,
        "lora_scale": 0.80,
        "cfg": 2.6,
        "seed": 8505,
        "caption": (
            "solo deep dark apocalyptic gravelly baritone male singing voice in finnish, slow heavy theatrical doom metal vocal power, "
            "clear crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
        ),
        "lyrics": "[Bridge]\nAuto on punainen.\nAuto on punainen!",
        "notes": [
            # Slow crushing heavy doom phrase 1 (bars 33..36)
            (0.0, 2.6, 50, 116), (2.7, 2.0, 50, 114), (4.8, 1.8, 51, 116),
            (6.8, 2.2, 53, 118), (9.1, 2.4, 51, 116), (11.6, 3.2, 45, 114),
            # Doom phrase 2 (bars 37..40)
            (16.0, 2.4, 55, 120), (18.5, 2.0, 56, 120), (20.6, 1.8, 55, 118),
            (22.6, 2.2, 53, 120), (24.9, 2.4, 52, 122), (27.4, 3.8, 50, 124),
        ],
    },
    {
        "key": "s6_glitchpop",
        "start_bar": 41,
        "end_bar": 49,
        "spoken": False,
        "lora_scale": 0.78,
        "cfg": 2.6,
        "seed": 8606,
        "caption": (
            "solo eccentric hyperactive quirky playful female pop singing voice in finnish, bright manic staccato leaps and giggling theatrical energy, "
            "clear crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
        ),
        "lyrics": "[Verse]\nAuto! Auto! Auto on punainen!\nAuto on punainen!",
        "notes": [
            # Bouncy crazy octave-leaping pop!
            (0.0, 0.75, 65, 112), (0.85, 0.75, 77, 118),
            (2.0, 0.75, 67, 112), (2.85, 0.75, 79, 118),
            (4.5, 0.80, 69, 114), (5.4, 0.80, 72, 116), (6.3, 0.70, 74, 116),
            (7.1, 0.85, 77, 120), (8.0, 0.90, 74, 116), (9.0, 1.60, 70, 112),
            # Second wacky burst (bars 45..48)
            (16.0, 0.90, 67, 114), (17.0, 0.90, 79, 120), (18.0, 0.80, 76, 116),
            (19.0, 0.90, 74, 116), (20.0, 1.10, 71, 118), (21.2, 2.60, 76, 122),
        ],
    },
    {
        "key": "s7_punkchaos",
        "start_bar": 49,
        "end_bar": 57,
        "spoken": False,
        "lora_scale": 0.80,
        "cfg": 2.6,
        "seed": 8707,
        "caption": (
            "solo wild shouting energetic manic punk rock male singing voice in finnish, intense unhinged high energy rebellious delivery, "
            "clear crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
        ),
        "lyrics": "[Chorus]\nAuto on punainen!\nAuto on punainen!\nAuto on punainen!",
        "notes": [
            # Full manic screaming punk climax!
            (0.0, 0.80, 62, 124), (0.85, 0.80, 65, 125), (1.70, 0.70, 67, 124),
            (2.50, 0.85, 69, 126), (3.40, 0.90, 67, 125), (4.40, 1.40, 62, 124),
            (8.0, 0.80, 65, 125), (8.85, 0.80, 67, 126), (9.70, 0.70, 70, 126),
            (10.50, 0.85, 72, 127), (11.40, 0.90, 69, 126), (12.40, 1.40, 67, 125),
            (16.0, 0.90, 69, 127), (17.0, 0.90, 70, 127), (18.0, 0.85, 72, 127),
            (19.0, 1.00, 74, 127), (20.1, 1.20, 73, 127), (21.4, 3.20, 74, 127),
        ],
    },
    {
        "key": "s8_deadpan",
        "start_bar": 57,
        "end_bar": 65,
        "spoken": True,
        "lora_scale": 0.62,
        "cfg": 2.3,
        "seed": 8808,
        "caption": (
            "solo completely dry bored deadpan calm male spoken word voice in finnish, flat casual matter-of-fact conversational human speech, "
            "clear crisp native finnish pronunciation, dry studio vocal only, no singing, no instruments"
        ),
        "lyrics": "[Spoken Word]\nAuto on punainen.",
        "notes": [
            # Long awkward silence (bars 57..59), then one completely flat calm statement!
            (12.0, 2.2, 48, 86), (14.3, 2.8, 45, 82),
        ],
    },
]


def _synth_chaotic_drums(total_samples: int) -> np.ndarray:
    """Custom unhinged multi-genre percussion (ticking clock -> circus polka -> glitch punk -> doom -> dead stop + clown honk)."""
    rng = np.random.default_rng(12842)
    out = np.zeros((total_samples, 2), dtype=np.float32)
    sec_per_beat = 60.0 / BPM

    def add_hit(beat_abs: float, sig: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
        i0 = int(round(beat_abs * sec_per_beat * SR))
        if i0 < 0 or i0 >= total_samples:
            return
        i1 = min(total_samples, i0 + len(sig))
        seg = sig[: i1 - i0] * gain
        l_g = math.cos((pan + 1.0) * math.pi * 0.25)
        r_g = math.sin((pan + 1.0) * math.pi * 0.25)
        out[i0:i1, 0] += seg * l_g
        out[i0:i1, 1] += seg * r_g

    # Pre-synthesized crisp percussion primitives
    def make_kick(dur: float = 0.20, f_start: float = 160.0, f_end: float = 42.0) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        freq = f_end + (f_start - f_end) * np.exp(-t * 28.0)
        ph = 2.0 * math.pi * np.cumsum(freq) / SR
        return (np.sin(ph) * np.exp(-t * 14.0) * 0.95).astype(np.float32)

    def make_snare(dur: float = 0.16, tone: float = 195.0) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        nz = rng.standard_normal(len(t))
        body = np.sin(2.0 * math.pi * tone * t) * np.exp(-t * 26.0) * 0.45
        snap = nz * np.exp(-t * 20.0) * 0.65
        return (body + snap).astype(np.float32)

    def make_hat(dur: float = 0.055) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        nz = rng.standard_normal(len(t))
        hp = np.diff(nz, prepend=0.0)
        return (hp * np.exp(-t * 65.0) * 0.35).astype(np.float32)

    def make_woodblock(freq: float = 880.0, dur: float = 0.06) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        return ((np.sin(2.0 * math.pi * freq * t) + 0.35 * np.sin(2.0 * math.pi * freq * 2.4 * t)) * np.exp(-t * 60.0) * 0.55).astype(np.float32)

    def make_crash(dur: float = 0.75) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        nz = rng.standard_normal(len(t))
        hp = np.diff(nz, prepend=0.0)
        return (hp * np.exp(-t * 4.5) * 0.38).astype(np.float32)

    def make_honk(dur: float = 0.32) -> np.ndarray:
        t = np.arange(int(dur * SR), dtype=np.float64) / SR
        f = 340.0 + 35.0 * np.sin(2.0 * math.pi * 18.0 * t)
        ph = 2.0 * math.pi * np.cumsum(f) / SR
        s = np.tanh(2.5 * (np.sin(ph) + 0.7 * np.sin(2 * ph) + 0.5 * np.sin(3 * ph)))
        env = np.minimum(1.0, t / 0.02) * np.exp(-t * 6.0)
        return (s * env * 0.42).astype(np.float32)

    kick = make_kick()
    doom_kick = make_kick(dur=0.34, f_start=135.0, f_end=34.0)
    snare = make_snare()
    hat = make_hat()
    wb_hi = make_woodblock(940.0)
    wb_lo = make_woodblock(680.0)
    crash = make_crash()
    honk = make_honk()

    for bar in range(1, TOTAL_BARS + 1):
        b0 = (bar - 1) * 4.0
        if 1 <= bar <= 8:
            # 1. Creepy ticking clock woodblocks + occasional weird sub-thump
            add_hit(b0 + 0.0, wb_hi, 0.45, -0.25)
            add_hit(b0 + 1.0, wb_lo, 0.35, 0.25)
            add_hit(b0 + 2.0, wb_hi, 0.42, -0.25)
            add_hit(b0 + 3.0, wb_lo, 0.35, 0.25)
            if bar in (4, 8):
                add_hit(b0 + 3.5, snare, 0.55, 0.0)
                add_hit(b0 + 3.75, snare, 0.72, 0.0)
        elif 9 <= bar <= 16:
            # 2. Manic circus-polka oom-pah!
            if bar == 9:
                add_hit(b0, crash, 0.65, 0.0)
            for bt in (0.0, 2.0):
                add_hit(b0 + bt, kick, 0.82)
            for bt in (1.0, 3.0):
                add_hit(b0 + bt, snare, 0.72, 0.1)
            for sub in np.arange(0.0, 4.0, 0.5):
                add_hit(b0 + float(sub), hat, 0.38 if (sub % 1.0 == 0.5) else 0.24, -0.2)
            if bar == 16:
                for sub in (3.0, 3.25, 3.5, 3.75):
                    add_hit(b0 + sub, snare, 0.68)
        elif 17 <= bar <= 24:
            # 3. Dramatic opera timpani-like sparse pulses
            if bar == 17:
                add_hit(b0, crash, 0.55, 0.0)
            add_hit(b0 + 0.0, doom_kick, 0.65)
            if bar % 2 == 0:
                add_hit(b0 + 2.0, doom_kick, 0.50)
                add_hit(b0 + 3.5, wb_hi, 0.28, 0.35)
        elif 25 <= bar <= 32:
            # 4. Glitchy frantic double-time panic breakbeat!
            if bar == 25:
                add_hit(b0, crash, 0.70)
            for bt in (0.0, 0.75, 1.5, 2.25, 3.0):
                add_hit(b0 + bt, kick, 0.78)
            for bt in (1.0, 2.5, 3.5, 3.75):
                add_hit(b0 + bt, snare, 0.72, -0.15 if bt > 3 else 0.15)
            for sub in np.arange(0.0, 4.0, 0.25):
                if (int(sub * 4) + bar) % 3 != 0:
                    add_hit(b0 + float(sub), hat, 0.32, 0.28)
        elif 33 <= bar <= 40:
            # 5. Half-time crushing doom metal!
            if bar in (33, 37):
                add_hit(b0, crash, 0.85)
            add_hit(b0 + 0.0, doom_kick, 0.98)
            add_hit(b0 + 1.5, doom_kick, 0.75)
            add_hit(b0 + 2.0, snare, 0.92)
            for bt in (0.0, 1.0, 2.0, 3.0):
                add_hit(b0 + bt, hat, 0.40, 0.20)
        elif 41 <= bar <= 48:
            # 6. Eccentric glitchy bouncy synthpop + woodblock fills!
            for bt in (0.0, 1.25, 2.0, 3.5):
                add_hit(b0 + bt, kick, 0.74)
            for bt in (1.0, 3.0):
                add_hit(b0 + bt, snare, 0.66)
            add_hit(b0 + 0.5, wb_hi, 0.45, -0.35)
            add_hit(b0 + 2.5, wb_lo, 0.45, 0.35)
            if bar % 2 == 0:
                add_hit(b0 + 3.75, wb_hi, 0.55, 0.40)
        elif 49 <= bar <= 56:
            # 7. FULL UNHINGED PUNK-CIRCUS CHAOS CLIMAX!
            if bar in (49, 53):
                add_hit(b0, crash, 0.92)
            for bt in (0.0, 0.5, 1.5, 2.0, 2.5, 3.25):
                add_hit(b0 + bt, kick, 0.88)
            for bt in (1.0, 2.0, 3.0, 3.5, 3.75):
                add_hit(b0 + bt, snare, 0.82)
            for sub in np.arange(0.0, 4.0, 0.25):
                add_hit(b0 + float(sub), hat, 0.36, -0.25 if int(sub * 4) % 2 else 0.25)
        else:
            # 8. Dead silent awkward ending (bars 57..64): lonely tick + final clown honk & rimshot!
            if bar == 57:
                add_hit(b0 + 0.0, crash, 0.65)
            if bar in (58, 59, 60, 61):
                add_hit(b0 + 0.0, wb_lo, 0.30, 0.2)
            if bar == 64:
                add_hit(b0 + 1.5, honk, 0.85, 0.0)
                add_hit(b0 + 2.5, snare, 0.70, 0.0)
                add_hit(b0 + 2.8, crash, 0.55, 0.0)

    return np.clip(out, -0.95, 0.95).astype(np.float32)


def build_score() -> dict[str, list[NoteEvent]]:
    """Build chaotic multi-genre MIDI score for all tracks."""
    tracks: dict[str, list[NoteEvent]] = {
        "bass": [],
        "brass_circus": [],
        "keys_chaos": [],
        "gtr_punk": [],
        "vocals": [],
    }
    nid = 0

    def add_n(tid: str, bar: int, beat0: float, dur_b: float, pitch: int, vel: int = 96) -> None:
        nonlocal nid
        nid += 1
        tracks[tid].append(
            NoteEvent(
                id=f"{tid}_{nid:04d}",
                start_tick=_bt(bar, beat0),
                duration_ticks=max(60, int(round(dur_b * PPQ))),
                pitch=int(pitch),
                velocity=int(vel),
            )
        )

    for bar in range(1, TOTAL_BARS + 1):
        sym = BAR_CHORDS[bar - 1]
        root, voicing = CHORDS[sym]
        if 1 <= bar <= 8:
            # 1. Whisper: eerie sparse bass drone + creepy high music-box dissonant pings
            if bar % 2 == 1:
                add_n("bass", bar, 0.0, 3.5, root, 76)
            add_n("keys_chaos", bar, 1.5, 0.4, voicing[-1] + (1 if bar == 6 else 0), 68)
            add_n("keys_chaos", bar, 3.0, 0.5, voicing[1], 62)
        elif 9 <= bar <= 16:
            # 2. Circus polka: bouncy tuba/bass + offbeat brass stabs + frantic circus organ arps
            add_n("bass", bar, 0.0, 0.65, root, 108)
            add_n("bass", bar, 2.0, 0.65, root + 7, 104)
            for bt in (1.0, 3.0):
                for p in voicing[:3]:
                    add_n("brass_circus", bar, bt, 0.45, p, 106)
            for k, bt in enumerate((0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)):
                add_n("keys_chaos", bar, bt, 0.35, voicing[k % len(voicing)] + (12 if k % 4 == 3 else 0), 92)
        elif 17 <= bar <= 24:
            # 3. Opera diva: lush dramatic low bass + sweeping brass/organ chords
            add_n("bass", bar, 0.0, 3.8, root, 96)
            for p in voicing:
                add_n("keys_chaos", bar, 0.0, 3.8, p, 88)
            if bar in (19, 20, 23, 24):
                add_n("brass_circus", bar, 0.0, 3.6, voicing[2], 98)
        elif 25 <= bar <= 32:
            # 4. Panic speech: racing 8th-note acid bass + staccato nervous guitar & keys jabs
            for k in range(8):
                add_n("bass", bar, k * 0.5, 0.32, root + (12 if k % 2 == 1 else 0) + (1 if k == 7 else 0), 110)
            for bt in (0.5, 1.75, 3.0):
                for p in voicing[:2]:
                    add_n("gtr_punk", bar, bt, 0.25, p - 12, 108)
            add_n("keys_chaos", bar, 1.0, 0.25, voicing[-1] + 12, 98)
            add_n("keys_chaos", bar, 2.5, 0.25, voicing[-1] + 11, 100)
        elif 33 <= bar <= 40:
            # 5. Doom baritone: crushing heavy sustained guitar power chords + deep bass + ominous brass
            add_n("bass", bar, 0.0, 3.8, root - 12 if root >= 43 else root, 118)
            for p in (root + 12, root + 19, root + 24):
                add_n("gtr_punk", bar, 0.0, 3.7, p, 122)
            if bar % 2 == 1:
                add_n("brass_circus", bar, 0.0, 3.5, root + 24, 108)
        elif 41 <= bar <= 48:
            # 6. Glitch pop: bouncy octave synth bass + crazy cascading toy-piano arps + playful horn pops
            for k, bt in enumerate((0.0, 0.75, 1.5, 2.0, 3.0)):
                add_n("bass", bar, bt, 0.40, root + (12 if k % 2 == 1 else 0), 104)
            for k in range(8):
                p = voicing[(k * 2) % len(voicing)] + (12 if k >= 4 else 0)
                add_n("keys_chaos", bar, k * 0.5, 0.28, p, 102)
            add_n("brass_circus", bar, 1.5, 0.35, voicing[-1], 102)
            add_n("brass_circus", bar, 3.5, 0.35, voicing[2] + 1, 106)
        elif 49 <= bar <= 56:
            # 7. FULL PUNK-CIRCUS CHAOS CLIMAX: everything cranked to 11!
            for k in range(8):
                add_n("bass", bar, k * 0.5, 0.38, root + (7 if k % 4 == 2 else 0), 120)
            for bt in (0.0, 0.5, 1.5, 2.0, 3.0, 3.5):
                for p in (root + 12, root + 19):
                    add_n("gtr_punk", bar, bt, 0.35, p, 124)
            for bt in (0.0, 1.0, 2.0, 3.0):
                add_n("brass_circus", bar, bt, 0.55, voicing[int(bt) % len(voicing)] + 12, 118)
            for k in range(8):
                add_n("keys_chaos", bar, k * 0.5, 0.30, voicing[k % len(voicing)] + (12 if k % 2 else 0), 108)
        else:
            # 8. Dead silent awkward stop (bars 57..64): one short slam on bar 57, then silent except tiny chord at bar 63-64!
            if bar == 57:
                add_n("bass", bar, 0.0, 0.4, root, 118)
                add_n("gtr_punk", bar, 0.0, 0.4, root + 12, 120)
            elif bar == 64:
                for p in voicing:
                    add_n("keys_chaos", bar, 2.5, 1.2, p, 86)

    # Vocal symbolic notes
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
    xl_lora = REPO_ROOT / "loras" / "stage4_fi_xl"
    acestep_root = str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5")

    project_name = "auto_on_punainen_v1"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Auto on punainen (Chaotic 8-Persona)", bpm=BPM, key="Dm")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("drums",        "Chaotic Multi-Genre Drums",     "drums",      -1.5,  0.00, "chaotic circus polka glitch punk drums"),
        ("bass",         "Unhinged Acid/Fuzz Bass",       "bass",       -1.0,  0.00,
         "solo punchy rubbery distorted analog acid synth bass and electric fuzz bass, quirky manic playful tone, clean studio recording, single instrument only"),
        ("brass_circus", "Manic Balkan Circus Brass",     "brass",      -2.8,  0.22,
         "solo punchy theatrical manic balkan circus trumpet and horn stabs, quirky energetic brass tone, clean studio recording, single instrument only"),
        ("keys_chaos",   "Crazy Circus Organ & Toy Piano","keys",       -3.2, -0.22,
         "solo quirky eccentric vintage circus organ and bright toy piano arpeggios, slightly unhinged theatrical cabaret tone, clean studio recording, single instrument only"),
        ("gtr_punk",     "Chaotic Punk/Doom Guitar",      "guitar",     -2.6,  0.12,
         "solo heavy crunchy distorted electric guitar punk power chords and jagged stabs, raw energetic rock tone, clean studio recording, single instrument only"),
        ("vocals",       "Auto on punainen (8 Personas)", "lead_vocal",  2.0,  0.00,
         "solo expressive theatrical voice in finnish, crisp native finnish articulation, dry studio vocal only, no instruments"),
    ]
    for tid, tname, role, gain_db, pan, prompt in track_specs:
        proj.add_track(tid, tname, role=role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=gain_db, pan=pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=prompt)

    score = build_score()
    for tid, notes in score.items():
        proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes)
    voc_lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_SECTIONS]
    proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=score["vocals"], lyrics=voc_lyrs)

    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {tid: np.zeros((total_samples, 2), dtype=np.float32) for tid, *_ in track_specs}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-auto-punainen-"))
    metrics_report: dict[str, Any] = {}

    def attach_clip(
        track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int | None, prov: Provenance
    ) -> str:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        tid_tk = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        cid = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[tid_tk] = Take(
            id=tid_tk, artifact_sha256=sha, artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params, seed=seed, metrics=compute_metrics(audio, SR), provenance=prov,
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=cid, start_bar=start_bar, end_bar=end_bar, active_take_id=tid_tk, takes=[tid_tk])
        )
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(audio))
        stems_full[track_id][s0:s1] = audio[: s1 - s0]
        return tid_tk

    def make_guide(tid: str, sb: int, eb: int, *, att_ms: float = 5.0, rel_ms: float = 10.0) -> tuple[np.ndarray, int, float, list[NoteEvent]]:
        s0 = grid.bar_to_tick(sb)
        s1 = grid.bar_to_tick(eb)
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in score[tid] if (n.start_tick + n.duration_ticks) > s0 and n.start_tick < s1]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0)
        return render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=att_ms, release_ms=rel_ms), n_samp, dur, sec_notes

    # 1. Chaotic Multi-Genre Drums
    attach_clip(
        "drums", 1, TOTAL_BARS + 1, _synth_chaotic_drums(total_samples), {"mode": "chaotic_8_section_drums"}, 12842,
        Provenance(operation="render_region", producer="builtin_synth", params={"bpm": BPM}, seed=12842, created_at=_utc_now()),
    )

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"

    # 2. STAGE A: 2B Turbo Instruments (~1.5 min total on Intel Arc XPU!)
    print(f"\n=== STAGE A: Auto on punainen — 2B Turbo Instruments ({device}) ===", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=acestep_root, config_path="acestep-v15-turbo", device=device, use_flash_attention=False, compile_model=False)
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

    # Render each instrument in two clean 32-bar (60s) halves with timbre anchor continuity!
    inst_rms = {"bass": 0.165, "brass_circus": 0.130, "keys_chaos": 0.125, "gtr_punk": 0.140}
    for idx, tid in enumerate(("bass", "brass_circus", "keys_chaos", "gtr_punk"), start=1):
        cap = proj.data.get_track(tid).identity.prompt or ""
        g1, n1, d1, notes1 = make_guide(tid, 1, 33)
        a1, dt1 = run_gen(f"{tid}_h1", g1, 0.0, d1, cap, steps=8, cfg_scale=1.0, use_adg=False, seed=4100 + idx * 31)
        ch1 = measure_chroma_fidelity(g1, a1, SR)
        a1 = _norm_rms(_soft_gate(a1, notes1, grid, 1, release_sec=0.55), inst_rms[tid]) if notes1 else np.zeros((n1, 2), dtype=np.float32)
        tk1 = attach_clip(
            tid, 1, 33, a1, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 4100 + idx * 31,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[1, 33])],
                       params={"steps": 8, "caption": cap}, seed=4100 + idx * 31, created_at=_utc_now()),
        )
        # Find an energetic 6s slice in half 1 as timbre anchor for half 2
        anc_wav: Path | None = None
        if notes1 and float(np.sqrt(np.mean(a1.astype(np.float64) ** 2))) > 0.01:
            # Pick loudest 6s block
            best_s, best_r = 0, 0.0
            win_n = 6 * SR
            for st in range(0, max(1, len(a1) - win_n), 2 * SR):
                r = float(np.sqrt(np.mean(a1[st : st + win_n].astype(np.float64) ** 2)))
                if r > best_r:
                    best_r, best_s = r, st
            anc_wav = tmpdir / f"anc_{tid}.wav"
            sf.write(anc_wav, a1[best_s : min(len(a1), best_s + win_n)], SR, subtype="PCM_24")

        g2, n2, d2, notes2 = make_guide(tid, 33, 65)
        a2, dt2 = run_gen(f"{tid}_h2", g2, 0.0, d2, cap, ref_wav=anc_wav, steps=8, cfg_scale=1.0, use_adg=False, seed=4200 + idx * 31)
        ch2 = measure_chroma_fidelity(g2, a2, SR)
        a2 = _norm_rms(_soft_gate(a2, notes2, grid, 33, release_sec=0.55), inst_rms[tid]) if notes2 else np.zeros((n2, 2), dtype=np.float32)
        attach_clip(
            tid, 33, 65, a2, {"config_path": "acestep-v15-turbo", "steps": 8, "caption": cap}, 4200 + idx * 31,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-turbo", lora=str(turbo_lora),
                       inputs=[ProvenanceInput(kind="take", ref=tk1, role="timbre_anchor", range_bars=[1, 33]),
                               ProvenanceInput(kind="symbolic", ref=f"{tid}:symbolic", role="symbolic_guide", range_bars=[33, 65])],
                       params={"steps": 8, "caption": cap}, seed=4200 + idx * 31, created_at=_utc_now()),
        )
        print(f"  [2B Turbo {tid:12s}] h1={dt1}s (ch={ch1['chroma_cosine']:.3f}) | h2={dt2}s (ch={ch2['chroma_cosine']:.3f})", flush=True)
        metrics_report[tid] = {"h1_sec": dt1, "h1_chroma": round(ch1["chroma_cosine"], 3), "h2_sec": dt2, "h2_chroma": round(ch2["chroma_cosine"], 3)}

    del dit
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()
    gc.collect()

    # 3. STAGE B: 4B XL (`stage4_fi_xl`) — 8 Totally Different Unhinged Finnish Vocal Personas!
    print(f"\n=== STAGE B: Auto on punainen — 8 Unhinged 4B XL Vocal Personas ({device}) ===", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(project_root=acestep_root, config_path="acestep-v15-xl-base", device=device, use_flash_attention=False, compile_model=False)
    if not ok:
        raise RuntimeError(msg)
    print(dit.load_lora(str(xl_lora.resolve())), flush=True)

    for sec in VOCAL_SECTIONS:
        key = sec["key"]
        sb, eb = sec["start_bar"], sec["end_bar"]
        is_spoken = bool(sec["spoken"])
        l_scale = float(sec["lora_scale"])
        cfg_val = float(sec["cfg"])
        seed = int(sec["seed"])
        cap = str(sec["caption"])

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(l_scale)

        gv, nv, dv, v_notes = make_guide(
            "vocals", sb, eb,
            att_ms=14.0 if is_spoken else 8.0,
            rel_ms=20.0 if is_spoken else 14.0,
        )
        va, dtv = run_gen(
            f"voc_{key}", gv, 0.0, dv, cap,
            lyrics=sec["lyrics"], lang="fi",
            ref_wav=None,  # Deliberately NO shared anchor so each section morphs into a wild new persona!
            steps=28, cfg_scale=cfg_val, use_adg=True, seed=seed,
        )
        pf = measure_pitch_fidelity(gv, va, SR, fmin=70.0)
        va = _soft_gate(va, v_notes, grid, sb, release_sec=0.65 if is_spoken else 0.55)
        target_rms = 0.155 if key == "s1_whisper" else (0.195 if key == "s7_punkchaos" else 0.180)
        va = _norm_rms(va, target_rms)
        wet = 0.13 if key == "s3_opera" else (0.09 if key == "s5_doom" else (0.02 if is_spoken else 0.06))
        va = apply_subtle_vocal_room(va, SR, wet=wet)

        print(f"  [4B XL vocal | {key:14s} {sb:2d}..{eb:2d}] {dtv:4.1f}s oct_fold={pf['within_1_semitone_octave_folded']:.3f}", flush=True)
        attach_clip(
            "vocals", sb, eb, va,
            {"config_path": "acestep-v15-xl-base", "lora": "stage4_fi_xl", "steps": 28, "lora_scale": l_scale, "guidance_scale": cfg_val, "caption": cap, "lyrics": sec["lyrics"]},
            seed,
            Provenance(operation="render_region", producer="super_instrument", model="acestep-v15-xl-base", lora=str(xl_lora),
                       inputs=[ProvenanceInput(kind="symbolic", ref=f"vocals:{sb}-{eb}", role="persona_guide", range_bars=[sb, eb])],
                       params={"steps": 28, "lora_scale": l_scale, "guidance_scale": cfg_val, "vocal_language": "fi", "seed": seed},
                       seed=seed, created_at=_utc_now()),
        )
        metrics_report[f"voc_{key}"] = {"sec": dtv, "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3)}

    proj.save()

    # 4. Balanced Chaotic Master Mix (vocals clear & punchy on top of the madness!)
    mix = (
        0.74 * stems_full["drums"]
        + 0.80 * stems_full["bass"]
        + 0.56 * stems_full["brass_circus"]
        + 0.52 * stems_full["keys_chaos"]
        + 0.58 * stems_full["gtr_punk"]
        + 1.32 * stems_full["vocals"]
    )
    pk = float(np.max(np.abs(mix))) + 1e-9
    if pk > 0.88:
        mix = mix * (0.88 / pk)
    mix = np.tanh(mix * 1.04).astype(np.float32) * 0.95

    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    m_wav = bounces_dir / f"{project_name}_master.wav"
    m_flac = bounces_dir / f"{project_name}_master.flac"
    m_mp3 = bounces_dir / f"{project_name}_master.mp3"
    sf.write(m_wav, mix, SR, subtype="PCM_24")
    sf.write(m_flac, mix, SR)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m_wav), "-b:a", "320k", str(m_mp3)], check=False)

    summary = {
        "project": str(proj_dir),
        "master_wav": str(m_wav),
        "master_mp3": str(m_mp3) if m_mp3.is_file() else None,
        "duration_sec": round(total_samples / SR, 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": compute_metrics(mix, SR),
        "tracks": metrics_report,
    }
    (bounces_dir / "render_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUTO ON PUNAINEN v1 DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
