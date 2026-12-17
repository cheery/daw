"""Dataset discovery, disjoint timbre-reference pairing, and manifest generation for daw-instrument.

Stage 0 supports URMP (real solo classical stems + aligned `Notes_*.txt` / MIDI), plus a generic
paired `(wav, mid)` directory layout ready for Stage 1 (Slakh2100, GuitarSet, vocal datasets).
"""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from daw_core.store import read_audio_file

from . import SUPER_INSTRUMENT_INSTRUCTION
from .guide_synth import GuideNote, parse_midi_file, render_notes_to_guide

# Official URMP instrument codes -> human name + rich solo caption
URMP_INSTRUMENTS: dict[str, tuple[str, str]] = {
    "vn": ("violin", "solo expressive acoustic violin, bowed strings only, clean studio recording"),
    "va": ("viola", "solo warm acoustic viola, bowed strings only, clean studio recording"),
    "vc": ("cello", "solo rich resonant acoustic cello, bowed strings only, clean studio recording"),
    "db": ("double bass", "solo deep acoustic double bass, bowed upright bass only, clean studio recording"),
    "fl": ("flute", "solo expressive concert flute, airy woodwind tone only, clean studio recording"),
    "ob": ("oboe", "solo lyrical acoustic oboe, expressive reed woodwind only, clean studio recording"),
    "cl": ("clarinet", "solo warm wooden clarinet, smooth woodwind only, clean studio recording"),
    "bn": ("bassoon", "solo resonant acoustic bassoon, low woodwind only, clean studio recording"),
    "sax": ("saxophone", "solo expressive alto saxophone, warm reed brass tone only, clean studio recording"),
    "tpt": ("trumpet", "solo bright expressive brass trumpet, solo horn only, clean studio recording"),
    "hn": ("french horn", "solo warm noble french horn, mellow brass only, clean studio recording"),
    "tbn": ("trombone", "solo resonant tenor trombone, rich brass only, clean studio recording"),
    "tba": ("tuba", "solo deep warm brass tuba, low brass only, clean studio recording"),
}

_AUSEP_RE = re.compile(r"^AuSep_(\d+)_([a-zA-Z]+)_(.+)\.wav$", re.IGNORECASE)


@dataclass
class StemEntry:
    """Single clean solo instrument recording with aligned note annotations."""

    stem_id: str
    piece_id: str
    instrument_code: str
    instrument_name: str
    caption: str
    audio_path: str
    notes_path: str  # URMP Notes_*.txt or .mid
    duration_sec: float
    lyrics: str = "[Instrumental]"
    vocal_language: str = "unknown"


@dataclass
class TrainingPair:
    """One disentangled `(Input 1: timbre ref/caption, Input 2: guide notes) -> target solo audio` window."""

    pair_id: str
    split: str  # "train" | "val"
    piece_id: str
    instrument_code: str
    instrument_name: str
    target_audio_path: str
    target_start_sec: float
    target_end_sec: float
    notes_path: str
    # Input 1 (timbre / identity)
    modality: str  # "both" | "caption_only" | "ref_only"
    caption: str
    ref_audio_path: str | None
    ref_start_sec: float
    ref_end_sec: float
    # Input 2 / text
    instruction: str = SUPER_INSTRUMENT_INSTRUCTION
    lyrics: str = "[Instrumental]"
    vocal_language: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_urmp_notes_txt(path: Path | str) -> list[GuideNote]:
    """Parse URMP's per-musician `Notes_<idx>_<inst>_<piece>.txt` (`onset_sec  pitch_hz  duration_sec`)."""
    notes: list[GuideNote] = []
    for raw_line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw_line.strip().split()
        if len(parts) < 3:
            continue
        try:
            onset = float(parts[0])
            freq_hz = float(parts[1])
            dur = float(parts[2])
        except ValueError:
            continue
        if freq_hz <= 20.0 or dur <= 1e-3:
            continue
        midi_pitch = int(round(69.0 + 12.0 * math.log2(freq_hz / 440.0)))
        midi_pitch = max(0, min(127, midi_pitch))
        notes.append(GuideNote(start_sec=onset, end_sec=onset + dur, pitch=midi_pitch, velocity=0.8))
    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return notes


def load_notes_any(path: Path | str) -> list[GuideNote]:
    """Load GuideNotes from either a URMP `Notes_*.txt` file or a Standard MIDI `.mid`/`.midi` file."""
    p = Path(path)
    if p.suffix.lower() in {".mid", ".midi"}:
        return parse_midi_file(p)
    return parse_urmp_notes_txt(p)


def discover_urmp_stems(urmp_root: Path | str) -> list[StemEntry]:
    """Recursively scan an extracted URMP directory for `(AuSep_*.wav, Notes_*.txt)` solo stems."""
    root = Path(urmp_root)
    entries: list[StemEntry] = []

    for wav_path in sorted(root.rglob("AuSep_*.wav")):
        m = _AUSEP_RE.match(wav_path.name)
        if not m:
            continue
        idx_str, inst_raw, piece_tail = m.group(1), m.group(2).lower(), m.group(3)
        inst_name, caption = URMP_INSTRUMENTS.get(
            inst_raw,
            (inst_raw, f"solo expressive {inst_raw}, single instrument only, clean studio recording"),
        )
        # Prefer per-musician aligned Notes_*.txt; fall back to score MIDI if missing
        notes_txt = wav_path.parent / f"Notes_{idx_str}_{m.group(2)}_{piece_tail}.txt"
        if not notes_txt.is_file():
            # Case-insensitive fallback scan in piece folder
            cands = list(wav_path.parent.glob(f"Notes_{idx_str}_*.txt"))
            notes_txt = cands[0] if cands else None  # type: ignore[assignment]
        if notes_txt is None or not notes_txt.is_file():
            mid_cands = list(wav_path.parent.glob("*.mid")) + list(wav_path.parent.glob("*.midi"))
            if not mid_cands:
                continue
            notes_path = mid_cands[0]
        else:
            notes_path = notes_txt

        # Quick duration read via soundfile/stdlib
        audio, sr = read_audio_file(wav_path, target_sr=48000)
        dur = float(len(audio)) / float(max(1, sr))
        if dur < 4.0:
            continue

        piece_id = wav_path.parent.name
        stem_id = f"{piece_id}__{idx_str}_{inst_raw}"
        entries.append(
            StemEntry(
                stem_id=stem_id,
                piece_id=piece_id,
                instrument_code=inst_raw,
                instrument_name=inst_name,
                caption=caption,
                audio_path=str(wav_path.resolve()),
                notes_path=str(notes_path.resolve()),
                duration_sec=dur,
            )
        )
    return entries


def _active_windows_for_stem(
    stem: StemEntry,
    *,
    window_sec: float = 16.0,
    hop_sec: float = 8.0,
    min_rms: float = 0.008,
    min_notes: int = 4,
    sample_rate: int = 48000,
) -> list[tuple[float, float]]:
    """Return `[start_sec, end_sec)` windows that have audible audio and enough note activity."""
    audio, sr = read_audio_file(stem.audio_path, target_sr=sample_rate)
    notes = load_notes_any(stem.notes_path)
    dur = float(len(audio)) / float(sr)
    if dur < window_sec:
        eff_win = max(4.0, dur)
        starts = [0.0]
    else:
        eff_win = window_sec
        starts = []
        t = 0.0
        while t + eff_win <= dur + 1e-6:
            starts.append(t)
            t += hop_sec
        if not starts or (dur - (starts[-1] + eff_win)) > 2.0:
            starts.append(max(0.0, dur - eff_win))

    good: list[tuple[float, float]] = []
    for s0 in starts:
        s1 = min(dur, s0 + eff_win)
        i0 = int(round(s0 * sr))
        i1 = int(round(s1 * sr))
        seg = audio[i0:i1]
        if len(seg) < sr * 2:
            continue
        rms = float(np.sqrt(np.mean(seg * seg)))
        if rms < min_rms:
            continue
        n_in = sum(1 for n in notes if n.end_sec > s0 and n.start_sec < s1)
        if n_in < min_notes:
            continue
        good.append((round(s0, 3), round(s1, 3)))
    return good


def build_disjoint_pairs(
    stems: list[StemEntry],
    *,
    window_sec: float = 16.0,
    hop_sec: float = 8.0,
    ref_sec: float = 8.0,
    min_same_stem_gap_sec: float = 8.0,
    val_fraction: float = 0.12,
    seed: int = 42,
    min_rms: float = 0.008,
    min_notes: int = 4,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Build strictly disjoint `(Input 1: timbre ref, Input 2: guide notes) -> solo stem` train/val pairs."""
    rng = random.Random(seed)
    piece_ids = sorted({s.piece_id for s in stems})
    rng.shuffle(piece_ids)
    n_val_pieces = max(1, int(round(len(piece_ids) * val_fraction))) if len(piece_ids) > 1 else 0
    val_pieces = set(piece_ids[:n_val_pieces])

    # Collect active windows per stem
    windows_by_stem: dict[str, list[tuple[float, float]]] = {}
    stems_by_split_inst: dict[tuple[str, str], list[StemEntry]] = {}
    for s in stems:
        wins = _active_windows_for_stem(
            s,
            window_sec=window_sec,
            hop_sec=hop_sec,
            min_rms=min_rms,
            min_notes=min_notes,
        )
        if not wins:
            continue
        windows_by_stem[s.stem_id] = wins
        split = "val" if s.piece_id in val_pieces else "train"
        stems_by_split_inst.setdefault((split, s.instrument_code), []).append(s)

    train_pairs: list[TrainingPair] = []
    val_pairs: list[TrainingPair] = []

    def pick_disjoint_ref(stem: StemEntry, split: str, t0: float, t1: float) -> tuple[str | None, float, float]:
        # 1. Best case: pick an active window from a DIFFERENT piece of the same instrument in the same split
        same_inst = stems_by_split_inst.get((split, stem.instrument_code), [])
        other_piece_stems = [o for o in same_inst if o.piece_id != stem.piece_id and o.stem_id in windows_by_stem]
        if other_piece_stems:
            ref_stem = rng.choice(other_piece_stems)
            r0, r1 = rng.choice(windows_by_stem[ref_stem.stem_id])
            return ref_stem.audio_path, r0, min(r1, r0 + ref_sec)

        # 2. Fallback: pick a non-overlapping, sufficiently distant slice from the SAME stem
        own_wins = windows_by_stem.get(stem.stem_id, [])
        distant = [
            (r0, r1)
            for (r0, r1) in own_wins
            if (r1 + min_same_stem_gap_sec <= t0) or (r0 >= t1 + min_same_stem_gap_sec)
        ]
        if not distant:
            distant = [(r0, r1) for (r0, r1) in own_wins if (r1 <= t0) or (r0 >= t1)]
        if distant:
            r0, r1 = rng.choice(distant)
            return stem.audio_path, r0, min(r1, r0 + ref_sec)
        return None, 0.0, 0.0

    pair_counter = 0
    for s in stems:
        wins = windows_by_stem.get(s.stem_id)
        if not wins:
            continue
        split = "val" if s.piece_id in val_pieces else "train"
        for w_idx, (t0, t1) in enumerate(wins):
            pair_counter += 1
            ref_path, r0, r1 = pick_disjoint_ref(s, split, t0, t1)

            # 40% both, 30% caption_only, 30% ref_only (in val, keep "both" for clean evaluation)
            if split == "val":
                modality = "both" if ref_path is not None else "caption_only"
            else:
                u = rng.random()
                if ref_path is None or u < 0.30:
                    modality = "caption_only"
                elif u < 0.60:
                    modality = "ref_only"
                else:
                    modality = "both"

            eff_ref = None if modality == "caption_only" else ref_path
            eff_caption = (
                "solo musical instrument, clean studio recording"
                if modality == "ref_only"
                else s.caption
            )

            pair = TrainingPair(
                pair_id=f"{split}_{pair_counter:05d}_{s.instrument_code}_w{w_idx:02d}",
                split=split,
                piece_id=s.piece_id,
                instrument_code=s.instrument_code,
                instrument_name=s.instrument_name,
                target_audio_path=s.audio_path,
                target_start_sec=t0,
                target_end_sec=t1,
                notes_path=s.notes_path,
                modality=modality,
                caption=eff_caption,
                ref_audio_path=eff_ref,
                ref_start_sec=r0 if eff_ref else 0.0,
                ref_end_sec=r1 if eff_ref else 0.0,
                lyrics=s.lyrics,
                vocal_language=s.vocal_language,
            )
            if split == "val":
                val_pairs.append(pair)
            else:
                train_pairs.append(pair)

    return train_pairs, val_pairs


def render_pair_audio(
    pair: TrainingPair,
    *,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Materialize `(target_solo_audio, guide_audio, ref_audio_or_none)` arrays at `sample_rate`."""
    full_target, _ = read_audio_file(pair.target_audio_path, target_sr=sample_rate)
    i0 = int(round(pair.target_start_sec * sample_rate))
    i1 = int(round(pair.target_end_sec * sample_rate))
    target_seg = full_target[i0:i1]
    dur_sec = float(len(target_seg)) / float(sample_rate)

    all_notes = load_notes_any(pair.notes_path)
    shifted = [
        GuideNote(
            start_sec=n.start_sec - pair.target_start_sec,
            end_sec=n.end_sec - pair.target_start_sec,
            pitch=n.pitch,
            velocity=n.velocity,
        )
        for n in all_notes
        if n.end_sec > pair.target_start_sec and n.start_sec < pair.target_end_sec
    ]
    guide_seg = render_notes_to_guide(shifted, dur_sec, sample_rate=sample_rate)
    # Match sample lengths strictly
    n_len = min(len(target_seg), len(guide_seg))
    target_seg = target_seg[:n_len]
    guide_seg = guide_seg[:n_len]

    ref_seg: np.ndarray | None = None
    if pair.ref_audio_path:
        full_ref, _ = read_audio_file(pair.ref_audio_path, target_sr=sample_rate)
        r0 = int(round(pair.ref_start_sec * sample_rate))
        r1 = int(round(pair.ref_end_sec * sample_rate))
        if r1 > r0:
            ref_seg = full_ref[r0:r1]

    return target_seg, guide_seg, ref_seg


def save_pairs_jsonl(pairs: list[TrainingPair], path: Path | str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for item in pairs:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")


def load_pairs_jsonl(path: Path | str) -> list[TrainingPair]:
    out: list[TrainingPair] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(TrainingPair(**json.loads(line)))
    return out
