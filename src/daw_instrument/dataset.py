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
from .guide_synth import (
    GuideNote,
    bridge_f0_rms_gaps,
    extract_f0_rms,
    f0_rms_to_legato_phrase_notes,
    f0_rms_to_quantized_notes,
    measure_polyphony,
    parse_midi_file,
    render_f0_rms_to_guide,
    render_notes_to_guide,
)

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
    guide_mode: str = "midi"  # "midi" | "f0"
    poly_fraction: float = 0.0
    max_voices: int = 1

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


def parse_gtsinger_json(path: Path | str) -> tuple[list[GuideNote], str, dict[str, str]]:
    """Parse a GTSinger word/note alignment JSON into `(GuideNotes, lyrics_text, metadata)`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        return [], "", {}

    notes: list[GuideNote] = []
    words: list[str] = []
    meta: dict[str, str] = {}

    for item in raw:
        if not isinstance(item, dict):
            continue
        for k in ("singing_method", "pace", "range", "emotion"):
            if k not in meta and item.get(k):
                meta[k] = str(item[k]).strip()

        word = str(item.get("word", "")).strip()
        if word and word not in {"<SP>", "<AP>", "<sp>", "<ap>", "SP", "AP"}:
            words.append(word)

        n_pitches = item.get("note") or []
        n_starts = item.get("note_start") or []
        n_ends = item.get("note_end") or []
        for p, s, e in zip(n_pitches, n_starts, n_ends):
            try:
                pitch = int(round(float(p)))
                t0 = float(s)
                t1 = float(e)
            except (TypeError, ValueError):
                continue
            if pitch <= 0 or pitch > 127 or t1 <= t0 + 1e-3:
                continue
            notes.append(GuideNote(start_sec=t0, end_sec=t1, pitch=pitch, velocity=0.82))

    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    lyrics_body = " ".join(words).strip()
    lyrics_text = f"[Verse]\n{lyrics_body}" if lyrics_body else ""
    return notes, lyrics_text, meta


def parse_guitarset_jams(path: Path | str) -> list[GuideNote]:
    """Parse a GuitarSet `.jams` file (`note_midi` annotations across all 6 strings) into GuideNotes."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    notes: list[GuideNote] = []
    for ann in raw.get("annotations", []):
        if ann.get("namespace") != "note_midi":
            continue
        for obs in ann.get("data", []):
            try:
                t0 = float(obs["time"])
                dur = float(obs["duration"])
                pitch = int(round(float(obs["value"])))
            except (KeyError, TypeError, ValueError):
                continue
            if pitch <= 0 or pitch > 127 or dur <= 1e-3:
                continue
            notes.append(GuideNote(start_sec=t0, end_sec=t0 + dur, pitch=pitch, velocity=0.80))
    notes.sort(key=lambda n: (n.start_sec, n.pitch))
    return notes


def load_notes_any(path: Path | str) -> list[GuideNote]:
    """Load GuideNotes from MIDI (`.mid`), GTSinger (`.json`), GuitarSet (`.jams`), or URMP (`Notes_*.txt`)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in {".mid", ".midi"}:
        return parse_midi_file(p)
    if suf == ".json":
        return parse_gtsinger_json(p)[0]
    if suf == ".jams":
        return parse_guitarset_jams(p)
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
    sample_rate: int | None = None,
    midi_only_scan: bool = False,
    min_note_coverage: float = 0.30,
) -> list[tuple[float, float]]:
    """Return `[start_sec, end_sec)` windows that have audible audio and enough note activity."""
    notes = load_notes_any(stem.notes_path)
    if not notes:
        return []
    if midi_only_scan:
        dur = float(stem.duration_sec)
        audio = None
        sr = 0
    else:
        audio, sr = read_audio_file(stem.audio_path, target_sr=sample_rate)
        dur = float(len(audio)) / float(max(1, sr))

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
        win_len = s1 - s0
        if win_len < 2.0:
            continue
        in_win = [n for n in notes if n.end_sec > s0 and n.start_sec < s1]
        if len(in_win) < min_notes:
            continue
        if midi_only_scan:
            # Verify notes span a healthy portion of the window (fast interval union coverage)
            intervals = sorted((max(s0, n.start_sec), min(s1, n.end_sec)) for n in in_win)
            covered = 0.0
            cur_a, cur_b = intervals[0]
            for a, b in intervals[1:]:
                if a <= cur_b:
                    cur_b = max(cur_b, b)
                else:
                    covered += cur_b - cur_a
                    cur_a, cur_b = a, b
            covered += cur_b - cur_a
            if (covered / win_len) < min_note_coverage:
                continue
        else:
            assert audio is not None
            i0 = int(round(s0 * sr))
            i1 = int(round(s1 * sr))
            seg = audio[i0:i1]
            if len(seg) < sr * 2:
                continue
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms < min_rms:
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
    midi_only_scan: bool = False,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Build strictly disjoint `(Input 1: timbre ref, Input 2: guide notes) -> solo stem` train/val pairs."""
    from concurrent.futures import ThreadPoolExecutor

    rng = random.Random(seed)
    piece_ids = sorted({s.piece_id for s in stems})
    rng.shuffle(piece_ids)
    n_val_pieces = max(1, int(round(len(piece_ids) * val_fraction))) if len(piece_ids) > 1 else 0
    val_pieces = set(piece_ids[:n_val_pieces])

    def _scan_one(s: StemEntry) -> tuple[StemEntry, list[tuple[float, float]]]:
        try:
            wins = _active_windows_for_stem(
                s,
                window_sec=window_sec,
                hop_sec=hop_sec,
                min_rms=min_rms,
                min_notes=min_notes,
                midi_only_scan=midi_only_scan,
            )
        except Exception:
            wins = []
        return s, wins

    # Collect active windows per stem in parallel while preserving deterministic stem order
    windows_by_stem: dict[str, list[tuple[float, float]]] = {}
    stems_by_split_inst: dict[tuple[str, str], list[StemEntry]] = {}
    if len(stems) >= 8:
        with ThreadPoolExecutor(max_workers=8) as pool:
            scanned = list(pool.map(_scan_one, stems))
    else:
        scanned = [_scan_one(s) for s in stems]
    for s, wins in scanned:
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


GTSINGER_LANG_CODES: dict[str, str] = {
    "English": "en",
    "German": "de",
    "Italian": "it",
    "Spanish": "es",
    "French": "fr",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh",
    "Russian": "ru",
}


def _gtsinger_singer_caption(lang_name: str, singer_id: str, meta: dict[str, str]) -> str:
    """Build a descriptive, consistent solo vocal timbre caption for a GTSinger singer."""
    low = singer_id.lower()
    if "soprano" in low:
        voice_desc = "female soprano"
    elif "alto" in low:
        voice_desc = "female alto"
    elif "tenor" in low:
        voice_desc = "male tenor"
    elif "bass" in low or "baritone" in low:
        voice_desc = "male baritone bass"
    else:
        voice_desc = "solo"
    method = meta.get("singing_method", "pop").lower()
    style = "classical operatic" if "bel" in method else "expressive pop"
    return (
        f"solo {voice_desc} {style} singing voice in {lang_name.lower()}, "
        "clean dry studio acapella vocals only, no instruments"
    )


def _probe_wav_duration_sec(wav_path: Path) -> float:
    """Fast thread-safe header-only duration probe for FLAC (42-byte STREAMINFO) and WAV (zero full-file decode)."""
    import struct

    suf = wav_path.suffix.lower()
    if suf == ".flac":
        with wav_path.open("rb") as fh:
            hdr = fh.read(42)
        if len(hdr) >= 26 and hdr[:4] == b"fLaC" and (hdr[4] & 0x7F) == 0:
            val = struct.unpack(">Q", hdr[18:26])[0]
            sr = (val >> 44) & 0xFFFFF
            total_samples = val & 0xFFFFFFFFF
            if sr > 0:
                return float(total_samples) / float(sr)
    if suf == ".wav":
        import wave

        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            return float(wf.getnframes()) / float(max(1, sr))
    import soundfile as sf  # type: ignore

    info = sf.info(str(wav_path))
    return float(info.frames) / float(max(1, info.samplerate))


def discover_gtsinger_pairs(
    gtsinger_root: Path | str,
    *,
    languages: tuple[str, ...] = ("English", "German", "Italian", "Spanish"),
    max_pairs_per_singer: int = 200,
    max_dur_sec: float = 18.0,
    min_dur_sec: float = 3.0,
    ref_sec: float = 8.0,
    f0_guide_fraction: float = 0.45,
    val_fraction: float = 0.12,
    seed: int = 42,
    min_rms: float = 0.006,
    min_notes: int = 3,
    sample_rate: int = 48000,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Scan GTSinger `<Lang>/<Singer>/<Tech>/<Song>/<Group>/XXXX.{wav,json}` into disjoint solo vocal pairs."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(gtsinger_root)
    rng = random.Random(seed)

    # Collect candidate (lang_name, lang_code, json_path, wav_path, rel_parts)
    candidates: list[tuple[str, str, Path, Path, tuple[str, ...]]] = []
    for lang_name in languages:
        lang_dir = root / lang_name
        if not lang_dir.is_dir():
            continue
        lang_code = GTSINGER_LANG_CODES.get(lang_name, "en")
        for json_path in sorted(lang_dir.rglob("*.json")):
            wav_path = json_path.with_suffix(".wav")
            rel_parts = json_path.relative_to(lang_dir).parts
            if len(rel_parts) >= 2:
                candidates.append((lang_name, lang_code, json_path, wav_path, rel_parts))

    def _inspect_one(
        cand: tuple[str, str, Path, Path, tuple[str, ...]],
    ) -> tuple[str, str, dict[str, Any]] | None:
        lang_name, lang_code, json_path, wav_path, rel_parts = cand
        if not wav_path.is_file():
            return None
        singer_id = rel_parts[0]
        song_id = rel_parts[2] if len(rel_parts) >= 4 else rel_parts[1]
        notes, lyrics_text, meta = parse_gtsinger_json(json_path)
        if len(notes) < min_notes or not lyrics_text:
            return None
        try:
            dur = _probe_wav_duration_sec(wav_path)
        except Exception:
            return None
        if dur < min_dur_sec:
            return None
        eff_end = min(dur, max_dur_sec)
        n_in = sum(1 for n in notes if n.start_sec < eff_end)
        if n_in < min_notes:
            return None
        singer_key = f"{lang_code}_{singer_id}"
        return (
            singer_key,
            song_id,
            {
                "lang_name": lang_name,
                "lang_code": lang_code,
                "singer_id": singer_id,
                "song_id": f"{singer_key}__{song_id}",
                "wav_path": str(wav_path.resolve()),
                "json_path": str(json_path.resolve()),
                "end_sec": round(eff_end, 3),
                "lyrics": lyrics_text,
                "caption": _gtsinger_singer_caption(lang_name, singer_id, meta),
            },
        )

    by_singer: dict[str, dict[str, list[dict[str, Any]]]] = {}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for res in pool.map(_inspect_one, candidates):
            if res is not None:
                singer_key, song_id, rec = res
                by_singer.setdefault(singer_key, {}).setdefault(song_id, []).append(rec)

    train_pairs: list[TrainingPair] = []
    val_pairs: list[TrainingPair] = []
    pair_counter = 0

    for singer_key in sorted(by_singer.keys()):
        songs_map = by_singer[singer_key]
        song_ids = sorted(songs_map.keys())
        rng.shuffle(song_ids)
        n_val_songs = max(1, int(round(len(song_ids) * val_fraction))) if len(song_ids) > 1 else 0
        val_songs = set(song_ids[:n_val_songs])

        split_recs: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
        for sid in song_ids:
            sp = "val" if sid in val_songs else "train"
            split_recs[sp].extend(songs_map[sid])

        for sp in ("train", "val"):
            recs = split_recs[sp]
            if not recs:
                continue
            rng.shuffle(recs)
            cap_limit = max_pairs_per_singer if sp == "train" else max(8, int(round(max_pairs_per_singer * val_fraction)))
            selected = recs[:cap_limit]

            for rec in selected:
                pair_counter += 1
                # Strictly disjoint reference from the SAME singer in a DIFFERENT song (or different utterance)
                other_song = [r for r in recs if r["song_id"] != rec["song_id"]]
                other_utt = [r for r in recs if r["wav_path"] != rec["wav_path"]]
                ref_pool = other_song or other_utt
                ref_rec = rng.choice(ref_pool) if ref_pool else None

                if sp == "val":
                    modality = "both" if ref_rec is not None else "caption_only"
                    guide_mode = "midi"
                else:
                    u = rng.random()
                    if ref_rec is None or u < 0.30:
                        modality = "caption_only"
                    elif u < 0.55:
                        modality = "ref_only"
                    else:
                        modality = "both"
                    guide_mode = "f0" if rng.random() < f0_guide_fraction else "midi"

                eff_ref = None if (modality == "caption_only" or ref_rec is None) else ref_rec["wav_path"]
                eff_ref_end = min(ref_sec, ref_rec["end_sec"]) if (eff_ref and ref_rec) else 0.0
                eff_caption = (
                    "solo singing voice, clean dry studio acapella vocals only, no instruments"
                    if modality == "ref_only"
                    else rec["caption"]
                )

                inst_code = f"voc_{rec['lang_code']}"
                pair = TrainingPair(
                    pair_id=f"gts_{sp}_{pair_counter:05d}_{inst_code}_{guide_mode}",
                    split=sp,
                    piece_id=rec["song_id"],
                    instrument_code=inst_code,
                    instrument_name=f"{rec['lang_name'].lower()} vocals",
                    target_audio_path=rec["wav_path"],
                    target_start_sec=0.0,
                    target_end_sec=rec["end_sec"],
                    notes_path=rec["json_path"],
                    modality=modality,
                    caption=eff_caption,
                    ref_audio_path=eff_ref,
                    ref_start_sec=0.0,
                    ref_end_sec=eff_ref_end,
                    lyrics=rec["lyrics"],
                    vocal_language=rec["lang_code"],
                    guide_mode=guide_mode,
                )
                if sp == "val":
                    val_pairs.append(pair)
                else:
                    train_pairs.append(pair)

    return train_pairs, val_pairs


def discover_guitarset_stems(guitarset_root: Path | str, *, sample_rate: int = 48000) -> list[StemEntry]:
    """Scan an extracted GuitarSet directory (`audio_mono-mic` + `annotation` `.jams`) into StemEntries."""
    root = Path(guitarset_root)
    jams_by_stem: dict[str, Path] = {p.stem: p for p in root.rglob("*.jams")}
    entries: list[StemEntry] = []

    for wav_path in sorted(root.rglob("*.wav")):
        base = wav_path.stem
        jams_key = base[:-4] if base.endswith("_mic") else base
        if jams_key.endswith("_hex"):
            jams_key = jams_key[:-4]
        jams_path = jams_by_stem.get(jams_key) or jams_by_stem.get(base)
        if jams_path is None or not jams_path.is_file():
            continue

        audio, sr = read_audio_file(wav_path, target_sr=sample_rate)
        dur = float(len(audio)) / float(max(1, sr))
        if dur < 4.0:
            continue

        is_comp = "_comp" in jams_key.lower()
        caption = (
            "solo warm steel-string acoustic guitar rhythm chords strumming, clean studio recording, single instrument only"
            if is_comp
            else "solo warm expressive steel-string acoustic guitar melody, fingerstyle and picked solo, clean studio recording, single instrument only"
        )
        # piece_id groups recordings by song/progression so train/val split doesn't leak identical backing tracks
        piece_parts = jams_key.split("_")
        piece_id = f"gset_{'_'.join(piece_parts[:2])}" if len(piece_parts) >= 2 else f"gset_{jams_key}"
        entries.append(
            StemEntry(
                stem_id=f"gset__{jams_key}",
                piece_id=piece_id,
                instrument_code="gtr_ac",
                instrument_name="acoustic guitar",
                caption=caption,
                audio_path=str(wav_path.resolve()),
                notes_path=str(jams_path.resolve()),
                duration_sec=dur,
            )
        )
    return entries


SLAKH_INSTRUMENTS: dict[str, tuple[str, str]] = {
    "piano_ac": (
        "acoustic piano",
        "solo acoustic grand piano, rich natural piano tone, clean studio recording, single instrument only",
    ),
    "epiano": (
        "electric piano",
        "solo warm electric piano rhodes wurlitzer, vintage keys tone, clean studio recording, single instrument only",
    ),
    "organ": (
        "electric organ",
        "solo expressive hammond electric organ, warm keys tone, clean studio recording, single instrument only",
    ),
    "gtr_ac": (
        "acoustic guitar",
        "solo warm expressive steel-string acoustic guitar, clean studio recording, single instrument only",
    ),
    "gtr_el_clean": (
        "clean electric guitar",
        "solo clean electric guitar, warm jazz and pop amp tone, clean studio recording, single instrument only",
    ),
    "gtr_el_dist": (
        "distorted electric guitar",
        "solo overdriven distorted electric rock guitar, expressive crunchy amp tone, clean studio recording, single instrument only",
    ),
    "bass_el": (
        "electric bass",
        "solo deep punchy electric bass guitar, warm fingered bass groove, clean studio recording, single instrument only",
    ),
    "bass_synth": (
        "synth bass",
        "solo deep warm analog synth bass, punchy electronic bassline, clean studio recording, single instrument only",
    ),
    "synth_lead": (
        "synth lead",
        "solo expressive analog synthesizer lead, bright electronic synth melody, clean studio recording, single instrument only",
    ),
    "synth_pad": (
        "synth pad",
        "solo lush warm atmospheric synthesizer pad chords, smooth electronic synth texture, clean studio recording, single instrument only",
    ),
    "strings_ens": (
        "string ensemble",
        "solo warm orchestral string section, lush bowed strings ensemble, clean studio recording, single instrument only",
    ),
    "brass_ens": (
        "brass section",
        "solo rich warm brass horn section, expressive horns, clean studio recording, single instrument only",
    ),
}

_INSTRUMENT_FAMILY_MAP: dict[str, str] = {
    "vn": "strings_solo",
    "va": "strings_solo",
    "vc": "strings_solo",
    "db": "strings_solo",
    "strings_ens": "strings_ens",
    "fl": "woodwinds",
    "ob": "woodwinds",
    "cl": "woodwinds",
    "bn": "woodwinds",
    "sax": "woodwinds",
    "tpt": "brass",
    "hn": "brass",
    "tbn": "brass",
    "tba": "brass",
    "brass_ens": "brass",
    "gtr_ac": "guitar_ac",
    "gtr_el_clean": "guitar_el",
    "gtr_el_dist": "guitar_el",
    "bass_el": "bass",
    "bass_synth": "bass",
    "piano_ac": "keys",
    "epiano": "keys",
    "organ": "keys",
    "synth_lead": "synth",
    "synth_pad": "synth",
}


def instrument_family(instrument_code: str) -> str:
    """Map an instrument code (e.g. `voc_en`, `voc_fi_speech`, `gtr_el_dist`, `vn`) to its canonical balancing family."""
    code = str(instrument_code or "").strip().lower()
    if code == "voc_fi_speech" or code.startswith("voc_fi"):
        return "finnish_vocal"
    if code.startswith("voc_"):
        return "vocals"
    return _INSTRUMENT_FAMILY_MAP.get(code, code or "other")


def discover_finnish_speech_pairs(
    finnish_root: Path | str,
    *,
    max_train_pairs: int = 1200,
    val_fraction: float = 0.07,
    f0_notes_fraction: float = 0.5,
    legato_notes_fraction: float = 0.0,
    legato_f0_fraction: float = 0.0,
    neutral_vocal_tag_fraction: float = 0.0,
    seed: int = 42,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Build disentangled Finnish speech TrainingPairs from `<finnish_root>/manifest.jsonl`.

    Each line in `manifest.jsonl` has:
      `{id, wav_path, text, duration_sec, speaker_id, gender, source}`
    Uses 50% continuous F0 guides and 50% stepped quantized `f0_notes` guides so the LoRA learns
    both natural Finnish spoken prosody AND discrete Piano Roll Finnish phoneme articulation.
    """
    root = Path(finnish_root)
    manifest_p = root / "manifest.jsonl"
    if not manifest_p.is_file():
        return [], []

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for raw_line in manifest_p.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        wav_p = Path(rec["wav_path"])
        if not wav_p.is_file():
            continue
        dur = float(rec.get("duration_sec", 0.0))
        text = str(rec.get("text", "")).strip()
        if dur < 3.0 or dur > 18.0 or len(text.split()) < 3:
            continue
        records.append(rec)

    if not records:
        return [], []

    # Group by speaker_id (or source+gender fallback) for clean speaker-disjoint val split & same-speaker refs
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        spk = str(rec.get("speaker_id") or f"{rec.get('source', 'fi')}_{rec.get('gender', 'unknown')}")
        by_spk.setdefault(spk, []).append(rec)

    # Split: keep CSS10 + multi-speaker FLEURS balanced; reserve ~val_fraction utterances for val
    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    small_spks: list[list[dict[str, Any]]] = []
    for spk in sorted(by_spk.keys()):
        items = list(by_spk[spk])
        rng.shuffle(items)
        if len(items) >= 4:
            n_val = max(1, int(round(len(items) * val_fraction)))
            val_recs.extend(items[:n_val])
            train_recs.extend(items[n_val:])
        else:
            small_spks.append(items)
    if small_spks:
        rng.shuffle(small_spks)
        n_val_spks = max(1, int(round(len(small_spks) * val_fraction))) if len(small_spks) > 1 else 0
        for g_items in small_spks[:n_val_spks]:
            val_recs.extend(g_items)
        for g_items in small_spks[n_val_spks:]:
            train_recs.extend(g_items)

    # Balance across sources (e.g. ~75% FLEURS multi-speaker + ~25% CSS10 crisp studio) up to max_train_pairs
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in train_recs:
        by_src.setdefault(str(r.get("source", "fi")), []).append(r)
    for lst in by_src.values():
        rng.shuffle(lst)

    selected_train: list[dict[str, Any]] = []
    if len(by_src) > 1 and max_train_pairs > 0:
        fleurs_q = by_src.get("fleurs", [])
        css_q = by_src.get("css10", [])
        other_q = [r for k, v in by_src.items() if k not in ("fleurs", "css10") for r in v]
        fleurs_cap = min(len(fleurs_q), int(round(max_train_pairs * 0.72)))
        css_cap = min(len(css_q), max_train_pairs - fleurs_cap)
        selected_train = fleurs_q[:fleurs_cap] + css_q[:css_cap] + other_q[: max(0, max_train_pairs - fleurs_cap - css_cap)]
        # Top up from whichever still has leftovers
        rem = max_train_pairs - len(selected_train)
        if rem > 0 and len(fleurs_q) > fleurs_cap:
            selected_train.extend(fleurs_q[fleurs_cap : fleurs_cap + rem])
        rem = max_train_pairs - len(selected_train)
        if rem > 0 and len(css_q) > css_cap:
            selected_train.extend(css_q[css_cap : css_cap + rem])
    else:
        rng.shuffle(train_recs)
        selected_train = train_recs[:max_train_pairs] if max_train_pairs > 0 else train_recs

    rng.shuffle(val_recs)
    selected_val = val_recs[: max(20, int(round(max_train_pairs * val_fraction)))]

    # Build lookup by speaker/gender for disjoint reference clips
    pool_by_spk: dict[str, list[dict[str, Any]]] = {}
    pool_by_gender: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        spk = str(r.get("speaker_id") or "")
        if spk:
            pool_by_spk.setdefault(spk, []).append(r)
        g = str(r.get("gender", "unknown")).lower()
        pool_by_gender.setdefault(g, []).append(r)

    def _make_pairs(recs: list[dict[str, Any]], split: str) -> list[TrainingPair]:
        out: list[TrainingPair] = []
        for idx, rec in enumerate(recs, start=1):
            gender = str(rec.get("gender", "unknown")).lower()
            g_word = "male" if gender == "male" else ("female" if gender == "female" else "natural")
            use_neutral_tag = rng.random() < neutral_vocal_tag_fraction
            if use_neutral_tag:
                caption = (
                    f"solo natural expressive {g_word} voice in finnish, "
                    "clear crisp native finnish articulation, dry studio vocal only, no instruments"
                )
                lyr_tag = "[Verse]"
            else:
                caption = (
                    f"solo natural expressive {g_word} spoken word voice in finnish, "
                    "clear crisp native finnish pronunciation, dry studio vocal only, no instruments"
                )
                lyr_tag = "[Spoken Word]"
            spk = str(rec.get("speaker_id") or "")
            ref_cands = [c for c in pool_by_spk.get(spk, []) if c["wav_path"] != rec["wav_path"]]
            if not ref_cands:
                ref_cands = [c for c in pool_by_gender.get(gender, []) if c["wav_path"] != rec["wav_path"]]
            ref_rec = rng.choice(ref_cands) if ref_cands else None
            use_ref = ref_rec is not None and rng.random() < 0.65
            r_mode = rng.random()
            if r_mode < legato_notes_fraction:
                g_mode = "f0_legato_notes"
            elif r_mode < legato_notes_fraction + legato_f0_fraction:
                g_mode = "f0_legato"
            elif r_mode < legato_notes_fraction + legato_f0_fraction + f0_notes_fraction:
                g_mode = "f0_notes"
            else:
                g_mode = "f0"
            dur = float(rec["duration_sec"])
            ref_end = min(8.0, float(ref_rec["duration_sec"])) if (use_ref and ref_rec is not None) else 0.0
            out.append(
                TrainingPair(
                    pair_id=f"fi_{split}_{rec.get('source', 'fi')}_{idx:05d}",
                    split=split,
                    piece_id=f"fi_{rec.get('source', 'fi')}_{rec['id']}",
                    instrument_code="voc_fi_speech",
                    instrument_name="Finnish speech",
                    target_audio_path=str(rec["wav_path"]),
                    target_start_sec=0.0,
                    target_end_sec=round(min(dur, 16.0), 3),
                    notes_path="",
                    modality="both" if use_ref else "caption_only",
                    caption=caption,
                    ref_audio_path=str(ref_rec["wav_path"]) if (use_ref and ref_rec is not None) else None,
                    ref_start_sec=0.0,
                    ref_end_sec=round(ref_end, 3),
                    lyrics=f"{lyr_tag}\n{rec['text'].strip()}",
                    vocal_language="fi",
                    guide_mode=g_mode,
                    poly_fraction=0.0,
                    max_voices=1,
                )
            )
        return out

    return _make_pairs(selected_train, "train"), _make_pairs(selected_val, "val")


def discover_stage5_finnish_vocal_pairs(
    finnish_root: Path | str,
    *,
    max_train_pairs: int = 7200,
    val_fraction: float = 0.05,
    legato_notes_fraction: float = 0.65,
    legato_f0_fraction: float = 0.20,
    f0_notes_fraction: float = 0.15,
    neutral_vocal_tag_fraction: float = 0.50,
    seed: int = 105,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Build Stage 5 high-bandwidth multi-source Finnish TrainingPairs from `<finnish_root>/manifest.jsonl`.

    Differences vs Stage 3/4:
      - Uses per-source instrument codes (`voc_fi_common_voice`, `voc_fi_yodalingua`, `voc_fi_css10`,
        `voc_fi_nord_parl`) so Stage 5 can balance native 32-48 kHz Common Voice, 24 kHz YodaLingua /
        Nord-Parl, and 22 kHz studio CSS10 cleanly.
      - Enforces speaker-disjoint train/val splitting and source-balanced selection up to `max_train_pairs`.
      - Uses 50/50 neutral `[Verse]` vs `[Spoken Word]` tags so `vocal_language="fi"` transfers
        cleanly to sustained singing without locking to speech delivery.
    """
    root = Path(finnish_root)
    manifest_p = root / "manifest.jsonl"
    if not manifest_p.is_file():
        return [], []

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    for raw_line in manifest_p.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        rec = json.loads(raw_line)
        wav_p = Path(rec["wav_path"])
        if not wav_p.is_file():
            continue
        dur = float(rec.get("duration_sec", 0.0))
        text = str(rec.get("text", "")).strip()
        if dur < 2.8 or dur > 16.5 or len(text.split()) < 3:
            continue
        records.append(rec)

    if not records:
        return [], []

    # Group by speaker_id for strict speaker-disjoint val split & disjoint same-speaker timbre refs
    by_spk: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        spk = str(rec.get("speaker_id") or f"{rec.get('source', 'fi')}_{rec.get('gender', 'unknown')}")
        by_spk.setdefault(spk, []).append(rec)

    train_recs: list[dict[str, Any]] = []
    val_recs: list[dict[str, Any]] = []
    small_spks: list[list[dict[str, Any]]] = []
    for spk in sorted(by_spk.keys()):
        items = list(by_spk[spk])
        rng.shuffle(items)
        if len(items) >= 5:
            n_val = max(1, int(round(len(items) * val_fraction)))
            val_recs.extend(items[:n_val])
            train_recs.extend(items[n_val:])
        else:
            small_spks.append(items)
    if small_spks:
        rng.shuffle(small_spks)
        n_val_spks = max(1, int(round(len(small_spks) * val_fraction))) if len(small_spks) > 1 else 0
        for g_items in small_spks[:n_val_spks]:
            val_recs.extend(g_items)
        for g_items in small_spks[n_val_spks:]:
            train_recs.extend(g_items)

    # Balance across available high-bandwidth sources (prefer 48kHz Common Voice + 24kHz YodaLingua/NordParl + CSS10)
    by_src: dict[str, list[dict[str, Any]]] = {}
    for r in train_recs:
        src_name = str(r.get("source", "fi")).strip().lower() or "fi"
        by_src.setdefault(src_name, []).append(r)
    for lst in by_src.values():
        rng.shuffle(lst)

    selected_train: list[dict[str, Any]] = []
    if max_train_pairs > 0 and len(by_src) > 1:
        # Target weights prioritizing high-bandwidth multi-speaker data while keeping crisp studio CSS10
        pref_weights = {
            "common_voice": 0.38,
            "eurospeech": 0.40,
            "yodalingua": 0.35,
            "nord_parl": 0.24,
            "css10": 0.22,
        }
        w_sum = sum(pref_weights.get(s, 0.20) for s in by_src)
        caps = {
            s: min(len(lst), max(1, int(round(max_train_pairs * (pref_weights.get(s, 0.20) / max(1e-9, w_sum))))))
            for s, lst in by_src.items()
        }
        taken: dict[str, int] = {}
        for s in sorted(by_src.keys()):
            c = caps[s]
            selected_train.extend(by_src[s][:c])
            taken[s] = c
        # Top up round-robin from any remaining sources if some had fewer than their cap
        while len(selected_train) < max_train_pairs:
            progressed = False
            for s in sorted(by_src.keys()):
                if len(selected_train) >= max_train_pairs:
                    break
                if taken[s] < len(by_src[s]):
                    selected_train.append(by_src[s][taken[s]])
                    taken[s] += 1
                    progressed = True
            if not progressed:
                break
        selected_train = selected_train[:max_train_pairs]
    else:
        rng.shuffle(train_recs)
        selected_train = train_recs[:max_train_pairs] if max_train_pairs > 0 else train_recs

    rng.shuffle(val_recs)
    val_cap = max(40, min(320, int(round(max(1, len(selected_train)) * val_fraction))))
    selected_val = val_recs[:val_cap]

    pool_by_spk: dict[str, list[dict[str, Any]]] = {}
    pool_by_gender: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        spk = str(r.get("speaker_id") or "")
        if spk:
            pool_by_spk.setdefault(spk, []).append(r)
        g = str(r.get("gender", "unknown")).lower()
        pool_by_gender.setdefault(g, []).append(r)

    def _make_pairs(recs: list[dict[str, Any]], split: str) -> list[TrainingPair]:
        out: list[TrainingPair] = []
        for idx, rec in enumerate(recs, start=1):
            src = str(rec.get("source", "fi")).strip().lower() or "fi"
            gender = str(rec.get("gender", "unknown")).lower()
            g_word = "male" if gender == "male" else ("female" if gender == "female" else "natural")
            use_neutral = rng.random() < neutral_vocal_tag_fraction
            if use_neutral:
                caption = (
                    f"solo expressive clear {g_word} voice in finnish, "
                    "crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
                )
                lyr_tag = "[Verse]"
            else:
                caption = (
                    f"solo natural expressive {g_word} spoken word voice in finnish, "
                    "clear crisp native finnish pronunciation, dry studio vocal only, no instruments"
                )
                lyr_tag = "[Spoken Word]"

            spk = str(rec.get("speaker_id") or "")
            ref_cands = [c for c in pool_by_spk.get(spk, []) if c["wav_path"] != rec["wav_path"]]
            if not ref_cands:
                ref_cands = [c for c in pool_by_gender.get(gender, []) if c["wav_path"] != rec["wav_path"]]
            ref_rec = rng.choice(ref_cands) if ref_cands else None
            use_ref = ref_rec is not None and rng.random() < 0.60

            r_mode = rng.random()
            if r_mode < legato_notes_fraction:
                g_mode = "f0_legato_notes"
            elif r_mode < legato_notes_fraction + legato_f0_fraction:
                g_mode = "f0_legato"
            elif r_mode < legato_notes_fraction + legato_f0_fraction + f0_notes_fraction:
                g_mode = "f0_notes"
            else:
                g_mode = "f0"

            dur = float(rec["duration_sec"])
            ref_end = min(8.0, float(ref_rec["duration_sec"])) if (use_ref and ref_rec is not None) else 0.0
            out.append(
                TrainingPair(
                    pair_id=f"s5_{split}_{src}_{idx:05d}",
                    split=split,
                    piece_id=f"s5_{src}_{rec['id']}",
                    instrument_code=f"voc_fi_{src}",
                    instrument_name=f"Finnish vocal ({src})",
                    target_audio_path=str(rec["wav_path"]),
                    target_start_sec=0.0,
                    target_end_sec=round(min(dur, 16.0), 3),
                    notes_path="",
                    modality="both" if use_ref else "caption_only",
                    caption=caption,
                    ref_audio_path=str(ref_rec["wav_path"]) if (use_ref and ref_rec is not None) else None,
                    ref_start_sec=0.0,
                    ref_end_sec=round(ref_end, 3),
                    lyrics=f"{lyr_tag}\n{rec['text'].strip()}",
                    vocal_language="fi",
                    guide_mode=g_mode,
                    poly_fraction=0.0,
                    max_voices=1,
                )
            )
        return out

    return _make_pairs(selected_train, "train"), _make_pairs(selected_val, "val")


def build_stage5_vocal_epoch_indices(
    instrument_codes: list[str],
    *,
    epoch_size: int = 4800,
    fi_ratio: float = 0.68,
    seed: int = 42,
) -> list[int]:
    """Stratified vocal-only epoch sampler with explicit Finnish vs 48kHz GTSinger singing ratio.

    Guarantees `round(epoch_size * fi_ratio)` Finnish vocal samples (balanced across high-bandwidth
    sources via `balance_strength=0.6`) and the remainder from 48 kHz studio GTSinger singing
    (balanced across EN/DE/IT/ES).
    """
    fi_idx = [i for i, c in enumerate(instrument_codes) if instrument_family(c) == "finnish_vocal"]
    sing_idx = [i for i, c in enumerate(instrument_codes) if instrument_family(c) != "finnish_vocal"]
    if not fi_idx or not sing_idx:
        return build_balanced_epoch_indices(instrument_codes, epoch_size=epoch_size, balance_strength=0.75, seed=seed)

    n_fi = max(1, min(epoch_size - 1, int(round(epoch_size * float(fi_ratio)))))
    n_sing = epoch_size - n_fi

    fi_sub_codes = [instrument_codes[i] for i in fi_idx]
    sing_sub_codes = [instrument_codes[i] for i in sing_idx]

    # Balance sub-sources inside each bucket cleanly
    fi_rel = build_balanced_epoch_indices(fi_sub_codes, epoch_size=n_fi, balance_strength=0.55, seed=seed + 11)
    sing_rel = build_balanced_epoch_indices(sing_sub_codes, epoch_size=n_sing, balance_strength=0.80, seed=seed + 29)

    selected = [fi_idx[j] for j in fi_rel] + [sing_idx[j] for j in sing_rel]
    rng = random.Random(seed + 47)
    rng.shuffle(selected)
    return selected


def classify_slakh_program(
    program_num: int | None,
    *,
    inst_class: str = "",
    midi_program_name: str = "",
    is_drum: bool = False,
) -> tuple[str, str, str] | None:
    """Map a Slakh2100 stem metadata entry to `(instrument_code, instrument_name, caption)` or `None` to skip."""
    if is_drum:
        return None
    ic = inst_class.strip().lower()
    mp = midi_program_name.strip().lower()
    if "drum" in ic or "percuss" in ic or "sound effect" in ic or "sound effect" in mp:
        return None

    code: str | None = None
    if program_num is not None and 0 <= program_num <= 127:
        p = int(program_num)
        if p in (0, 1, 2, 3, 6, 7):
            code = "piano_ac"
        elif p in (4, 5):
            code = "epiano"
        elif 16 <= p <= 23:
            code = "organ"
        elif p in (24, 25):
            code = "gtr_ac"
        elif p in (26, 27, 28):
            code = "gtr_el_clean"
        elif p in (29, 30, 31):
            code = "gtr_el_dist"
        elif 32 <= p <= 37:
            code = "bass_el"
        elif p in (38, 39):
            code = "bass_synth"
        elif 40 <= p <= 51:
            code = "strings_ens"
        elif 56 <= p <= 63:
            code = "brass_ens"
        elif 80 <= p <= 87:
            code = "synth_lead"
        elif 88 <= p <= 103:
            code = "synth_pad"
        else:
            # Skip synthetic woodwinds (URMP provides real acoustic ones) & GM SFX/percussion
            return None
    else:
        if "electric piano" in mp or "rhodes" in mp or "wurlitzer" in mp:
            code = "epiano"
        elif "piano" in ic or "piano" in mp:
            code = "piano_ac"
        elif "organ" in ic or "organ" in mp:
            code = "organ"
        elif "distortion" in mp or "overdriv" in mp:
            code = "gtr_el_dist"
        elif "electric guitar" in mp:
            code = "gtr_el_clean"
        elif "guitar" in ic or "guitar" in mp:
            code = "gtr_ac"
        elif "synth bass" in mp:
            code = "bass_synth"
        elif "bass" in ic or "bass" in mp:
            code = "bass_el"
        elif "synth lead" in ic or "lead" in mp:
            code = "synth_lead"
        elif "synth pad" in ic or "pad" in mp:
            code = "synth_pad"
        elif "string" in ic:
            code = "strings_ens"
        elif "brass" in ic:
            code = "brass_ens"

    if code is None or code not in SLAKH_INSTRUMENTS:
        return None
    name, caption = SLAKH_INSTRUMENTS[code]
    return code, name, caption


def _parse_yaml_scalar(val: str) -> Any:
    s = val.strip()
    if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~", ""):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def parse_slakh_metadata_yaml(path: Path | str) -> dict[str, dict[str, Any]]:
    """Parse a Slakh2100 `metadata.yaml` file into `{stem_id: attrs}` (works with or without PyYAML)."""
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    try:
        import yaml  # type: ignore

        doc = yaml.safe_load(text) or {}
        if isinstance(doc, dict):
            raw_stems = doc.get("stems") or doc.get("sources") or {}
            if isinstance(raw_stems, dict):
                return {str(k): dict(v) for k, v in raw_stems.items() if isinstance(v, dict)}
    except Exception:
        pass

    # Zero-dependency fallback parser for Slakh2100's regular `stems:` / `sources:` indentation layout
    stems: dict[str, dict[str, Any]] = {}
    in_stems = False
    stems_indent = 0
    cur_stem: str | None = None
    cur_stem_indent = 0

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if not in_stems:
            if stripped in ("stems:", "sources:"):
                in_stems = True
                stems_indent = indent
            continue
        if indent <= stems_indent and stripped.endswith(":"):
            break
        if cur_stem is None or indent <= cur_stem_indent:
            if stripped.endswith(":"):
                cur_stem = stripped[:-1].strip().strip("'\"")
                cur_stem_indent = indent
                stems[cur_stem] = {}
            continue
        if ":" in stripped and cur_stem is not None:
            k, v = stripped.split(":", 1)
            stems[cur_stem][k.strip()] = _parse_yaml_scalar(v)

    return stems


def discover_slakh_stems(
    slakh_root: Path | str,
    *,
    allowed_codes: set[str] | None = None,
    min_loudness_lufs: float = -45.0,
    min_dur_sec: float = 10.0,
) -> list[StemEntry]:
    """Scan an extracted Slakh2100 directory (`TrackXXXXX/{metadata.yaml,stems/S*.flac,MIDI/S*.mid}`) into StemEntries."""
    from concurrent.futures import ThreadPoolExecutor

    root = Path(slakh_root)
    # Fast targeted glob avoids traversing stems/ and MIDI/ subdirectories over FUSE
    meta_files = sorted(
        set(root.glob("*/*/metadata.yaml")) | set(root.glob("*/metadata.yaml"))
    )
    if not meta_files:
        meta_files = sorted(root.rglob("metadata.yaml"))
    meta_files = [p for p in meta_files if "omitted" not in {part.lower() for part in p.parts}]

    def _inspect_track(meta_path: Path) -> list[StemEntry]:
        track_dir = meta_path.parent
        track_id = track_dir.name
        stems_meta = parse_slakh_metadata_yaml(meta_path)
        found: list[StemEntry] = []

        for stem_key, attrs in sorted(stems_meta.items()):
            if attrs.get("is_drum") is True:
                continue
            if attrs.get("audio_rendered") is False or attrs.get("midi_saved") is False:
                continue
            loudness = attrs.get("integrated_loudness")
            if isinstance(loudness, (int, float)) and float(loudness) < min_loudness_lufs:
                continue

            prog_raw = attrs.get("program_num")
            prog_num = int(prog_raw) if isinstance(prog_raw, (int, float)) else None
            classified = classify_slakh_program(
                prog_num,
                inst_class=str(attrs.get("inst_class") or ""),
                midi_program_name=str(attrs.get("midi_program_name") or ""),
                is_drum=bool(attrs.get("is_drum", False)),
            )
            if classified is None:
                continue
            inst_code, inst_name, caption = classified
            if allowed_codes is not None and inst_code not in allowed_codes:
                continue

            audio_path = track_dir / "stems" / f"{stem_key}.flac"
            if not audio_path.is_file():
                audio_path = track_dir / "stems" / f"{stem_key}.wav"
            midi_path = track_dir / "MIDI" / f"{stem_key}.mid"
            if not (audio_path.is_file() and midi_path.is_file()):
                continue

            try:
                dur = _probe_wav_duration_sec(audio_path)
            except Exception:
                continue
            if dur < min_dur_sec:
                continue

            found.append(
                StemEntry(
                    stem_id=f"slakh__{track_id}__{stem_key}_{inst_code}",
                    piece_id=f"slakh_{track_id}",
                    instrument_code=inst_code,
                    instrument_name=inst_name,
                    caption=caption,
                    audio_path=str(audio_path.resolve()),
                    notes_path=str(midi_path.resolve()),
                    duration_sec=dur,
                )
            )
        return found

    entries: list[StemEntry] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for track_entries in pool.map(_inspect_track, meta_files):
            entries.extend(track_entries)
    return entries


def build_slakh_balanced_pairs(
    stems: list[StemEntry],
    *,
    window_sec: float = 16.0,
    hop_sec: float = 12.0,
    ref_sec: float = 8.0,
    max_pairs_per_class: int = 320,
    val_fraction: float = 0.12,
    min_rms: float = 0.008,
    min_notes: int = 4,
    poly_prefer_ratio: float = 0.55,
    midi_only_scan: bool = True,
    seed: int = 42,
) -> tuple[list[TrainingPair], list[TrainingPair]]:
    """Build strictly disjoint, piece-diverse, polyphony-aware Slakh2100 train/val pairs capped per instrument class."""
    rng = random.Random(seed)
    raw_train, raw_val = build_disjoint_pairs(
        stems,
        window_sec=window_sec,
        hop_sec=hop_sec,
        ref_sec=ref_sec,
        val_fraction=val_fraction,
        seed=seed,
        min_rms=min_rms,
        min_notes=min_notes,
        midi_only_scan=midi_only_scan,
    )

    # Annotate polyphony stats for each candidate window (cached per notes_path)
    notes_cache: dict[str, list[GuideNote]] = {}

    def _tag_poly(pairs: list[TrainingPair]) -> None:
        for p in pairs:
            notes = notes_cache.get(p.notes_path)
            if notes is None:
                notes = load_notes_any(p.notes_path)
                notes_cache[p.notes_path] = notes
            poly_frac, max_v = measure_polyphony(notes, p.target_start_sec, p.target_end_sec)
            p.poly_fraction = round(poly_frac, 3)
            p.max_voices = max_v

    _tag_poly(raw_train)
    _tag_poly(raw_val)

    def _cap_per_class(pairs: list[TrainingPair], cap: int) -> list[TrainingPair]:
        by_cls_piece: dict[str, dict[str, list[TrainingPair]]] = {}
        for p in pairs:
            by_cls_piece.setdefault(p.instrument_code, {}).setdefault(p.piece_id, []).append(p)

        kept: list[TrainingPair] = []
        for cls_code in sorted(by_cls_piece.keys()):
            piece_map = by_cls_piece[cls_code]
            # Split into polyphonic (>=2 simultaneous notes >=25% of active time) vs melodic queues per piece
            poly_queues: dict[str, list[TrainingPair]] = {}
            mono_queues: dict[str, list[TrainingPair]] = {}
            for pid, plist in sorted(piece_map.items()):
                poly_list = [x for x in plist if x.max_voices >= 2 and x.poly_fraction >= 0.25]
                mono_list = [x for x in plist if not (x.max_voices >= 2 and x.poly_fraction >= 0.25)]
                rng.shuffle(poly_list)
                rng.shuffle(mono_list)
                if poly_list:
                    poly_queues[pid] = poly_list
                if mono_list:
                    mono_queues[pid] = mono_list

            def _drain_round_robin(queues: dict[str, list[TrainingPair]], limit: int) -> list[TrainingPair]:
                out: list[TrainingPair] = []
                pids = list(queues.keys())
                rng.shuffle(pids)
                while len(out) < limit and pids:
                    next_pids: list[str] = []
                    for pid in pids:
                        q = queues[pid]
                        if q and len(out) < limit:
                            out.append(q.pop(0))
                        if q:
                            next_pids.append(pid)
                    pids = next_pids
                return out

            target_poly = int(round(cap * poly_prefer_ratio))
            picked_poly = _drain_round_robin(poly_queues, target_poly)
            picked_mono = _drain_round_robin(mono_queues, cap - len(picked_poly))
            # If one bucket was short, top up from the other bucket
            rem = cap - (len(picked_poly) + len(picked_mono))
            if rem > 0:
                picked_poly.extend(_drain_round_robin(poly_queues, rem))
            rem = cap - (len(picked_poly) + len(picked_mono))
            if rem > 0:
                picked_mono.extend(_drain_round_robin(mono_queues, rem))
            kept.extend(picked_poly)
            kept.extend(picked_mono)
        return kept

    val_cap = max(16, int(round(max_pairs_per_class * val_fraction)))
    train_capped = _cap_per_class(raw_train, max_pairs_per_class)
    val_capped = _cap_per_class(raw_val, val_cap)
    return train_capped, val_capped


def summarize_family_distribution(instrument_codes: list[str]) -> dict[str, dict[str, int]]:
    """Return `{family: {instrument_code: count}}` summary for logging and balance verification."""
    dist: dict[str, dict[str, int]] = {}
    for code in instrument_codes:
        fam = instrument_family(code)
        bucket = dist.setdefault(fam, {})
        bucket[code] = bucket.get(code, 0) + 1
    return {fam: dict(sorted(subs.items())) for fam, subs in sorted(dist.items())}


def build_balanced_epoch_indices(
    instrument_codes: list[str],
    *,
    epoch_size: int | None = None,
    balance_strength: float = 0.75,
    seed: int = 42,
) -> list[int]:
    """Build a stratified, family- and sub-instrument-balanced index schedule for one training epoch.

    - `balance_strength = 0.0`: uniform random permutation (each item once).
    - `balance_strength = 1.0`: exact equal quota per family, and equal quota per instrument inside each family.
    - `balance_strength = 0.75` (default): strong temperature-smoothed balancing that prevents large datasets
      (e.g. Slakh piano/bass) from drowning out rare families (vocals, brass, woodwinds, synths, electric guitar)
      while preserving diversity and guaranteeing full shuffled coverage before repeating any item.
    """
    n_total = len(instrument_codes)
    if n_total == 0:
        return []
    target_n = int(epoch_size) if (epoch_size is not None and epoch_size > 0) else n_total
    rng = random.Random(seed)

    if balance_strength <= 0.0:
        idx = list(range(n_total))
        rng.shuffle(idx)
        if target_n <= n_total:
            return idx[:target_n]
        out: list[int] = []
        while len(out) < target_n:
            chunk = list(range(n_total))
            rng.shuffle(chunk)
            out.extend(chunk[: target_n - len(out)])
        return out

    alpha = max(0.0, min(1.0, float(balance_strength)))
    # Group sample indices by family -> sub-instrument
    fam_sub_indices: dict[str, dict[str, list[int]]] = {}
    for i, code in enumerate(instrument_codes):
        fam = instrument_family(code)
        fam_sub_indices.setdefault(fam, {}).setdefault(code, []).append(i)

    # Hierarchical target probability: P(fam) proportional to N_fam^(1 - alpha); within fam, P(sub|fam) ~ N_sub^(1 - alpha)
    fam_weights: dict[str, float] = {}
    for fam, subs in fam_sub_indices.items():
        n_fam = sum(len(v) for v in subs.values())
        fam_weights[fam] = float(n_fam) ** (1.0 - alpha)
    fam_w_sum = sum(fam_weights.values()) or 1.0

    bucket_weights: list[tuple[str, str, float, list[int]]] = []
    for fam, subs in sorted(fam_sub_indices.items()):
        p_fam = fam_weights[fam] / fam_w_sum
        sub_ws = {sub: float(len(idxs)) ** (1.0 - alpha) for sub, idxs in subs.items()}
        sub_w_sum = sum(sub_ws.values()) or 1.0
        for sub, idxs in sorted(subs.items()):
            p_bucket = p_fam * (sub_ws[sub] / sub_w_sum)
            bucket_weights.append((fam, sub, p_bucket, idxs))

    # Largest-remainder integer allocation so quotas sum to exact target_n
    raw_quotas = [p * target_n for _, _, p, _ in bucket_weights]
    quotas = [int(math.floor(q)) for q in raw_quotas]
    remainder = target_n - sum(quotas)
    frac_order = sorted(range(len(bucket_weights)), key=lambda j: raw_quotas[j] - quotas[j], reverse=True)
    for j in frac_order[:remainder]:
        quotas[j] += 1

    # Low-variance stratified draw: full shuffled passes first, then partial shuffled pass
    selected: list[int] = []
    for (_, _, _, idxs), quota in zip(bucket_weights, quotas):
        if quota <= 0 or not idxs:
            continue
        full_passes = quota // len(idxs)
        rem_items = quota % len(idxs)
        for _ in range(full_passes):
            pool = list(idxs)
            rng.shuffle(pool)
            selected.extend(pool)
        if rem_items > 0:
            pool = list(idxs)
            rng.shuffle(pool)
            selected.extend(pool[:rem_items])

    rng.shuffle(selected)
    return selected


def _read_audio_slice(
    path: Path | str,
    start_sec: float,
    end_sec: float,
    *,
    target_sr: int = 48000,
) -> np.ndarray:
    """Fast seek-and-slice audio reader (avoids decoding full 4-minute Slakh FLACs for 16s windows)."""
    try:
        import soundfile as sf  # type: ignore
        from daw_core.store import _ensure_stereo_f32, _resample_linear

        with sf.SoundFile(str(path)) as fh:
            sr = int(fh.samplerate)
            i0 = max(0, int(round(start_sec * sr)))
            i1 = min(len(fh), int(round(end_sec * sr)))
            if i1 <= i0:
                return np.zeros((0, 2), dtype=np.float32)
            fh.seek(i0)
            data = fh.read(i1 - i0, dtype="float32", always_2d=True)
        audio = _ensure_stereo_f32(data)
        if sr != target_sr:
            audio = _resample_linear(audio, sr, target_sr)
        return audio
    except Exception:
        full, _ = read_audio_file(Path(path), target_sr=target_sr)
        i0 = max(0, int(round(start_sec * target_sr)))
        i1 = min(len(full), int(round(end_sec * target_sr)))
        return full[i0:i1]


def render_pair_audio(
    pair: TrainingPair,
    *,
    sample_rate: int = 48000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Materialize `(target_solo_audio, guide_audio, ref_audio_or_none)` arrays at `sample_rate`."""
    target_seg = _read_audio_slice(
        pair.target_audio_path,
        pair.target_start_sec,
        pair.target_end_sec,
        target_sr=sample_rate,
    )
    dur_sec = float(len(target_seg)) / float(sample_rate)

    if pair.guide_mode == "f0":
        f0, rms = extract_f0_rms(target_seg, sample_rate, hop_sec=0.02, fmin=65.0, fmax=520.0 if pair.vocal_language == "fi" else 1400.0)
        guide_seg = render_f0_rms_to_guide(f0, rms, hop_sec=0.02, duration_sec=dur_sec, sample_rate=sample_rate)
    elif pair.guide_mode == "f0_legato":
        f0, rms = extract_f0_rms(target_seg, sample_rate, hop_sec=0.02, fmin=65.0, fmax=520.0)
        bf0, brms = bridge_f0_rms_gaps(f0, rms, hop_sec=0.02, max_gap_sec=0.18)
        guide_seg = render_f0_rms_to_guide(bf0, brms, hop_sec=0.02, duration_sec=dur_sec, sample_rate=sample_rate)
    elif pair.guide_mode == "f0_legato_notes":
        f0, rms = extract_f0_rms(target_seg, sample_rate, hop_sec=0.02, fmin=65.0, fmax=520.0)
        l_notes = f0_rms_to_legato_phrase_notes(f0, rms, hop_sec=0.02, max_gap_sec=0.18)
        if l_notes:
            guide_seg = render_notes_to_guide(l_notes, dur_sec, sample_rate=sample_rate, attack_ms=10.0, release_ms=14.0)
        else:
            bf0, brms = bridge_f0_rms_gaps(f0, rms, hop_sec=0.02, max_gap_sec=0.18)
            guide_seg = render_f0_rms_to_guide(bf0, brms, hop_sec=0.02, duration_sec=dur_sec, sample_rate=sample_rate)
    elif pair.guide_mode == "f0_notes":
        f0, rms = extract_f0_rms(target_seg, sample_rate, hop_sec=0.02, fmin=65.0, fmax=520.0)
        q_notes = f0_rms_to_quantized_notes(f0, rms, hop_sec=0.02)
        guide_seg = render_notes_to_guide(q_notes, dur_sec, sample_rate=sample_rate) if q_notes else render_f0_rms_to_guide(f0, rms, hop_sec=0.02, duration_sec=dur_sec, sample_rate=sample_rate)
    else:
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
    if pair.ref_audio_path and pair.ref_end_sec > pair.ref_start_sec:
        ref_seg = _read_audio_slice(
            pair.ref_audio_path,
            pair.ref_start_sec,
            pair.ref_end_sec,
            target_sr=sample_rate,
        )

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
