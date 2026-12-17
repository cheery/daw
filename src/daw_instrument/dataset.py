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
    extract_f0_rms,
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
    """Fast WAV duration probe using header metadata only (avoids full decode/resample over FUSE)."""
    try:
        import soundfile as sf

        info = sf.info(str(wav_path))
        if info.samplerate > 0:
            return float(info.frames) / float(info.samplerate)
    except Exception:
        pass
    import wave

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        return float(wf.getnframes()) / float(max(1, sr))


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

    if pair.guide_mode == "f0":
        f0, rms = extract_f0_rms(target_seg, sample_rate, hop_sec=0.02)
        guide_seg = render_f0_rms_to_guide(f0, rms, hop_sec=0.02, duration_sec=dur_sec, sample_rate=sample_rate)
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
