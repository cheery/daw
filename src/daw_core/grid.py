"""Beat-synchronous musical grid math and native YuE2 ABC projection."""
from __future__ import annotations

from dataclasses import dataclass
from .schema import Grid, NoteEvent, ChordEvent, TimeSignature

_NOTE_NAMES_SHARP = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]

_LETTER_NATURAL_PC: dict[str, int] = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PC_TO_NATURAL_LETTER: dict[int, str] = {pc: l for l, pc in _LETTER_NATURAL_PC.items()}
_SHARP_ORDER = ("F", "C", "G", "D", "A", "E", "B")
_FLAT_ORDER = ("B", "E", "A", "D", "G", "C", "F")

# Canonical ABC key name -> signed fifths (+sharps, -flats)
_KEY_FIFTHS: dict[str, int] = {
    "C": 0, "Am": 0,
    "G": 1, "Em": 1,
    "D": 2, "Bm": 2,
    "A": 3, "F#m": 3,
    "E": 4, "C#m": 4,
    "B": 5, "G#m": 5,
    "F#": 6, "D#m": 6,
    "C#": 7, "A#m": 7,
    "F": -1, "Dm": -1,
    "Bb": -2, "Gm": -2,
    "Eb": -3, "Cm": -3,
    "Ab": -4, "Fm": -4,
    "Db": -5, "Bbm": -5,
    "Gb": -6, "Ebm": -6,
    "Cb": -7, "Abm": -7,
}

_CHROMATIC_SHARP_SPELLING: dict[int, tuple[str, int]] = {
    1: ("C", 1), 3: ("D", 1), 6: ("F", 1), 8: ("G", 1), 10: ("A", 1),
}
_CHROMATIC_FLAT_SPELLING: dict[int, tuple[str, int]] = {
    1: ("D", -1), 3: ("E", -1), 6: ("G", -1), 8: ("A", -1), 10: ("B", -1),
}


def normalize_abc_key(key: str | None) -> str:
    """Normalize common key strings (e.g. 'G major', 'f# minor', 'Bb') to canonical ABC K: header."""
    if not key or not key.strip():
        return "C"
    s = key.strip()
    lower = s.lower()
    is_minor = False
    if lower.endswith("minor"):
        is_minor = True
        s = s[:-5].strip()
    elif lower.endswith("major"):
        s = s[:-5].strip()
    elif lower.endswith("min"):
        is_minor = True
        s = s[:-3].strip()
    elif lower.endswith("maj"):
        s = s[:-3].strip()
    elif len(s) >= 2 and s[-1] == "m" and s[-2] != " ":
        is_minor = True
        s = s[:-1].strip()
    s = s.replace("♯", "#").replace("♭", "b")
    if not s:
        return "C"
    tonic = s[0].upper() + (s[1:] if len(s) > 1 else "")
    cand = f"{tonic}m" if is_minor else tonic
    if cand in _KEY_FIFTHS:
        return cand
    # Enharmonic fallback (e.g. A# -> Bb, D# -> Eb, G# -> Ab, Gb minor -> F#m)
    enharmonic = {
        "A#": "Bb", "D#": "Eb", "G#": "Ab",
        "Dbm": "C#m", "Gbm": "F#m", "Cbm": "Bm",
    }
    return enharmonic.get(cand, "C")


def _key_letter_accidentals(canonical_key: str) -> tuple[dict[str, int], int]:
    fifths = _KEY_FIFTHS.get(canonical_key, 0)
    acc: dict[str, int] = {l: 0 for l in _LETTER_NATURAL_PC}
    if fifths > 0:
        for l in _SHARP_ORDER[:fifths]:
            acc[l] = 1
    elif fifths < 0:
        for l in _FLAT_ORDER[:-fifths]:
            acc[l] = -1
    return acc, fifths


@dataclass(frozen=True)
class BeatGrid:
    grid: Grid
    ppq: int = 960
    sample_rate: int = 48000

    def time_signature_at_bar(self, bar: int) -> TimeSignature:
        if bar < 1:
            raise ValueError("bar must be >= 1")
        active = self.grid.time_signatures[0]
        for ts in self.grid.time_signatures:
            if ts.bar <= bar:
                active = ts
            else:
                break
        return active

    def ticks_per_bar(self, bar: int) -> int:
        ts = self.time_signature_at_bar(bar)
        # Quarter note = ppq ticks; one bar = numerator * (4 / denominator) quarter notes.
        return int(round(self.ppq * ts.numerator * 4 / ts.denominator))

    def bar_to_tick(self, bar: int) -> int:
        if bar < 1:
            raise ValueError("bar must be >= 1")
        tick = 0
        for b in range(1, bar):
            tick += self.ticks_per_bar(b)
        return tick

    def bar_beat_to_tick(self, bar: int, beat: float = 1.0) -> int:
        if bar < 1 or beat < 1.0:
            raise ValueError("bar and beat must be >= 1")
        ts = self.time_signature_at_bar(bar)
        ticks_per_beat = self.ppq * 4 / ts.denominator
        return self.bar_to_tick(bar) + int(round((beat - 1.0) * ticks_per_beat))

    def tick_to_bar_beat(self, tick: int) -> tuple[int, float]:
        if tick < 0:
            raise ValueError("tick must be >= 0")
        bar = 1
        cursor = 0
        while True:
            bar_ticks = self.ticks_per_bar(bar)
            if cursor + bar_ticks > tick:
                ts = self.time_signature_at_bar(bar)
                ticks_per_beat = self.ppq * 4 / ts.denominator
                beat = 1.0 + (tick - cursor) / ticks_per_beat
                return bar, beat
            cursor += bar_ticks
            bar += 1

    def bar_range_to_ticks(self, start_bar: int, end_bar: int) -> tuple[int, int]:
        if start_bar < 1 or end_bar <= start_bar:
            raise ValueError("Require 1 <= start_bar < end_bar")
        return self.bar_to_tick(start_bar), self.bar_to_tick(end_bar)

    def tick_to_seconds(self, tick: int) -> float:
        if tick < 0:
            raise ValueError("tick must be >= 0")
        events = self.grid.tempo_events
        seconds = 0.0
        for idx, ev in enumerate(events):
            next_tick = events[idx + 1].tick if idx + 1 < len(events) else tick
            if tick <= ev.tick:
                break
            seg_end = min(tick, next_tick)
            seg_ticks = seg_end - ev.tick
            if seg_ticks > 0:
                seconds += (seg_ticks / self.ppq) * (60.0 / ev.bpm)
            if tick <= next_tick:
                break
        return seconds

    def seconds_to_tick(self, seconds: float) -> int:
        if seconds < 0:
            raise ValueError("seconds must be >= 0")
        events = self.grid.tempo_events
        elapsed = 0.0
        for idx, ev in enumerate(events):
            sec_per_tick = (60.0 / ev.bpm) / self.ppq
            if idx + 1 < len(events):
                seg_ticks = events[idx + 1].tick - ev.tick
                seg_sec = seg_ticks * sec_per_tick
                if elapsed + seg_sec >= seconds:
                    return ev.tick + int(round((seconds - elapsed) / sec_per_tick))
                elapsed += seg_sec
            else:
                return ev.tick + int(round((seconds - elapsed) / sec_per_tick))
        return 0

    def tick_to_sample(self, tick: int) -> int:
        return int(round(self.tick_to_seconds(tick) * self.sample_rate))

    def bar_range_to_samples(self, start_bar: int, end_bar: int) -> tuple[int, int]:
        t0, t1 = self.bar_range_to_ticks(start_bar, end_bar)
        return self.tick_to_sample(t0), self.tick_to_sample(t1)

    def bar_range_duration_samples(self, start_bar: int, end_bar: int) -> int:
        s0, s1 = self.bar_range_to_samples(start_bar, end_bar)
        return s1 - s0


def midi_to_abc_pitch(
    pitch: int,
    *,
    key: str = "C",
    bar_accidentals: dict[tuple[str, int], int] | None = None,
) -> str:
    """Convert MIDI pitch (0..127, C4=60) to ABC notation respecting `key` and per-bar accidentals."""
    canonical_key = normalize_abc_key(key)
    key_acc, fifths = _key_letter_accidentals(canonical_key)
    pc = pitch % 12

    # 1. Check diatonic pitch classes of the key signature
    diatonic_by_pc: dict[int, tuple[str, int]] = {}
    for letter, base_pc in _LETTER_NATURAL_PC.items():
        diatonic_by_pc[(base_pc + key_acc[letter]) % 12] = (letter, key_acc[letter])

    if pc in diatonic_by_pc:
        letter, target_acc = diatonic_by_pc[pc]
    elif pc in _PC_TO_NATURAL_LETTER:
        # Natural tone altered by key signature (e.g., F natural in K:G or B natural in K:F)
        letter, target_acc = _PC_TO_NATURAL_LETTER[pc], 0
    elif fifths < 0:
        letter, target_acc = _CHROMATIC_FLAT_SPELLING[pc]
    else:
        letter, target_acc = _CHROMATIC_SHARP_SPELLING[pc]

    octave = (pitch - target_acc) // 12 - 1
    default_acc = key_acc[letter]
    active_acc = bar_accidentals.get((letter, octave), default_acc) if bar_accidentals is not None else default_acc

    if target_acc == active_acc:
        accidental = ""
    elif target_acc == 0:
        accidental = "="
    elif target_acc == 1:
        accidental = "^"
    else:
        accidental = "_"

    if bar_accidentals is not None and target_acc != active_acc:
        bar_accidentals[(letter, octave)] = target_acc

    out_letter = letter
    if octave >= 5:
        out_letter = letter.lower()
        marks = "'" * (octave - 5)
    elif octave == 4:
        marks = ""
    else:
        marks = "," * (4 - octave)
    return f"{accidental}{out_letter}{marks}"


def _format_duration_units(units: int, token: str, *, is_rest: bool = False) -> str:
    """Split arbitrary 1/16th-unit counts into YuE2-supported ABC durations (1,2,3,4,6,8,12,16,24,32)."""
    supported = (32, 24, 16, 12, 8, 6, 4, 3, 2, 1)
    parts: list[str] = []
    remaining = units
    while remaining > 0:
        for d in supported:
            if d <= remaining:
                suffix = "" if d == 1 else str(d)
                parts.append(f"{token}{suffix}")
                remaining -= d
                break
    return ("" if is_rest else "-").join(parts)


def export_yue2_abc(
    beat_grid: BeatGrid,
    *,
    start_bar: int = 1,
    end_bar: int,
    vocal_notes: list[NoteEvent] | None = None,
    ins_notes: list[NoteEvent] | None = None,
    include_chords: bool = True,
) -> str:
    """Project master chords and monophonic Vocal/Ins lanes into YuE2's native ABC dialect (L:1/16)."""
    unit_ticks = beat_grid.ppq // 4  # 1/16 note
    ts0 = beat_grid.time_signature_at_bar(start_bar)
    bpm0 = int(round(beat_grid.grid.tempo_events[0].bpm))
    abc_key = normalize_abc_key(beat_grid.grid.key)
    lines = [
        "X:1",
        "T:",
        f"M:{ts0.numerator}/{ts0.denominator}",
        "L:1/16",
        f"Q:1/4={bpm0}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
        f"K:{abc_key}",
    ]
    chords_by_tick: dict[int, str] = {c.tick: c.symbol for c in beat_grid.grid.chords} if include_chords else {}

    def render_bar(bar: int, notes: list[NoteEvent], attach_chords: bool) -> str:
        t0, t1 = beat_grid.bar_range_to_ticks(bar, bar + 1)
        bar_units = max(1, (t1 - t0) // unit_ticks)
        # Filter monophonic notes overlapping this bar (take highest pitch if simultaneous).
        bar_notes = [n for n in notes if n.start_tick < t1 and n.end_tick > t0]
        bar_notes.sort(key=lambda n: (n.start_tick, -n.pitch))

        # Build chord map by slot
        slot_chords: dict[int, str] = {}
        if attach_chords:
            for tick, sym in chords_by_tick.items():
                if t0 <= tick < t1:
                    slot = (tick - t0) // unit_ticks
                    slot_chords[slot] = sym

        # Assign pitch per slot (with onset flag)
        slot_pitch: list[int | None] = [None] * bar_units
        slot_onset: list[bool] = [False] * bar_units
        for n in bar_notes:
            s_start = max(0, (n.start_tick - t0) // unit_ticks)
            s_end = min(bar_units, max(s_start + 1, (n.end_tick - t0 + unit_ticks - 1) // unit_ticks))
            if slot_pitch[s_start] is not None:
                continue
            slot_onset[s_start] = True
            for s in range(s_start, s_end):
                slot_pitch[s] = n.pitch

        if all(p is None for p in slot_pitch) and not slot_chords:
            return "Z"

        tokens: list[str] = []
        bar_accidentals: dict[tuple[str, int], int] = {}
        i = 0
        while i < bar_units:
            chord_prefix = f'"{slot_chords[i]}"' if i in slot_chords else ""
            p = slot_pitch[i]
            j = i + 1
            while j < bar_units and j not in slot_chords and slot_pitch[j] == p and not slot_onset[j]:
                j += 1
            dur = j - i
            if p is None:
                tokens.append(chord_prefix + _format_duration_units(dur, "z", is_rest=True))
            else:
                # If a chord split a held note, emit a tie from the previous token
                abc_pitch = midi_to_abc_pitch(p, key=abc_key, bar_accidentals=bar_accidentals)
                chunk = chord_prefix + _format_duration_units(dur, abc_pitch, is_rest=False)
                if i > 0 and not slot_onset[i] and slot_pitch[i - 1] == p and tokens:
                    tokens[-1] = tokens[-1] + "-"
                tokens.append(chunk)
            i = j
        return "".join(tokens)

    vocal_list = vocal_notes or []
    ins_list = ins_notes or []

    # Emit in groups of up to 4 bars (matching YuE2 native layout)
    section_starts = {s.start_bar: s.name.lower() for s in beat_grid.grid.sections}
    b = start_bar
    while b < end_bar:
        if b in section_starts:
            lines.append(f"% {section_starts[b]}")
        group_end = min(end_bar, b + 4)
        for sec_bar in sorted(section_starts):
            if b < sec_bar < group_end:
                group_end = sec_bar
                break
        v_bars = [render_bar(bar, vocal_list, attach_chords=include_chords) for bar in range(b, group_end)]
        i_bars = [render_bar(bar, ins_list, attach_chords=False) for bar in range(b, group_end)]
        lines.append("V: Vocal")
        lines.append("|".join(v_bars) + "|")
        lines.append("V: Ins")
        lines.append("|".join(i_bars) + "|")
        b = group_end

    return "\n".join(lines) + "\n"
