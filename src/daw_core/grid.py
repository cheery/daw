"""Beat-synchronous musical grid math and native YuE2 ABC projection."""
from __future__ import annotations

from dataclasses import dataclass
from .schema import Grid, NoteEvent, ChordEvent, TimeSignature

_NOTE_NAMES_SHARP = ["C", "^C", "D", "^D", "E", "F", "^F", "G", "^G", "A", "^A", "B"]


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


def midi_to_abc_pitch(pitch: int) -> str:
    """Convert MIDI pitch (0..127, C4=60) to ABC notation in K:C."""
    octave = (pitch // 12) - 1  # C4 -> octave 4
    name = _NOTE_NAMES_SHARP[pitch % 12]
    accidental = name[:-1]
    letter = name[-1]
    if octave >= 5:
        letter = letter.lower()
        marks = "'" * (octave - 5)
    elif octave == 4:
        marks = ""
    else:
        marks = "," * (4 - octave)
    return f"{accidental}{letter}{marks}"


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
    lines = [
        "X:1",
        "T:",
        f"M:{ts0.numerator}/{ts0.denominator}",
        "L:1/16",
        f"Q:1/4={bpm0}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
        "K:C",
    ]
    chords_by_tick: dict[int, str] = {c.tick: c.symbol for c in beat_grid.grid.chords} if include_chords else {}

    def render_bar(bar: int, notes: list[NoteEvent], attach_chords: bool) -> str:
        t0, t1 = beat_grid.bar_range_to_ticks(bar, bar + 1)
        bar_units = max(1, (t1 - t0) // unit_ticks)
        # Filter monophonic notes overlapping this bar (take highest pitch if simultaneous).
        bar_notes = [n for n in notes if n.start_tick < t1 and n.end_tick > t0]
        bar_notes.sort(key=lambda n: (n.start_tick, -n.pitch))

        # Quantize events onto 1/16th grid inside this bar.
        grid_slots: list[tuple[str | None, int | None, bool]] = []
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
                abc_pitch = midi_to_abc_pitch(p)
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
