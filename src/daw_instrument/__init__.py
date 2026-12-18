"""daw-instrument — ACE-Step 1.5 LoRA Super-Instrument subproject (Timbre + Control disentanglement)."""
from __future__ import annotations

SUPER_INSTRUMENT_INSTRUCTION = (
    "Perform ONLY the single target instrument or voice following the exact pitch and timing of the control guide:"
)

from .guide_synth import (  # noqa: E402
    GuideNote,
    extract_f0_rms,
    measure_polyphony,
    notes_from_daw_events,
    parse_midi_file,
    render_f0_rms_to_guide,
    render_midi_file_to_guide,
    render_notes_to_guide,
)

__all__ = [
    "SUPER_INSTRUMENT_INSTRUCTION",
    "GuideNote",
    "extract_f0_rms",
    "measure_polyphony",
    "notes_from_daw_events",
    "parse_midi_file",
    "render_f0_rms_to_guide",
    "render_midi_file_to_guide",
    "render_notes_to_guide",
]
