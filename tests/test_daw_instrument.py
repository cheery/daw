"""Unit tests for the `daw-instrument` Stage 0 pipeline (guide synth, URMP pairing, eval, adapter)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from daw_adapters import default_registry
from daw_adapters.sfizz import write_midi_file
from daw_core import NoteEvent, Project, TempoEvent
from daw_core.store import write_audio_file
from daw_instrument.adapter import SuperInstrumentAdapter
from daw_instrument.dataset import (
    build_disjoint_pairs,
    discover_gtsinger_pairs,
    discover_guitarset_stems,
    discover_urmp_stems,
    load_notes_any,
    load_pairs_jsonl,
    parse_gtsinger_json,
    parse_guitarset_jams,
    parse_urmp_notes_txt,
    render_pair_audio,
    save_pairs_jsonl,
)
from daw_instrument.eval import measure_pitch_fidelity
from daw_instrument.guide_synth import (
    GuideNote,
    extract_f0_rms,
    midi_pitch_to_hz,
    parse_midi_file,
    render_f0_rms_to_guide,
    render_midi_file_to_guide,
    render_notes_to_guide,
)


def test_guide_synth_midi_parse_determinism_and_exact_pitch(tmp_path):
    # Write a real SMF MIDI file via daw_adapters.sfizz and parse it back
    midi_path = tmp_path / "melody.mid"
    # 120 BPM, ppq=960 -> 1 beat = 0.5s
    daw_notes = [
        NoteEvent(id="n1", start_tick=0, duration_ticks=960, pitch=69, velocity=100),     # A4 (440 Hz) 0.0..0.5s
        NoteEvent(id="n2", start_tick=960, duration_ticks=960, pitch=76, velocity=90),    # E5 (659.25 Hz) 0.5..1.0s
        NoteEvent(id="n3", start_tick=1920, duration_ticks=1920, pitch=60, velocity=110), # C4 (261.63 Hz) 1.0..2.0s
    ]
    write_midi_file(midi_path, daw_notes, ppq=960, tempo_events=[TempoEvent(tick=0, bpm=120.0)])

    parsed = parse_midi_file(midi_path)
    assert len(parsed) == 3
    assert [n.pitch for n in parsed] == [69, 76, 60]
    assert abs(parsed[0].start_sec - 0.0) < 1e-3 and abs(parsed[0].end_sec - 0.5) < 1e-3
    assert abs(parsed[2].start_sec - 1.0) < 1e-3 and abs(parsed[2].end_sec - 2.0) < 1e-3

    # Deterministic guide synthesis
    g1 = render_midi_file_to_guide(midi_path, duration_sec=2.0, sample_rate=48000)
    g2 = render_midi_file_to_guide(midi_path, duration_sec=2.0, sample_rate=48000)
    assert g1.shape == (96000, 2)
    assert np.array_equal(g1, g2)
    assert float(np.max(np.abs(g1))) <= 0.90

    # F0 tracker recovers exact MIDI pitches within <15 cents
    f0, rms = extract_f0_rms(g1, 48000)
    # Sample mid-note frames (0.25s -> frame 12, 0.75s -> frame 37, 1.5s -> frame 75)
    for frame_idx, expected_midi in [(12, 69), (37, 76), (75, 60)]:
        err_cents = abs(1200.0 * math.log2(f0[frame_idx] / midi_pitch_to_hz(expected_midi)))
        assert err_cents < 15.0, f"Expected MIDI {expected_midi}, got {f0[frame_idx]:.1f}Hz (err={err_cents:.1f}c)"

    # F0+RMS continuous resynthesis preserves pitch fidelity
    resynth = render_f0_rms_to_guide(f0, rms, hop_sec=0.02, duration_sec=2.0, sample_rate=48000)
    assert resynth.shape == (96000, 2)
    fid = measure_pitch_fidelity(g1, resynth, 48000)
    assert fid["within_1_semitone"] > 0.95
    assert fid["median_cents_err"] < 15.0


def test_urmp_discovery_and_strict_disjoint_reference_pairing(tmp_path):
    sr = 48000
    dur = 20.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)

    # Create 4 synthetic URMP pieces with violin (vn) and trumpet (tpt)
    for idx, piece_name in enumerate(["01_PieceA_vn_tpt", "02_PieceB_vn_tpt", "03_PieceC_vn_tpt", "04_PieceD_vn_tpt"], 1):
        pdir = tmp_path / piece_name
        pdir.mkdir()
        for track_idx, (inst, base_midi) in enumerate([("vn", 69 + idx), ("tpt", 60 + idx)], 1):
            wav_p = pdir / f"AuSep_{track_idx}_{inst}_{piece_name.split('_', 1)[1]}.wav"
            txt_p = pdir / f"Notes_{track_idx}_{inst}_{piece_name.split('_', 1)[1]}.txt"
            hz = midi_pitch_to_hz(base_midi)
            sig = (0.25 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)
            write_audio_file(wav_p, np.stack([sig, sig], axis=-1), sr)
            lines = [f"{s:.2f}\t{hz:.2f}\t0.90" for s in range(0, 19)]
            txt_p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    stems = discover_urmp_stems(tmp_path)
    assert len(stems) == 8
    assert {s.instrument_code for s in stems} == {"vn", "tpt"}

    notes_sample = parse_urmp_notes_txt(stems[0].notes_path)
    assert len(notes_sample) == 19

    train_pairs, val_pairs = build_disjoint_pairs(
        stems, window_sec=10.0, hop_sec=5.0, ref_sec=6.0, val_fraction=0.25, seed=7
    )
    assert len(train_pairs) > 0 and len(val_pairs) > 0

    # Strict piece-level split (ZERO piece leakage between train and val)
    train_pieces = {p.piece_id for p in train_pairs}
    val_pieces = {p.piece_id for p in val_pairs}
    assert train_pieces.isdisjoint(val_pieces)

    # Every pair with a reference audio MUST be strictly disjoint from its target window
    for pair in train_pairs + val_pairs:
        if pair.ref_audio_path is not None:
            same_file = Path(pair.ref_audio_path).resolve() == Path(pair.target_audio_path).resolve()
            if same_file:
                assert (pair.ref_end_sec <= pair.target_start_sec) or (pair.ref_start_sec >= pair.target_end_sec)

    # JSONL roundtrip + materializing pair audio
    jsonl_p = tmp_path / "pairs.jsonl"
    save_pairs_jsonl(train_pairs, jsonl_p)
    reloaded = load_pairs_jsonl(jsonl_p)
    assert len(reloaded) == len(train_pairs)

    target_arr, guide_arr, ref_arr = render_pair_audio(reloaded[0], sample_rate=48000)
    assert target_arr.shape == guide_arr.shape
    assert target_arr.shape[0] == 48000 * 10
    if reloaded[0].ref_audio_path is not None:
        assert ref_arr is not None and len(ref_arr) == 48000 * 6


def test_super_instrument_adapter_guide_only_in_daw_core(tmp_path):
    reg = default_registry()
    reg.register_generator(SuperInstrumentAdapter(backend="guide_only"))

    proj = Project.init(tmp_path / "super-test.daw", name="Super Test", bpm=120.0, key="Am", registry=reg)
    proj.add_track("violin", "Solo Violin", role="strings", adapter="super_instrument")
    proj.edit_symbolic(
        "violin",
        1,
        3,
        notes=[
            NoteEvent(id="v1", start_tick=0, duration_ticks=960, pitch=69, velocity=100),
            NoteEvent(id="v2", start_tick=960, duration_ticks=960, pitch=72, velocity=100),
            NoteEvent(id="v3", start_tick=1920, duration_ticks=1920, pitch=76, velocity=100),
        ],
    )
    take = proj.render_region("violin", 1, 3, seed=42)
    assert take.adapter == "super_instrument"
    audio = proj.assemble_track_audio(proj.data.get_track("violin"), 1, 3)
    assert audio.shape == (48000 * 4, 2)
    assert float(np.max(np.abs(audio))) > 0.1


def test_gtsinger_json_and_disjoint_vocal_pairs(tmp_path):
    import json

    sr = 48000
    dur = 5.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)

    # Create 3 songs for 1 English Alto singer
    for s_idx, song in enumerate(["SongA", "SongB", "SongC"]):
        udir = tmp_path / "English" / "EN-Alto-1" / "Vibrato" / song / "Control_Group"
        udir.mkdir(parents=True)
        for u_idx in range(2):
            wav_p = udir / f"{u_idx:04d}.wav"
            json_p = udir / f"{u_idx:04d}.json"
            hz = midi_pitch_to_hz(64 + s_idx + u_idx)
            sig = (0.25 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)
            write_audio_file(wav_p, np.stack([sig, sig], axis=-1), sr)
            data = [
                {"word": "<AP>", "note": [0], "note_start": [0.0], "note_end": [0.2], "singing_method": "pop"},
                {"word": "north", "note": [64 + s_idx, 67 + s_idx], "note_start": [0.2, 1.0], "note_end": [1.0, 2.0], "singing_method": "pop"},
                {"word": "wind", "note": [69 + s_idx], "note_start": [2.0], "note_end": [3.5], "singing_method": "pop"},
                {"word": "sea", "note": [67 + s_idx], "note_start": [3.5], "note_end": [4.8], "singing_method": "pop"},
            ]
            json_p.write_text(json.dumps(data), encoding="utf-8")

    notes, lyrics, meta = parse_gtsinger_json(
        tmp_path / "English" / "EN-Alto-1" / "Vibrato" / "SongA" / "Control_Group" / "0000.json"
    )
    assert len(notes) == 4
    assert lyrics == "[Verse]\nnorth wind sea"
    assert meta["singing_method"] == "pop"
    assert len(load_notes_any(tmp_path / "English" / "EN-Alto-1" / "Vibrato" / "SongA" / "Control_Group" / "0000.json")) == 4

    tr, va = discover_gtsinger_pairs(tmp_path, languages=("English",), max_pairs_per_singer=50, f0_guide_fraction=0.5, seed=11)
    assert len(tr) > 0 and len(va) > 0
    # Zero song leakage between train and val
    assert {p.piece_id for p in tr}.isdisjoint({p.piece_id for p in va})
    assert all(p.vocal_language == "en" and "north wind sea" in p.lyrics for p in tr + va)
    assert any(p.guide_mode == "f0" for p in tr) and any(p.guide_mode == "midi" for p in tr)

    # Verify both MIDI and F0 guide synthesis work cleanly
    for mode in ("midi", "f0"):
        sample = next(p for p in tr if p.guide_mode == mode)
        tgt, guide, ref = render_pair_audio(sample, sample_rate=48000)
        assert tgt.shape == guide.shape and len(tgt) == 48000 * 5
        if sample.ref_audio_path is not None:
            assert Path(sample.ref_audio_path).resolve() != Path(sample.target_audio_path).resolve()
            assert ref is not None and len(ref) > 0


def test_guitarset_jams_and_discovery(tmp_path):
    import json

    sr = 48000
    dur = 12.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)
    aud_dir = tmp_path / "audio_mono-mic"
    ann_dir = tmp_path / "annotation"
    aud_dir.mkdir()
    ann_dir.mkdir()

    for idx, stem_name in enumerate(["00_BN1-129-Eb_solo", "01_SS1-100-C#_comp", "02_Funk1-114-Ab_solo", "03_Rock1-130-A_comp"]):
        wav_p = aud_dir / f"{stem_name}_mic.wav"
        jams_p = ann_dir / f"{stem_name}.jams"
        hz = midi_pitch_to_hz(55 + idx * 2)
        sig = (0.25 * np.sin(2.0 * np.pi * hz * t)).astype(np.float32)
        write_audio_file(wav_p, np.stack([sig, sig], axis=-1), sr)
        jams_obj = {
            "annotations": [
                {
                    "namespace": "note_midi",
                    "data": [
                        {"time": float(s), "duration": 0.8, "value": float(55 + idx * 2 + (s % 3))}
                        for s in range(0, 11)
                    ],
                }
            ]
        }
        jams_p.write_text(json.dumps(jams_obj), encoding="utf-8")

    parsed = parse_guitarset_jams(ann_dir / "00_BN1-129-Eb_solo.jams")
    assert len(parsed) == 11
    stems = discover_guitarset_stems(tmp_path)
    assert len(stems) == 4
    assert all(s.instrument_code == "gtr_ac" for s in stems)
    tr, va = build_disjoint_pairs(stems, window_sec=10.0, hop_sec=5.0, ref_sec=6.0, val_fraction=0.25, seed=3)
    assert len(tr) > 0 and len(va) > 0
    assert {p.piece_id for p in tr}.isdisjoint({p.piece_id for p in va})
