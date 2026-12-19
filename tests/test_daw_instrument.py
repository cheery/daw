"""Unit tests for the `daw-instrument` Stage 0 pipeline (guide synth, URMP pairing, eval, adapter)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from daw_adapters import default_registry
from daw_adapters.sfizz import write_midi_file
from daw_core import NoteEvent, Project, TempoEvent
from daw_core.store import write_audio_file
from daw_instrument.adapter import SuperInstrumentAdapter, infer_config_path_from_lora
from daw_instrument.dataset import (
    build_balanced_epoch_indices,
    build_disjoint_pairs,
    build_slakh_balanced_pairs,
    classify_slakh_program,
    discover_gtsinger_pairs,
    discover_guitarset_stems,
    discover_slakh_stems,
    discover_urmp_stems,
    instrument_family,
    load_notes_any,
    load_pairs_jsonl,
    parse_gtsinger_json,
    parse_guitarset_jams,
    parse_slakh_metadata_yaml,
    parse_urmp_notes_txt,
    render_pair_audio,
    save_pairs_jsonl,
    summarize_family_distribution,
)
from daw_instrument.eval import measure_chroma_fidelity, measure_pitch_fidelity
from daw_instrument.guide_synth import (
    GuideNote,
    extract_f0_rms,
    measure_polyphony,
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


def _write_vlq(val: int) -> bytes:
    buf = [val & 0x7F]
    val >>= 7
    while val:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(buf))


def _write_test_midi_with_cc64(path: Path) -> None:
    """Write a minimal SMF Type 0 MIDI (480 tpq, 120 BPM) with CC64 sustain pedal holding a rolled C-major triad."""
    import struct

    tpq = 480
    # Events: (tick, raw_bytes)
    events = [
        (0, bytes([0xFF, 0x51, 0x03, 0x07, 0xA1, 0x20])),  # 120 BPM (500,000 us/q)
        (0, bytes([0xB0, 64, 127])),                        # Sustain pedal DOWN
        (0, bytes([0x90, 60, 100])),                        # C4 on @ 0.0s
        (120, bytes([0x80, 60, 0])),                        # C4 off @ 0.125s (held by pedal!)
        (240, bytes([0x90, 64, 100])),                      # E4 on @ 0.25s
        (360, bytes([0x80, 64, 0])),                        # E4 off @ 0.375s (held by pedal!)
        (480, bytes([0x90, 67, 100])),                      # G4 on @ 0.50s
        (600, bytes([0x80, 67, 0])),                        # G4 off @ 0.625s (held by pedal!)
        (1920, bytes([0xB0, 64, 0])),                       # Sustain pedal UP @ 2.0s
        (1920, bytes([0xFF, 0x2F, 0x00])),                  # End of track
    ]
    trk = bytearray()
    prev_t = 0
    for t, payload in events:
        trk.extend(_write_vlq(t - prev_t))
        trk.extend(payload)
        prev_t = t
    hdr = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    body = b"MTrk" + struct.pack(">I", len(trk)) + bytes(trk)
    path.write_bytes(hdr + body)


def test_midi_sustain_pedal_polyphony_and_chroma_fidelity(tmp_path):
    mid_p = tmp_path / "sustain_triad.mid"
    _write_test_midi_with_cc64(mid_p)

    # With CC64 sustain: all 3 notes sustain to 2.0s -> 3 simultaneous voices!
    sustained_notes = parse_midi_file(mid_p, apply_sustain_pedal=True)
    assert len(sustained_notes) == 3
    assert [n.pitch for n in sustained_notes] == [60, 64, 67]
    assert all(abs(n.end_sec - 2.0) < 1e-3 for n in sustained_notes)
    poly_frac, max_v = measure_polyphony(sustained_notes, 0.0, 2.0)
    assert max_v == 3
    assert poly_frac > 0.75

    # Without CC64 sustain: notes remain non-overlapping staccato
    dry_notes = parse_midi_file(mid_p, apply_sustain_pedal=False)
    poly_dry, max_v_dry = measure_polyphony(dry_notes, 0.0, 2.0)
    assert max_v_dry == 1 and poly_dry == 0.0

    # Chroma fidelity distinguishes matching chords vs semitone-shifted wrong chords
    guide_cmaj = render_notes_to_guide(sustained_notes, 2.0, sample_rate=48000)
    shifted_notes = [GuideNote(n.start_sec, n.end_sec, n.pitch + 1, n.velocity) for n in sustained_notes]
    guide_dbmaj = render_notes_to_guide(shifted_notes, 2.0, sample_rate=48000)

    same_ch = measure_chroma_fidelity(guide_cmaj, guide_cmaj, 48000)
    diff_ch = measure_chroma_fidelity(guide_cmaj, guide_dbmaj, 48000)
    assert same_ch["chroma_cosine"] > 0.99
    assert same_ch["top_pc_in_guide_top4"] > 0.99
    assert diff_ch["chroma_cosine"] < 0.75


def test_slakh_discovery_poly_balanced_pairs_and_fast_slice(tmp_path):
    sr = 48000
    dur = 12.0
    t = np.arange(int(sr * dur), dtype=np.float32) / float(sr)

    # Verify program classification skips drums & SFX cleanly
    assert classify_slakh_program(0)[0] == "piano_ac"
    assert classify_slakh_program(4)[0] == "epiano"
    assert classify_slakh_program(30)[0] == "gtr_el_dist"
    assert classify_slakh_program(33)[0] == "bass_el"
    assert classify_slakh_program(38)[0] == "bass_synth"
    assert classify_slakh_program(81)[0] == "synth_lead"
    assert classify_slakh_program(89)[0] == "synth_pad"
    assert classify_slakh_program(0, is_drum=True) is None
    assert classify_slakh_program(120) is None

    # Create 4 clean train tracks + 1 omitted track that MUST be ignored
    for folder, tid in [
        ("train", "Track00001"),
        ("train", "Track00002"),
        ("train", "Track00003"),
        ("train", "Track00004"),
        ("omitted", "Track00099"),
    ]:
        tdir = tmp_path / folder / tid
        (tdir / "stems").mkdir(parents=True)
        (tdir / "MIDI").mkdir(parents=True)
        meta_yaml = (
            "stems:\n"
            "  S00:\n"
            "    audio_rendered: true\n"
            "    inst_class: Piano\n"
            "    integrated_loudness: -16.5\n"
            "    is_drum: false\n"
            "    midi_program_name: Acoustic Grand Piano\n"
            "    midi_saved: true\n"
            "    program_num: 0\n"
            "  S01:\n"
            "    audio_rendered: true\n"
            "    inst_class: Guitar\n"
            "    integrated_loudness: -14.0\n"
            "    is_drum: false\n"
            "    midi_program_name: Distortion Guitar\n"
            "    midi_saved: true\n"
            "    program_num: 30\n"
            "  S02:\n"
            "    audio_rendered: true\n"
            "    inst_class: Bass\n"
            "    integrated_loudness: -15.2\n"
            "    is_drum: false\n"
            "    midi_program_name: Electric Bass (finger)\n"
            "    midi_saved: true\n"
            "    program_num: 33\n"
            "  S03:\n"
            "    audio_rendered: true\n"
            "    inst_class: Drums\n"
            "    is_drum: true\n"
            "    midi_saved: true\n"
            "    program_num: 0\n"
            "  S04:\n"
            "    audio_rendered: false\n"
            "    inst_class: Synth Pad\n"
            "    is_drum: false\n"
            "    midi_saved: true\n"
            "    program_num: 89\n"
        )
        (tdir / "metadata.yaml").write_text(meta_yaml, encoding="utf-8")

        # S00: polyphonic 3-note chords piano FLAC + MIDI
        piano_notes = []
        for bar in range(6):
            tk = bar * 3840
            for idx_p, p in enumerate((60, 64, 67)):
                piano_notes.append(NoteEvent(id=f"p{bar}_{idx_p}", start_tick=tk, duration_ticks=3200, pitch=p, velocity=95))
        write_midi_file(tdir / "MIDI" / "S00.mid", piano_notes, ppq=960, tempo_events=[TempoEvent(tick=0, bpm=120.0)])
        sig_p = (0.20 * np.sin(2.0 * np.pi * 261.63 * t)).astype(np.float32)
        write_audio_file(tdir / "stems" / "S00.flac", np.stack([sig_p, sig_p], axis=-1), sr)

        # S01: monophonic distorted guitar lead FLAC + MIDI
        gtr_notes = [NoteEvent(id=f"g{i}", start_tick=i * 960, duration_ticks=800, pitch=64 + (i % 5), velocity=100) for i in range(22)]
        write_midi_file(tdir / "MIDI" / "S01.mid", gtr_notes, ppq=960, tempo_events=[TempoEvent(tick=0, bpm=120.0)])
        sig_g = (0.22 * np.sin(2.0 * np.pi * 329.63 * t)).astype(np.float32)
        write_audio_file(tdir / "stems" / "S01.flac", np.stack([sig_g, sig_g], axis=-1), sr)

        # S02: low bass E1/A1 FLAC + MIDI
        bass_notes = [NoteEvent(id=f"b{i}", start_tick=i * 960, duration_ticks=850, pitch=40 + (i % 4), velocity=105) for i in range(22)]
        write_midi_file(tdir / "MIDI" / "S02.mid", bass_notes, ppq=960, tempo_events=[TempoEvent(tick=0, bpm=120.0)])
        sig_b = (0.25 * np.sin(2.0 * np.pi * 82.41 * t)).astype(np.float32)
        write_audio_file(tdir / "stems" / "S02.flac", np.stack([sig_b, sig_b], axis=-1), sr)

        # S03: drum file (must be skipped by discovery!)
        write_midi_file(tdir / "MIDI" / "S03.mid", gtr_notes, ppq=960, tempo_events=[TempoEvent(tick=0, bpm=120.0)])
        write_audio_file(tdir / "stems" / "S03.flac", np.stack([sig_g, sig_g], axis=-1), sr)

    parsed_meta = parse_slakh_metadata_yaml(tmp_path / "train" / "Track00001" / "metadata.yaml")
    assert set(parsed_meta.keys()) == {"S00", "S01", "S02", "S03", "S04"}
    assert parsed_meta["S03"]["is_drum"] is True
    assert parsed_meta["S04"]["audio_rendered"] is False

    stems = discover_slakh_stems(tmp_path)
    # 4 non-omitted tracks x 3 melodic rendered stems = 12 stems
    assert len(stems) == 12
    assert all("Track00099" not in s.piece_id for s in stems)
    assert {s.instrument_code for s in stems} == {"piano_ac", "gtr_el_dist", "bass_el"}

    tr, va = build_slakh_balanced_pairs(
        stems,
        window_sec=10.0,
        hop_sec=5.0,
        ref_sec=6.0,
        max_pairs_per_class=2,
        val_fraction=0.25,
        seed=5,
    )
    assert len(tr) > 0 and len(va) > 0
    assert {p.piece_id for p in tr}.isdisjoint({p.piece_id for p in va})
    # Per-class cap enforced
    by_cls = {}
    for p in tr:
        by_cls[p.instrument_code] = by_cls.get(p.instrument_code, 0) + 1
    assert all(cnt <= 2 for cnt in by_cls.values())

    # Piano windows are tagged as polyphonic (3 simultaneous voices!)
    piano_pair = next(p for p in tr if p.instrument_code == "piano_ac")
    assert piano_pair.max_voices >= 3
    assert piano_pair.poly_fraction > 0.7

    tgt, guide, ref = render_pair_audio(piano_pair, sample_rate=48000)
    assert tgt.shape == (48000 * 10, 2) and guide.shape == tgt.shape
    if piano_pair.ref_audio_path is not None:
        assert ref is not None and len(ref) == 48000 * 6


def test_hierarchical_balanced_epoch_sampler():
    # Heavily imbalanced raw pool: 500 piano, 20 organ, 400 bass_el, 40 bass_synth, 30 gtr_el_dist, 40 voc_en
    codes = (
        ["piano_ac"] * 500
        + ["organ"] * 20
        + ["bass_el"] * 400
        + ["bass_synth"] * 40
        + ["gtr_el_dist"] * 30
        + ["voc_en"] * 40
    )
    raw_dist = summarize_family_distribution(codes)
    assert set(raw_dist.keys()) == {"keys", "bass", "guitar_el", "vocals"}

    bal_idx = build_balanced_epoch_indices(codes, epoch_size=600, balance_strength=0.75, seed=13)
    assert len(bal_idx) == 600
    bal_codes = [codes[i] for i in bal_idx]
    bal_fams: dict[str, int] = {}
    for c in bal_codes:
        f = instrument_family(c)
        bal_fams[f] = bal_fams.get(f, 0) + 1

    # Vocals and electric guitar (raw ~3-4%) must be boosted significantly (>15% each)
    assert bal_fams["vocals"] >= 90
    assert bal_fams["guitar_el"] >= 90
    # Keys and bass (raw ~45-50%) must not dominate
    assert bal_fams["keys"] <= 220
    assert bal_fams["bass"] <= 220

    # Rare organ (20 unique samples) should have 100% unique item coverage before repeating
    organ_all_indices = {i for i, c in enumerate(codes) if c == "organ"}
    organ_sampled_unique = {i for i in bal_idx if codes[i] == "organ"}
    assert organ_sampled_unique == organ_all_indices

    # balance_strength=0.0 returns an exact permutation when epoch_size == len(codes)
    unif = build_balanced_epoch_indices(codes, epoch_size=len(codes), balance_strength=0.0, seed=1)
    assert sorted(unif) == list(range(len(codes)))


def test_infer_config_path_from_lora(tmp_path):
    import json

    d2 = tmp_path / "lora_2b"
    d4 = tmp_path / "lora_4b"
    d2.mkdir()
    d4.mkdir()
    (d2 / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/opt/ACE-Step-1.5/checkpoints/acestep-v15-base"}))
    (d4 / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/opt/ACE-Step-1.5/checkpoints/acestep-v15-xl-base"}))
    assert infer_config_path_from_lora(d2) == "acestep-v15-base"
    assert infer_config_path_from_lora(d4) == "acestep-v15-xl-base"
    assert infer_config_path_from_lora(None) == "acestep-v15-base"


def test_prefix_inpaint_composite_and_adapter_wiring(tmp_path):
    import json
    import sys
    from daw_core import Grid, LyricEvent, NoteEvent, TrackIdentity
    from daw_core.protocols import GenerateRequest
    from daw_instrument.adapter import SuperInstrumentAdapter, prepare_prefix_composite

    sr = 48000
    t = np.arange(sr * 6, dtype=np.float32) / float(sr)
    tone = np.stack([0.2 * np.sin(2.0 * np.pi * 220.0 * t), 0.2 * np.sin(2.0 * np.pi * 220.0 * t)], axis=-1)
    silent = np.zeros((sr * 2, 2), dtype=np.float32)
    guide = np.zeros((sr * 4, 2), dtype=np.float32)

    pre_wav = tmp_path / "pre_roll.wav"
    sil_wav = tmp_path / "silent.wav"
    write_audio_file(pre_wav, tone, sr)
    write_audio_file(sil_wav, silent, sr)

    # Non-silent pre_roll caps to max_prefix_sec=3.0 (tail) and prepends cleanly
    comp, p_n, p_sec = prepare_prefix_composite(guide, pre_wav, sample_rate=sr, max_prefix_sec=3.0, take_tail=True)
    assert p_n == sr * 3
    assert abs(p_sec - 3.0) < 1e-4
    assert len(comp) == sr * 7

    # Silent prefix is ignored
    comp_s, p_ns, p_secs = prepare_prefix_composite(guide, sil_wav, sample_rate=sr, max_prefix_sec=3.0)
    assert p_ns == 0 and p_secs == 0.0 and len(comp_s) == len(guide)

    # Mock WorkerManager to inspect exact JSON payload for 4B XL vocals with pre_roll
    xl_lora = tmp_path / "xl_lora"
    xl_lora.mkdir()
    (xl_lora / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "/checkpoints/acestep-v15-xl-base"}), encoding="utf-8"
    )
    captured: list[dict] = []

    class _FakeWM:
        def run_once(self, spec, payload):
            captured.append(dict(payload))
            out_p = Path(payload["output_path"])
            write_audio_file(out_p, np.zeros((payload["target_samples"], 2), dtype=np.float32), sr)
            return {"ok": True, "audio_path": str(out_p), "metadata": {"mock": True}}

    adapter = SuperInstrumentAdapter(
        worker_manager=_FakeWM(),  # type: ignore[arg-type]
        python_executable=Path(sys.executable),
        default_lora_path=xl_lora,
    )
    req = GenerateRequest(
        track_id="vocals",
        role="lead_vocal",
        start_bar=5,
        end_bar=7,
        duration_samples=sr * 4,
        sample_rate=sr,
        grid=Grid(key="Am", tempo_events=[TempoEvent(tick=0, bpm=120.0)]),
        ppq=480,
        notes=[NoteEvent(id="n1", start_tick=4 * 1920, duration_ticks=960, pitch=69, velocity=96)],
        chords=[],
        lyrics=[LyricEvent(start_tick=4 * 1920, text="laulan yön yli")],
        identity=TrackIdentity(type="prompt", prompt="solo finnish female vocals"),
        context_audio={"pre_roll": pre_wav, "anchor": pre_wav},
        params={"prefix_max_sec": 2.5},
        seed=77,
    )
    res = adapter.generate(req)
    assert len(captured) == 1
    pl = captured[0]
    assert pl["config_path"] == "acestep-v15-xl-base"
    assert abs(pl["lora_scale"] - 0.82) < 1e-6       # Stage 5 4B XL vocal default!
    assert abs(pl["guidance_scale"] - 2.6) < 1e-6    # Stage 5 vocal CFG default!
    assert pl["steps"] == 32                         # Stage 5 vocal steps default!
    assert pl["prefix_samples"] == int(round(2.5 * sr))
    assert abs(pl["repainting_start"] - 2.5) < 1e-4
    assert abs(pl["repainting_end"] - 6.5) < 1e-4
    assert pl["bpm"] == 120
    assert res.params["prefix_inpaint"] is True

    # Opt-out via prefix_inpaint=False disables prefix prepending
    req_no = GenerateRequest(
        track_id="bass",
        role="bass",
        start_bar=5,
        end_bar=7,
        duration_samples=sr * 4,
        sample_rate=sr,
        grid=Grid(key="Am", tempo_events=[TempoEvent(tick=0, bpm=120.0)]),
        ppq=480,
        notes=[NoteEvent(id="n2", start_tick=4 * 1920, duration_ticks=960, pitch=45, velocity=96)],
        chords=[],
        lyrics=[],
        identity=TrackIdentity(type="prompt", prompt="solo analog bass"),
        context_audio={"pre_roll": pre_wav},
        params={"prefix_inpaint": False},
        seed=78,
    )
    res_no = adapter.generate(req_no)
    pl2 = captured[1]
    assert pl2["prefix_samples"] == 0
    assert pl2["repainting_start"] == 0.0
    assert abs(pl2["lora_scale"] - 1.0) < 1e-6       # Instrumental default!
    assert res_no.params["prefix_inpaint"] is False


def test_persistent_worker_reuse_and_turbo_defaults(tmp_path):
    """Verify WorkerManager.run_persistent reuses one warm PID and Turbo adapter defaults to 8 steps / CFG 1.0."""
    import json
    import sys
    from daw_core import Grid, NoteEvent, TempoEvent, TrackIdentity
    from daw_core.protocols import GenerateRequest
    from daw_core.store import write_audio_file
    from daw_core.worker import WorkerManager, WorkerSpec
    from daw_instrument.adapter import SuperInstrumentAdapter, infer_config_path_from_lora

    worker_py = tmp_path / "echo_serve.py"
    worker_py.write_text(
        "import json, os, sys\n"
        "count = 0\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    job = json.loads(line)\n"
        "    count += 1\n"
        "    print(json.dumps({'ok': True, 'pid': os.getpid(), 'count': count, 'val': job.get('v')}), flush=True)\n",
        encoding="utf-8",
    )
    wm = WorkerManager()
    try:
        spec = WorkerSpec(name="echo_test", command=[sys.executable, str(worker_py)], requires_gpu=True)
        r1 = wm.run_persistent(spec, {"v": 1})
        r2 = wm.run_persistent(spec, {"v": 2})
        assert r1["pid"] == r2["pid"]
        assert r1["count"] == 1 and r2["count"] == 2
    finally:
        wm.close()

    # Turbo LoRA auto-detection sets 8 steps, shift=3.0, CFG=1.0
    turbo_lora = tmp_path / "stage2_turbo_super"
    turbo_lora.mkdir()
    (turbo_lora / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "/vol/checkpoints/acestep-v15-turbo", "r": 32}),
        encoding="utf-8",
    )
    assert infer_config_path_from_lora(turbo_lora) == "acestep-v15-turbo"

    captured: list[dict] = []

    class _FakeWM:
        def run_once(self, spec, payload):
            captured.append(dict(payload))
            out_p = Path(payload["output_path"])
            write_audio_file(out_p, np.zeros((payload["target_samples"], 2), dtype=np.float32), 48000)
            return {"ok": True, "audio_path": str(out_p), "metadata": {"mock": True}}

    adapter = SuperInstrumentAdapter(
        worker_manager=_FakeWM(),  # type: ignore[arg-type]
        python_executable=Path(sys.executable),
        default_lora_path=turbo_lora,
    )
    req = GenerateRequest(
        track_id="lead",
        role="synth",
        start_bar=1,
        end_bar=5,
        duration_samples=48000 * 8,
        sample_rate=48000,
        grid=Grid(key="Am", tempo_events=[TempoEvent(tick=0, bpm=120.0)]),
        ppq=480,
        notes=[NoteEvent(id="n1", start_tick=0, duration_ticks=960, pitch=69, velocity=96)],
        chords=[],
        lyrics=[],
        identity=TrackIdentity(type="prompt", prompt="solo analog synth lead"),
        context_audio={},
        params={},
        seed=9,
    )
    res = adapter.generate(req)
    assert len(captured) == 1
    assert captured[0]["config_path"] == "acestep-v15-turbo"
    assert captured[0]["steps"] == 8
    assert abs(captured[0]["guidance_scale"] - 1.0) < 1e-6
    assert abs(captured[0]["shift"] - 3.0) < 1e-6
    assert res.params["steps"] == 8


def test_finnish_speech_f0_notes_and_dataset_discovery(tmp_path):
    """Verify F0->quantized notes guide synthesis and Finnish speech dataset pairing."""
    import json
    from daw_core.store import write_audio_file
    from daw_instrument.dataset import (
        discover_finnish_speech_pairs,
        instrument_family,
        render_pair_audio,
    )
    from daw_instrument.guide_synth import extract_f0_rms, f0_rms_to_quantized_notes

    assert instrument_family("voc_fi_speech") == "finnish_vocal"

    sr = 24000
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    # 2s @ A3 (220 Hz) + 2s @ D4 (293.66 Hz)
    sig = np.where(t < 2.0, 0.25 * np.sin(2 * np.pi * 220.0 * t), 0.25 * np.sin(2 * np.pi * 293.66 * t)).astype(np.float32)
    f0, rms = extract_f0_rms(sig, sr, hop_sec=0.02, fmin=65.0, fmax=500.0)
    q_notes = f0_rms_to_quantized_notes(f0, rms, hop_sec=0.02)
    pitches = {n.pitch for n in q_notes}
    assert 57 in pitches and 62 in pitches  # A3 and D4!

    fi_root = tmp_path / "finnish_speech"
    fi_root.mkdir()
    recs = []
    for i in range(6):
        wp = fi_root / f"utt_{i}.wav"
        write_audio_file(wp, np.stack([sig, sig], axis=-1), sr)
        recs.append({
            "id": f"u{i}",
            "wav_path": str(wp),
            "text": "Kaktus lahjana ja suosikkikonvehtini kadonneet.",
            "duration_sec": 4.0,
            "speaker_id": f"spk_{i % 2}",
            "gender": "male" if i % 2 == 0 else "female",
            "source": "fleurs" if i < 4 else "css10",
        })
    (fi_root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    tr, va = discover_finnish_speech_pairs(fi_root, max_train_pairs=10, val_fraction=0.25, f0_notes_fraction=0.5, seed=7)
    assert len(tr) >= 3 and len(va) >= 1
    assert all(p.vocal_language == "fi" and p.instrument_code == "voc_fi_speech" for p in tr + va)
    # Render both f0 and f0_notes guides cleanly
    for mode in ("f0", "f0_notes"):
        p0 = tr[0]
        p0.guide_mode = mode
        tgt, g, _ref = render_pair_audio(p0, sample_rate=48000)
        assert len(tgt) == len(g) and len(g) > 48000 * 3
        assert float(np.max(np.abs(g))) > 0.05


def test_stage4_gap_bridged_legato_finnish_guides(tmp_path):
    """Verify Stage 4 consonant gap-bridging (`bridge_f0_rms_gaps` & `f0_rms_to_legato_phrase_notes`)
    bridges short unvoiced consonant gaps (<= 160ms) while preserving genuine breath pauses (> 300ms)."""
    import json
    from daw_core.store import write_audio_file
    from daw_instrument.dataset import discover_finnish_speech_pairs, render_pair_audio
    from daw_instrument.guide_synth import (
        bridge_f0_rms_gaps,
        f0_rms_to_legato_phrase_notes,
    )

    hop = 0.02
    n_frames = 150  # 3.0s
    f0 = np.zeros(n_frames, dtype=np.float32)
    rms = np.zeros(n_frames, dtype=np.float32)
    # Phrase 1: voiced [10..30) @ 220 Hz, 100ms voiceless geminate gap [30..35), voiced [35..60) @ 261.6 Hz
    f0[10:30] = 220.0
    rms[10:30] = 0.4
    f0[35:60] = 261.63
    rms[35:60] = 0.4
    # Genuine 400ms breath rest [60..80), then Phrase 2 [80..120) @ 293.66 Hz
    f0[80:120] = 293.66
    rms[80:120] = 0.4

    bf0, brms = bridge_f0_rms_gaps(f0, rms, hop_sec=hop, max_gap_sec=0.16)
    # Short 100ms consonant gap [30..35) MUST be bridged!
    assert np.all(bf0[30:35] > 200.0)
    assert np.all(brms[30:35] > 0.2)
    # Long 400ms breath rest [60..80) MUST remain unvoiced/silent!
    assert np.all(bf0[60:80] == 0.0)

    l_notes = f0_rms_to_legato_phrase_notes(f0, rms, hop_sec=hop, max_gap_sec=0.16)
    assert len(l_notes) >= 2
    # Phrase 1 notes must touch seamlessly (no 100ms gap inside Phrase 1!)
    p1_notes = [n for n in l_notes if n.end_sec <= 1.25]
    assert len(p1_notes) >= 2
    for a, b in zip(p1_notes, p1_notes[1:]):
        assert abs(b.start_sec - a.end_sec) < 1e-3
    # Breath rest around 1.20..1.60 must stay open!
    p2_notes = [n for n in l_notes if n.start_sec >= 1.50]
    assert len(p2_notes) >= 1
    assert p2_notes[0].start_sec - p1_notes[-1].end_sec >= 0.30

    # End-to-end Stage 4 discovery + rendering of f0_legato_notes & f0_legato
    sr = 24000
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    sig = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    # Punch a 100ms voiceless consonant gap at 1.5..1.6s
    sig[int(1.5 * sr) : int(1.6 * sr)] = 0.0
    fi_root = tmp_path / "fi_s4"
    fi_root.mkdir()
    recs = []
    for i in range(12):
        wp = fi_root / f"u{i}.wav"
        write_audio_file(wp, np.stack([sig, sig], axis=-1), sr)
        recs.append({
            "id": f"u{i}",
            "wav_path": str(wp),
            "text": "Suosikkikonvehtini sotien hulluuteen kadonneet.",
            "duration_sec": 4.0,
            "speaker_id": f"spk_{i % 3}",
            "gender": "male" if i % 2 == 0 else "female",
            "source": "fleurs",
        })
    (fi_root / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    tr, va = discover_finnish_speech_pairs(
        fi_root,
        max_train_pairs=12,
        val_fraction=0.25,
        legato_notes_fraction=0.65,
        legato_f0_fraction=0.20,
        f0_notes_fraction=0.15,
        neutral_vocal_tag_fraction=0.35,
        seed=104,
    )
    modes = {p.guide_mode for p in tr + va}
    assert "f0_legato_notes" in modes
    assert any(p.lyrics.startswith("[Verse]\n") for p in tr + va)
    for mode in ("f0_legato_notes", "f0_legato"):
        p0 = tr[0]
        p0.guide_mode = mode
        tgt, g, _ref = render_pair_audio(p0, sample_rate=48000)
        assert len(tgt) == len(g) and float(np.max(np.abs(g))) > 0.05
