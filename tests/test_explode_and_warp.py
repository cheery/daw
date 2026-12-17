"""Tests for beat-warping, timbre anchor extraction, Separator/Transcriber workers, and Project.explode_mix()."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from daw_adapters import SeparatorAdapter, TranscriberAdapter, default_registry
from daw_cli.main import main as cli_main
from daw_core import AnalyzeRequest, NoteEvent, Project, WorkerError
from daw_core.audio import extract_timbre_anchor, time_stretch, warp_to_beat_map, warp_to_grid
from daw_core.graph import load_symbolic_lane
from daw_core.store import read_audio_file, write_audio_file
from daw_mcp.server import DawMCPServer


def _sine_stereo(freq: float, duration_sec: float, sr: int = 48000, amp: float = 0.3) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * math.pi * freq * t)).astype(np.float32)
    return np.stack([sig, sig], axis=-1)


def _peak_freq(mono: np.ndarray, sr: int) -> float:
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sr))
    return float(freqs[int(np.argmax(spec))])


def _make_multiband_mix(duration_sec: float, sr: int = 48000, bpm: float = 120.0) -> np.ndarray:
    """Create a stereo mix with bass (110 Hz), center vocal (440 Hz), stereo side keys (660 Hz), and high clicks."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)

    # Bass note changes every 2 beats: A2 (110 Hz) -> C3 (130.81 Hz) -> D3 (146.83 Hz) -> E3 (164.81 Hz)
    beat_sec = 60.0 / bpm
    bass = np.zeros(n, dtype=np.float32)
    bass_freqs = [110.0, 130.81, 146.83, 164.81]
    seg_n = max(1, int(round(2.0 * beat_sec * sr)))
    for i in range(0, n, seg_n):
        f = bass_freqs[(i // seg_n) % len(bass_freqs)]
        end = min(n, i + seg_n)
        bass[i:end] = 0.25 * np.sin(2.0 * math.pi * f * t[i:end])

    # Center-panned vocal tone (440 Hz)
    vocal = (0.20 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)

    # Side-panned keys (opposite polarity L/R at 660 Hz)
    keys = (0.15 * np.sin(2.0 * math.pi * 660.0 * t)).astype(np.float32)

    # High-frequency transient pulses on every beat (6000 Hz bursts)
    drums = np.zeros(n, dtype=np.float32)
    beat_samples = int(round(beat_sec * sr))
    burst_len = int(0.03 * sr)
    for pos in range(0, n, beat_samples):
        end = min(n, pos + burst_len)
        env = np.exp(-np.linspace(0.0, 6.0, end - pos, dtype=np.float32))
        drums[pos:end] = 0.25 * env * np.sin(2.0 * math.pi * 6000.0 * t[pos:end])

    left = bass + vocal + keys + drums
    right = bass + vocal - keys + drums
    return np.clip(np.stack([left, right], axis=-1), -1.0, 1.0).astype(np.float32)


def test_time_stretch_preserves_pitch_and_exact_length():
    sr = 48000
    tone = _sine_stereo(440.0, duration_sec=2.0, sr=sr)

    # Stretch faster by 1.25x -> 1.6s exact (76800 samples) using auto (ffmpeg rubberband/atempo)
    stretched = time_stretch(tone, sr, 1.25, backend="auto")
    assert stretched.shape == (int(round(len(tone) / 1.25)), 2)
    # Trim edges and verify pitch stayed at 440 Hz (pitch-preserving time-stretch)
    mid = stretched[4800:-4800, 0]
    assert _peak_freq(mid, sr) == pytest.approx(440.0, rel=0.03)

    # Verify linear fallback also produces exact length
    lin = time_stretch(tone, sr, 0.8, backend="linear")
    assert lin.shape == (int(round(len(tone) / 0.8)), 2)


def test_warp_to_beat_map_and_grid():
    sr = 48000
    audio = _make_multiband_mix(duration_sec=2.2, sr=sr, bpm=115.0)
    warped = warp_to_beat_map(
        audio,
        sr,
        source_beats_sec=[0.0, 0.55, 1.05, 1.60, 2.10],
        target_beats_sec=[0.0, 0.50, 1.00, 1.50, 2.00],
        backend="ffmpeg_atempo",
    )
    assert warped.shape == (2 * sr, 2)
    assert np.all(np.isfinite(warped))

    grid_warped = warp_to_grid(audio, sr, source_bpm=115.0, target_bpm=120.0, target_samples=2 * sr)
    assert grid_warped.shape == (2 * sr, 2)


def test_extract_timbre_anchor_picks_energetic_window():
    sr = 48000
    silence = np.zeros((4 * sr, 2), dtype=np.float32)
    active = _sine_stereo(330.0, duration_sec=10.0, sr=sr, amp=0.4)
    full = np.concatenate([silence, active, silence], axis=0)  # 18 s total, active in [4s, 14s]

    anchor, start_sec, end_sec = extract_timbre_anchor(full, sr, target_sec=9.0)
    assert len(anchor) == 9 * sr
    assert 3.5 <= start_sec <= 5.5
    assert end_sec == pytest.approx(start_sec + 9.0)


def test_separator_and_transcriber_workers_dsp(tmp_path):
    sr = 48000
    mix = _make_multiband_mix(duration_sec=4.0, sr=sr, bpm=120.0)
    mix_path = tmp_path / "mix.wav"
    write_audio_file(mix_path, mix, sr)

    sep = SeparatorAdapter(backend="dsp")
    sep_res = sep.analyze(AnalyzeRequest(audio_path=mix_path, tasks=["stems"], params={"output_dir": str(tmp_path / "stems")}))
    assert set(sep_res.stems.keys()) == {"lead_vocal", "drums", "bass", "keys", "other"}

    # Stems should reconstruct the original mix cleanly (zero-phase FFT split)
    reconstructed = np.zeros_like(mix)
    for stem_path in sep_res.stems.values():
        arr, stem_sr = read_audio_file(stem_path, target_sr=sr)
        assert stem_sr == sr
        assert len(arr) == len(mix)
        reconstructed += arr
    max_err = float(np.max(np.abs(mix - reconstructed)))
    assert max_err < 1e-3

    # Transcriber DSP detects bass MIDI pitches & BPM
    trans = TranscriberAdapter(backend="dsp")
    bass_res = trans.analyze(
        AnalyzeRequest(
            audio_path=sep_res.stems["bass"],
            tasks=["beats", "notes", "chords"],
            params={"bpm": 120.0, "role": "bass"},
        )
    )
    assert bass_res.bpm is not None and 60.0 <= bass_res.bpm <= 180.0
    pitches = {n.pitch for n in bass_res.notes}
    # Bass played A2(45), C3(48), D3(50), E3(52)
    assert {45, 48, 50, 52}.issubset(pitches)


def test_separator_auto_fails_loudly_without_ml_backend(tmp_path):
    mix_path = tmp_path / "tiny.wav"
    write_audio_file(mix_path, _sine_stereo(220.0, 0.5), 48000)
    sep = SeparatorAdapter(python_executable=sys.executable, backend="auto", allow_dsp_fallback=False)
    with pytest.raises(WorkerError, match="audio-separator"):
        sep.analyze(AnalyzeRequest(audio_path=mix_path, tasks=["stems"]))


def test_explode_mix_preserves_pinned_bars_extracts_anchors_and_transcribes(tmp_path):
    sr = 48000
    proj = Project.init(tmp_path / "explode.daw", name="Explode Test", bpm=120.0, key="A", registry=default_registry())

    # 1. Ingest a 4-bar pinned keys seed on bars 1..5 (8 seconds at 120 BPM)
    seed_wav = tmp_path / "seed_keys.wav"
    seed_audio = _sine_stereo(523.25, duration_sec=8.0, sr=sr, amp=0.35)
    write_audio_file(seed_wav, seed_audio, sr)
    proj.ingest_audio_seed(seed_wav, track_id="keys", name="Seed Keys", role="keys", start_bar=1, end_bar=5, pin=True)
    keys_seed_before = proj.assemble_track_audio(proj.data.get_track("keys"), 1, 5)
    seed_identity_before = proj.data.get_track("keys").identity.to_dict()

    # 2. Create a 12-bar draft mix (24s at 120 BPM, slightly drifted to 25.0s -> tests beat-warping!)
    draft_mix_wav = tmp_path / "draft_mix.wav"
    draft_audio = _make_multiband_mix(duration_sec=25.0, sr=sr, bpm=115.2)
    write_audio_file(draft_mix_wav, draft_audio, sr)

    report = proj.explode_mix(
        audio_path=draft_mix_wav,
        start_bar=1,
        end_bar=13,
        separator_params={"backend": "dsp"},
        transcriber_params={"backend": "dsp"},
        warp_to_grid_enabled=True,
        transcribe=True,
        extract_anchors=True,
        anchor_sec=9.0,
        update_chords=True,
    )
    proj.save()

    assert report["bars"] == [1, 13]
    assert report["warped"] is True
    assert set(report["stems"].keys()) == {"lead_vocal", "drums", "bass", "keys", "other"}

    # Pinned keys bars 1..5 must be BIT-IDENTICAL and its clip split so exploded keys only occupies bars 5..13!
    keys_track = proj.data.get_track("keys")
    keys_seed_after = proj.assemble_track_audio(keys_track, 1, 5)
    assert np.array_equal(keys_seed_before, keys_seed_after)
    assert keys_track.identity.to_dict() == seed_identity_before
    assert [(c.start_bar, c.end_bar) for c in keys_track.clips] == [(1, 5), (5, 13)]
    assert report["stems"]["keys"]["skipped_pinned_bars"] == [[1, 5]]

    # Bass track should cover exact 12-bar sample length, have an 8-10s audio_anchor, and have transcribed notes
    bass_track = proj.data.get_track("bass")
    expected_12_bars = proj.beat_grid.bar_range_duration_samples(1, 13)
    bass_audio = proj.assemble_track_audio(bass_track, 1, 13)
    assert len(bass_audio) == expected_12_bars
    assert bass_track.identity.type == "audio_anchor"
    assert bass_track.identity.artifact_sha256 is not None
    anchor_audio, _ = proj.store.get_audio(bass_track.identity.artifact_sha256, "flac" if (proj.store.root / f"{bass_track.identity.artifact_sha256}.flac").exists() else "wav")
    assert 8.0 * sr <= len(anchor_audio) <= 10.0 * sr

    bass_lane = load_symbolic_lane(bass_track, proj.store)
    assert len(bass_lane.notes) > 0
    assert bass_track.clips[0].stale is False

    # Editing bass symbolic notes should immediately mark the exploded bass clip stale!
    t_bar9 = proj.beat_grid.bar_to_tick(9)
    proj.edit_symbolic("bass", 9, 11, notes=[NoteEvent("edit-1", t_bar9, 1920, 40)])
    assert bass_track.clips[0].stale is True
    assert any("symbolic" in r for r in bass_track.clips[0].stale_reasons)

    # Master chords were populated
    assert len(proj.data.grid.chords) > 0


def test_cli_and_mcp_explode_roundtrip(tmp_path):
    sr = 48000
    proj_dir = tmp_path / "cli-explode.daw"
    mix_wav = tmp_path / "mix.wav"
    write_audio_file(mix_wav, _make_multiband_mix(duration_sec=8.0, sr=sr, bpm=120.0), sr)

    assert cli_main(["init", str(proj_dir), "--name", "CLI Explode", "--bpm", "120", "--key", "A"]) == 0
    assert (
        cli_main(
            [
                "explode",
                str(proj_dir),
                "--audio",
                str(mix_wav),
                "--start-bar",
                "1",
                "--end-bar",
                "5",
                "--separator-backend",
                "dsp",
                "--transcriber-backend",
                "dsp",
            ]
        )
        == 0
    )

    proj = Project.open(proj_dir, registry=default_registry())
    assert any(t.id == "bass" for t in proj.data.tracks)

    # Also test MCP explode_mix tool against a source_track_id
    proj.add_track("draft", "Draft", role="other", adapter="builtin_synth")
    proj.render_region("draft", 1, 5)
    proj.save()
    mcp = DawMCPServer(proj)
    reply = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "explode_mix",
                "arguments": {
                    "source_track_id": "draft",
                    "start_bar": 1,
                    "end_bar": 5,
                    "separator_params": {"backend": "dsp"},
                    "transcriber_params": {"backend": "dsp"},
                },
            },
        }
    )
    assert reply is not None
    assert reply["result"]["isError"] is False
    payload = json.loads(reply["result"]["content"][0]["text"])
    assert payload["muted_source"] is True
    assert proj.data.get_track("draft").mix.mute is True
