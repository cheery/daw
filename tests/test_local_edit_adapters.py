"""Tests for SfizzAdapter, context audio wiring, InpainterAdapter, and TimbreLockerAdapter."""
from __future__ import annotations

import json
import math
import os
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from daw_adapters import (
    InpainterAdapter,
    SfizzAdapter,
    TimbreLockerAdapter,
    default_registry,
    write_midi_file,
)
from daw_cli.main import main as cli_main
from daw_core import (
    GenerateRequest,
    LyricEvent,
    NoteEvent,
    PinnedRegionError,
    Project,
    RenderResult,
    TempoEvent,
    TrackIdentity,
    WorkerError,
)
from daw_core.store import write_audio_file
from daw_mcp.server import DawMCPServer


def _harmonic_stereo(base_freq: float, weights: list[float], duration_sec: float, sr: int = 48000) -> np.ndarray:
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = np.zeros(n, dtype=np.float32)
    for idx, w in enumerate(weights, start=1):
        sig += float(w) * np.sin(2.0 * math.pi * (base_freq * idx) * t)
    sig *= 0.25 / max(1e-6, float(np.max(np.abs(sig))))
    return np.stack([sig, sig * 0.98], axis=-1).astype(np.float32)


def _spectral_centroid_hz(audio: np.ndarray, sr: int) -> float:
    mono = np.mean(audio, axis=1)
    mag = np.abs(np.fft.rfft(mono * np.hanning(len(mono))))
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / float(sr))
    total = float(np.sum(mag))
    return float(np.sum(freqs * mag) / total) if total > 1e-12 else 0.0


def _make_mock_synth_binary(tmp_path: Path, name: str, log_file: Path) -> Path:
    script = tmp_path / name
    script.write_text(
        f"""#!{sys.executable}
import json, math, struct, sys, wave
from pathlib import Path

args = sys.argv[1:]
Path({str(log_file)!r}).write_text(json.dumps(args), encoding="utf-8")

# Find output wav path (--wav <path> for sfizz_render, -F <path> for fluidsynth)
out_wav = None
for flag in ("--wav", "-F"):
    if flag in args:
        out_wav = Path(args[args.index(flag) + 1])
        break
assert out_wav is not None, f"Missing output wav flag in {{args}}"

sr = 48000
n = sr  # 1s stereo sine at 220 Hz
frames = bytearray()
for i in range(n):
    v = int(0.25 * math.sin(2.0 * math.pi * 220.0 * i / sr) * 32767)
    frames.extend(struct.pack("<hh", v, v))
with wave.open(str(out_wav), "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(sr)
    wf.writeframes(bytes(frames))
""",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return script


def test_write_midi_file_structure_and_sfizz_fluidsynth_cli(tmp_path):
    mid_path = tmp_path / "bass.mid"
    notes = [
        NoteEvent("n1", start_tick=3840, duration_ticks=960, pitch=45, velocity=100),
        NoteEvent("n2", start_tick=4800, duration_ticks=960, pitch=52, velocity=90),
    ]
    data = write_midi_file(
        mid_path,
        notes,
        ppq=960,
        tempo_events=[TempoEvent(0, 120.0)],
        start_tick=3840,
        end_tick=7680,
        channel=0,
        program=33,
    )
    assert data[:4] == b"MThd"
    assert b"MTrk" in data
    # Contains tempo meta (FF 51 03), program change to 33 (C0 21), note-on A2 (90 2D 64), and EOT (FF 2F 00)
    assert b"\xFF\x51\x03" in data
    assert bytes([0xC0, 33]) in data
    assert bytes([0x90, 45, 100]) in data
    assert data.endswith(b"\xFF\x2F\x00")

    # Verify mock sfizz_render invocation
    sfz_file = tmp_path / "bass.sfz"
    sfz_file.write_text("<region> sample=bass.wav\n", encoding="utf-8")
    sfizz_log = tmp_path / "sfizz_args.json"
    fake_sfizz = _make_mock_synth_binary(tmp_path, "sfizz_render", sfizz_log)

    reg = default_registry()
    reg.register_generator(SfizzAdapter(sfizz_bin=fake_sfizz, default_sfz=sfz_file))
    proj = Project.init(tmp_path / "sfz.daw", name="SFZ Test", bpm=120.0, registry=reg)
    proj.add_track("bass", "Bass", role="bass", adapter="sfizz", identity=TrackIdentity(type="sfz", patch=str(sfz_file)))
    proj.edit_symbolic("bass", 1, 3, notes=[NoteEvent("b1", 0, 960, 45)])
    take = proj.render_region("bass", 1, 3)
    assert take.adapter == "sfizz"
    assert take.params["backend"] == "sfizz"
    sfizz_args = json.loads(sfizz_log.read_text(encoding="utf-8"))
    assert "--sfz" in sfizz_args and str(sfz_file) in sfizz_args
    assert "--samplerate" in sfizz_args and "48000" in sfizz_args

    # Verify mock fluidsynth invocation with .sf2 patch
    sf2_file = tmp_path / "gm.sf2"
    sf2_file.write_bytes(b"RIFFfake")
    fs_log = tmp_path / "fs_args.json"
    fake_fs = _make_mock_synth_binary(tmp_path, "fluidsynth", fs_log)
    reg.register_generator(SfizzAdapter(fluidsynth_bin=fake_fs, default_sf2=sf2_file))
    take_fs = proj.render_region("bass", 1, 3, params={"backend": "fluidsynth", "patch": str(sf2_file)})
    assert take_fs.params["backend"] == "fluidsynth"
    assert take_fs.params["program"] == 33  # Electric Bass GM program
    fs_args = json.loads(fs_log.read_text(encoding="utf-8"))
    assert "-ni" in fs_args and str(sf2_file) in fs_args

    # Verify builtin_fallback works cleanly without external binaries
    reg.register_generator(SfizzAdapter(sfizz_bin="/nonexistent/sfizz", fluidsynth_bin="/nonexistent/fs", allow_builtin_fallback=True))
    take_fb = proj.render_region("bass", 1, 3)
    assert take_fb.params["backend"] == "builtin_fallback"


def test_render_region_wires_pre_post_roll_sibling_stems_and_anchor(tmp_path):
    captured: list[dict[str, bool]] = []

    class ContextCapturingGenerator:
        name = "ctx_probe"
        requires_gpu = False

        def generate(self, req: GenerateRequest) -> RenderResult:
            captured.append({k: Path(v).is_file() for k, v in req.context_audio.items()})
            return RenderResult(
                audio=np.zeros((req.duration_samples, 2), dtype=np.float32),
                sample_rate=req.sample_rate,
                adapter=self.name,
            )

    reg = default_registry()
    reg.register_generator(ContextCapturingGenerator())
    proj = Project.init(tmp_path / "ctx.daw", name="Context Test", bpm=120.0, registry=reg)

    # Create vocal track (8 bars) with audio_anchor identity, plus active bass and muted drums siblings
    vocal_wav = tmp_path / "vocal.wav"
    write_audio_file(vocal_wav, _harmonic_stereo(261.63, [1.0, 0.5], 16.0), 48000)
    proj.ingest_audio_seed(vocal_wav, track_id="vocal", name="Vocal", role="lead_vocal", start_bar=1, end_bar=9, pin=False)
    proj.add_track("bass", "Bass", role="bass", adapter="builtin_synth")
    proj.add_track("drums", "Drums", role="drums", adapter="builtin_synth")
    proj.render_region("bass", 1, 9)
    proj.render_region("drums", 1, 9)
    proj.data.get_track("drums").mix.mute = True

    # Render middle bars [5, 7) with ±2 bars context
    take = proj.render_region("vocal", 5, 7, adapter="ctx_probe", context_bars=2)
    assert len(captured) == 1
    ctx = captured[0]
    assert ctx.get("pre_roll") is True
    assert ctx.get("post_roll") is True
    assert ctx.get("window_base") is True
    assert ctx.get("sibling:bass") is True
    assert ctx.get("anchor") is True
    assert "sibling:drums" not in ctx  # Muted sibling excluded
    assert "sibling:bass" in take.params["_context_audio_keys"]


def test_inpaint_and_timbre_lock_preserve_untouched_bars_and_shift_timbre(tmp_path):
    sr = 48000
    proj = Project.init(tmp_path / "vocal-edit.daw", name="Vocal Edit", bpm=120.0, registry=default_registry())

    # Warm anchor vocal (strong fundamental, weak upper harmonics -> low spectral centroid)
    warm_vocal = _harmonic_stereo(220.0, [1.0, 0.25, 0.05], duration_sec=16.0, sr=sr)
    vocal_wav = tmp_path / "vocal_8bars.wav"
    write_audio_file(vocal_wav, warm_vocal, sr)
    proj.ingest_audio_seed(vocal_wav, track_id="lead_vocal", name="Lead Vocal", role="lead_vocal", start_bar=1, end_bar=9, pin=False)
    proj.set_pin("lead_vocal", 1, 5, lock_audio=True, lock_symbolic=False)

    # Add an active sibling bass track
    proj.add_track("bass", "Bass", role="bass", adapter="builtin_synth")
    proj.render_region("bass", 1, 9)
    proj.edit_symbolic("lead_vocal", 5, 7, lyrics=[LyricEvent(proj.beat_grid.bar_to_tick(5), "hold the night")])

    before = proj.assemble_track_audio(proj.data.get_track("lead_vocal"), 1, 9)
    s5, s7 = proj.beat_grid.bar_range_to_samples(5, 7)

    # Pinned bars 1..5 must refuse inpaint & lock_timbre
    with pytest.raises(PinnedRegionError):
        proj.inpaint_region("lead_vocal", 2, 4, params={"backend": "dsp"})
    with pytest.raises(PinnedRegionError):
        proj.lock_timbre("lead_vocal", 2, 4, params={"backend": "dsp"})

    # Inpaint bars [5, 7) with ±2 bars context + automatic timbre lock!
    take_inp = proj.inpaint_region(
        "lead_vocal",
        5,
        7,
        prompt="warm intimate female vocal",
        params={"backend": "dsp"},
        seed=99,
        context_bars=2,
        crossfade_ms=20.0,
        lock_timbre=True,
        timbre_params={"backend": "dsp"},
    )
    assert take_inp.params["_spliced_bars"] == [5, 7]
    assert take_inp.params["_inpaint_window_bars"] == [3, 9]
    assert take_inp.params["_context_stems"] == ["bass"]
    assert take_inp.params["_timbre_locked"]["timbre_adapter"] == "timbre_locker"

    after = proj.assemble_track_audio(proj.data.get_track("lead_vocal"), 1, 9)
    # Bars 1..5 (pinned) and bars 7..9 must be BIT-IDENTICAL!
    assert np.array_equal(before[:s5], after[:s5])
    assert np.array_equal(before[s7:], after[s7:])
    assert not np.array_equal(before[s5:s7], after[s5:s7])

    # Standalone timbre transfer test: bright vocal (heavy upper harmonics) locked to warm anchor lowers centroid
    bright = _harmonic_stereo(220.0, [0.15, 0.25, 0.5, 0.8, 1.0, 0.9, 0.8], duration_sec=4.0, sr=sr)
    bright_wav = tmp_path / "bright.wav"
    warm_anchor_wav = tmp_path / "warm_anchor.wav"
    write_audio_file(bright_wav, bright, sr)
    write_audio_file(warm_anchor_wav, warm_vocal[: 4 * sr], sr)

    proj.ingest_audio_seed(bright_wav, track_id="synth_vox", name="Synth Vox", role="lead_vocal", start_bar=1, end_bar=3, pin=False)
    centroid_before = _spectral_centroid_hz(proj.assemble_track_audio(proj.data.get_track("synth_vox"), 1, 3), sr)
    centroid_anchor = _spectral_centroid_hz(warm_vocal[: 4 * sr], sr)

    proj.lock_timbre("synth_vox", 1, 3, anchor_audio_path=warm_anchor_wav, params={"backend": "dsp", "strength": 1.0})
    centroid_after = _spectral_centroid_hz(proj.assemble_track_audio(proj.data.get_track("synth_vox"), 1, 3), sr)
    assert centroid_after < centroid_before
    assert abs(centroid_after - centroid_anchor) < abs(centroid_before - centroid_anchor)


def test_inpainter_and_timbre_auto_fail_loudly_without_ml_backends(tmp_path):
    wav = tmp_path / "a.wav"
    write_audio_file(wav, _harmonic_stereo(220.0, [1.0], 1.0), 48000)

    from daw_core import InpaintRequest, TimbreRequest

    with pytest.raises(WorkerError, match="ace-step"):
        InpainterAdapter(python_executable=sys.executable, backend="auto", allow_dsp_fallback=False).inpaint(
            InpaintRequest(base_audio_path=wav, mask_start_sec=0.2, mask_end_sec=0.8, sample_rate=48000)
        )
    with pytest.raises(WorkerError, match="seed-vc"):
        TimbreLockerAdapter(python_executable=sys.executable, backend="auto", allow_dsp_fallback=False).match_timbre(
            TimbreRequest(source_audio_path=wav, anchor_audio_path=wav, sample_rate=48000)
        )


def test_cli_and_mcp_inpaint_and_lock_timbre_roundtrip(tmp_path):
    proj_dir = tmp_path / "cli-edit.daw"
    vox_wav = tmp_path / "vox.wav"
    write_audio_file(vox_wav, _harmonic_stereo(261.63, [1.0, 0.4, 0.2], 8.0), 48000)

    assert cli_main(["init", str(proj_dir), "--name", "Edit CLI", "--bpm", "120", "--key", "C"]) == 0
    assert cli_main(["ingest", str(proj_dir), str(vox_wav), "--track", "vox", "--role", "lead_vocal", "--no-pin"]) == 0
    assert (
        cli_main(
            [
                "inpaint",
                str(proj_dir),
                "--track",
                "vox",
                "--start-bar",
                "2",
                "--end-bar",
                "4",
                "--backend",
                "dsp",
                "--lock-timbre",
                "--timbre-backend",
                "dsp",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "lock-timbre",
                str(proj_dir),
                "--track",
                "vox",
                "--start-bar",
                "2",
                "--end-bar",
                "4",
                "--backend",
                "dsp",
            ]
        )
        == 0
    )

    proj = Project.open(proj_dir, registry=default_registry())
    mcp = DawMCPServer(proj)
    r1 = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "inpaint_region",
                "arguments": {
                    "track_id": "vox",
                    "start_bar": 2,
                    "end_bar": 4,
                    "params": {"backend": "dsp"},
                    "lock_timbre": True,
                    "timbre_params": {"backend": "dsp"},
                },
            },
        }
    )
    assert r1["result"]["isError"] is False

    r2 = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "lock_timbre",
                "arguments": {
                    "track_id": "vox",
                    "start_bar": 2,
                    "end_bar": 4,
                    "params": {"backend": "dsp"},
                },
            },
        }
    )
    assert r2["result"]["isError"] is False
