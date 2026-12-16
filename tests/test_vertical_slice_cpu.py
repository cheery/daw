"""End-to-end CPU vertical slice: ingest 4-bar lick -> extrapolate -> local 2-bar edit -> MCP & CLI."""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from daw_adapters import default_registry
from daw_cli.main import main as cli_main
from daw_core import ChordEvent, NoteEvent, Project, Section, WorkerManager, WorkerSpec
from daw_core.store import read_audio_file, write_audio_file
from daw_mcp.server import DawMCPServer


def _make_lick_wav(path, duration_sec: float = 8.0, sr: int = 48000) -> np.ndarray:
    """Create a deterministic 4-bar (at 120 BPM) stereo test guitar lick WAV."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 4 notes, one per bar (G3, B3, D4, F#4)
    freqs = [196.0, 246.94, 293.66, 369.99]
    sig = np.zeros(n, dtype=np.float32)
    bar_n = n // 4
    for idx, f in enumerate(freqs):
        a, b = idx * bar_n, (idx + 1) * bar_n
        sig[a:b] = 0.3 * np.sin(2.0 * math.pi * f * t[a:b])
    stereo = np.stack([sig, sig * 0.9], axis=-1).astype(np.float32)
    write_audio_file(path, stereo, sr)
    return stereo


def test_four_bar_lick_local_edit_bit_identical_outside_seam(tmp_path):
    lick_wav = tmp_path / "lick.wav"
    _make_lick_wav(lick_wav, duration_sec=8.0, sr=48000)

    proj_dir = tmp_path / "lick-project.daw"
    proj = Project.init(proj_dir, name="Lick Proof", bpm=120.0, key="G", registry=default_registry())
    proj.set_sections([Section("Intro", 1, 5), Section("Verse", 5, 9)])

    # 1. Ingest 4-bar lick and pin it on bars 1..5
    seed_clip = proj.ingest_audio_seed(lick_wav, track_id="seed", name="Seed Lick", role="guitar", start_bar=1, end_bar=5, pin=True)
    seed_before = proj.assemble_track_audio(proj.data.get_track("seed"), 1, 5)

    # 2. Set chords across 8 bars and render extrapolated bass + keys tracks
    proj.edit_chords(
        1,
        9,
        [
            ChordEvent(proj.beat_grid.bar_to_tick(1), "Gmaj7"),
            ChordEvent(proj.beat_grid.bar_to_tick(3), "Em7"),
            ChordEvent(proj.beat_grid.bar_to_tick(5), "Am7"),
            ChordEvent(proj.beat_grid.bar_to_tick(7), "D7"),
        ],
    )
    proj.add_track("bass", "Bass", role="bass", adapter="builtin_synth")
    proj.add_track("keys", "Keys", role="keys", adapter="builtin_synth")
    proj.render_region("bass", 1, 9)
    proj.render_region("keys", 1, 9)
    proj.save()

    bass_before = proj.assemble_track_audio(proj.data.get_track("bass"), 1, 9)
    keys_before = proj.assemble_track_audio(proj.data.get_track("keys"), 1, 9)

    # 3. Edit 2 bars (bars 5..7) of bass symbolic notes and locally re-render ONLY bars 5..7
    t_bar5 = proj.beat_grid.bar_to_tick(5)
    proj.edit_symbolic(
        "bass",
        5,
        7,
        notes=[
            NoteEvent("b1", t_bar5, 1920, 45),         # A2
            NoteEvent("b2", t_bar5 + 1920, 1920, 48),  # C3
            NoteEvent("b3", t_bar5 + 3840, 3840, 50),  # D3
        ],
    )
    bass_clip = proj.data.get_track("bass").clips[0]
    assert bass_clip.stale is True

    patched_take = proj.render_region("bass", 5, 7, crossfade_ms=20.0)
    assert patched_take.params["_spliced_bars"] == [5, 7]
    assert bass_clip.stale is False
    proj.save()

    # 4. Verify bit-identical untouched audio!
    bass_after = proj.assemble_track_audio(proj.data.get_track("bass"), 1, 9)
    keys_after = proj.assemble_track_audio(proj.data.get_track("keys"), 1, 9)
    seed_after = proj.assemble_track_audio(proj.data.get_track("seed"), 1, 5)

    s_bar5, s_bar7 = proj.beat_grid.bar_range_to_samples(5, 7)
    assert np.array_equal(seed_before, seed_after), "Pinned seed audio must be bit-identical"
    assert np.array_equal(keys_before, keys_after), "Untouched keys track must be bit-identical"
    assert np.array_equal(bass_before[:s_bar5], bass_after[:s_bar5]), "Bass bars 1..5 must be bit-identical"
    assert np.array_equal(bass_before[s_bar7:], bass_after[s_bar7:]), "Bass bars 7..9 must be bit-identical"
    assert not np.array_equal(bass_before[s_bar5:s_bar7], bass_after[s_bar5:s_bar7]), "Edited bars 5..7 must change"

    # 5. Bounce stereo mix + stems
    report = proj.bounce(export_stems=True)
    mixed, sr = read_audio_file(report["output"])
    assert sr == 48000
    assert len(mixed) == proj.beat_grid.bar_range_duration_samples(1, 9)
    assert set(report["stems"].keys()) == {"seed", "bass", "keys"}
    assert seed_clip.active_take_id in proj.data.takes


def test_mcp_server_and_cli_roundtrip(tmp_path):
    proj_dir = tmp_path / "mcp-test.daw"
    assert cli_main(["init", str(proj_dir), "--name", "MCP Song", "--bpm", "100", "--key", "C"]) == 0

    proj = Project.open(proj_dir, registry=default_registry())
    mcp = DawMCPServer(proj)

    init_reply = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_reply is not None
    assert init_reply["result"]["serverInfo"]["name"] == "daw-mcp"

    # Add track, set chords, render, pin, and verify MCP enforces pin errors cleanly
    r1 = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "add_track", "arguments": {"track_id": "keys", "name": "Keys", "role": "keys"}},
        }
    )
    assert r1["result"]["isError"] is False

    r2 = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "edit_chords",
                "arguments": {
                    "start_bar": 1,
                    "end_bar": 5,
                    "chords": [{"bar": 1, "symbol": "C"}, {"bar": 3, "symbol": "G7"}],
                },
            },
        }
    )
    assert r2["result"]["isError"] is False

    r3 = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "render_region", "arguments": {"track_id": "keys", "start_bar": 1, "end_bar": 5}},
        }
    )
    assert r3["result"]["isError"] is False

    mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "set_pin", "arguments": {"track_id": "keys", "start_bar": 1, "end_bar": 3}},
        }
    )
    blocked = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "render_region", "arguments": {"track_id": "keys", "start_bar": 1, "end_bar": 3}},
        }
    )
    assert blocked["result"]["isError"] is True
    assert "PinnedRegionError" in blocked["result"]["content"][0]["text"]

    # Read resource
    res = mcp.handle_message(
        {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "daw://project/chords"}}
    )
    chords_json = json.loads(res["result"]["contents"][0]["text"])
    assert [c["symbol"] for c in chords_json] == ["C", "G7"]


def test_worker_manager_isolated_subprocess(tmp_path):
    script = tmp_path / "echo_worker.py"
    script.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'ok': True, 'echo': req['value'] * 2}))\n",
        encoding="utf-8",
    )
    wm = WorkerManager()
    resp = wm.run_once(WorkerSpec(name="echo", command=[sys.executable, str(script)], requires_gpu=False), {"value": 21})
    assert resp == {"ok": True, "echo": 42}
