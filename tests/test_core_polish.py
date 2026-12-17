"""Tests for core polish: native ABC key signatures/flats, crossfade collar extension, and immutable history."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from daw_adapters import default_registry
from daw_cli.main import main as cli_main
from daw_core import (
    BeatGrid,
    ChordEvent,
    GenerateRequest,
    Grid,
    InpaintRequest,
    NoteEvent,
    Project,
    RenderResult,
    TempoEvent,
    audio_sha256,
    export_yue2_abc,
    midi_to_abc_pitch,
    normalize_abc_key,
)
from daw_core.audio import trim_collar
from daw_mcp.server import DawMCPServer
from daw_web import create_server


def test_native_abc_key_signatures_and_flat_spellings():
    assert normalize_abc_key("G major") == "G"
    assert normalize_abc_key("f# minor") == "F#m"
    assert normalize_abc_key("Bb") == "Bb"
    assert normalize_abc_key("D minor") == "Dm"
    assert normalize_abc_key("Eb major") == "Eb"

    # K:G (F is sharp by default): F#4 -> F, F4 -> =F, F#4 in same bar -> ^F
    bar_state: dict[tuple[str, int], int] = {}
    assert midi_to_abc_pitch(66, key="G", bar_accidentals=bar_state) == "F"
    assert midi_to_abc_pitch(65, key="G", bar_accidentals=bar_state) == "=F"
    assert midi_to_abc_pitch(66, key="G", bar_accidentals=bar_state) == "^F"

    # K:Bb (B and E are flat by default): Bb4 -> B, Eb4 -> E, B4 -> =B, Ab4 -> _A
    bb_state: dict[tuple[str, int], int] = {}
    assert midi_to_abc_pitch(70, key="Bb", bar_accidentals=bb_state) == "B"
    assert midi_to_abc_pitch(63, key="Bb", bar_accidentals=bb_state) == "E"
    assert midi_to_abc_pitch(71, key="Bb", bar_accidentals=bb_state) == "=B"
    assert midi_to_abc_pitch(68, key="Bb", bar_accidentals=bb_state) == "_A"

    # export_yue2_abc emits native K:Bb and resets bar accidentals at barlines
    grid = Grid(key="Bb", tempo_events=[TempoEvent(0, 100.0)], chords=[ChordEvent(0, "Bb"), ChordEvent(3840, "Eb")])
    bg = BeatGrid(grid, ppq=960, sample_rate=48000)
    notes = [
        NoteEvent("n1", 0, 960, 70),      # Bb4 -> B
        NoteEvent("n2", 960, 960, 71),    # B4  -> =B
        NoteEvent("n3", 1920, 1920, 70),  # Bb4 in same bar -> _B (cancels =B)
        NoteEvent("n4", 3840, 1920, 70),  # Bb4 in bar 2 -> B (reset!)
        NoteEvent("n5", 5760, 1920, 68),  # Ab4 in bar 2 -> _A (flat spelling!)
    ]
    abc = export_yue2_abc(bg, start_bar=1, end_bar=3, vocal_notes=notes)
    assert "\nK:Bb\n" in abc
    assert '"Bb"B4=B4_B8|"Eb"B8_A8|' in abc


def test_crossfade_collar_extension_for_render_and_inpaint(tmp_path):
    # Direct trim_collar discards boundary clicks placed inside the collar
    collar = 2400  # 50 ms @ 48 kHz
    target = 9600
    collared = np.full((target + 2 * collar, 2), 0.25, dtype=np.float32)
    collared[:collar] = 0.99
    collared[-collar:] = -0.99
    trimmed = trim_collar(collared, target, pre_collar=collar, post_collar=collar)
    assert trimmed.shape == (target, 2)
    assert np.allclose(trimmed, 0.25)

    # Generator receiving collar_samples returns collared audio -> render_region strips clicks cleanly
    seen_collars: list[int] = []

    class CollaredGenerator:
        name = "collared_gen"
        requires_gpu = True

        def generate(self, req: GenerateRequest) -> RenderResult:
            seen_collars.append(req.collar_samples)
            c = req.collar_samples
            arr = np.full((req.duration_samples + 2 * c, 2), 0.2, dtype=np.float32)
            if c > 0:
                arr[:c] = 1.0
                arr[-c:] = -1.0
            return RenderResult(audio=arr, sample_rate=req.sample_rate, adapter=self.name)

    # Inpainter capturing expanded mask timestamps
    seen_masks: list[tuple[float, float]] = []

    class CapturingInpainter:
        name = "cap_inpaint"
        requires_gpu = True

        def inpaint(self, req: InpaintRequest) -> RenderResult:
            seen_masks.append((req.mask_start_sec, req.mask_end_sec))
            from daw_core.store import read_audio_file

            base, sr = read_audio_file(req.base_audio_path, target_sr=req.sample_rate)
            out = base.copy()
            s0 = int(round(req.mask_start_sec * sr))
            s1 = int(round(req.mask_end_sec * sr))
            out[s0:s1] = 0.15
            return RenderResult(audio=out, sample_rate=sr, adapter=self.name)

    reg = default_registry()
    reg.register_generator(CollaredGenerator())
    reg.register_inpainter(CapturingInpainter())
    proj = Project.init(tmp_path / "collar.daw", name="Collar Test", bpm=120.0, registry=reg)
    proj.add_track("synth", "Synth", role="synth", adapter="builtin_synth")
    proj.render_region("synth", 1, 9)

    # Splice bars 5..7 with GPU generator -> automatic collar_ms == crossfade_ms (50 ms -> 2400 samples)
    take = proj.render_region("synth", 5, 7, adapter="collared_gen", crossfade_ms=50.0)
    assert seen_collars == [2400]
    assert take.params["_collar_ms"] == 50.0
    s5, s7 = proj.beat_grid.bar_range_to_samples(5, 7)
    full = proj.assemble_track_audio(proj.data.get_track("synth"), 1, 9)
    # Interior of patched region should have max amplitude well below the 1.0 collar spikes
    assert float(np.max(np.abs(full[s5:s7]))) < 0.5

    # Inpaint bars 5..7 with ±2 bars context (bars 3..9, mask normally [4.0s, 8.0s]) and collar_ms=50ms -> [3.95s, 8.05s]
    before_pre = audio_sha256(full[:s5])
    before_post = audio_sha256(full[s7:])
    inp_take = proj.inpaint_region("synth", 5, 7, adapter="cap_inpaint", context_bars=2, crossfade_ms=50.0)
    assert inp_take.params["_collar_ms"] == 50.0
    assert seen_masks[0][0] == pytest.approx(3.95, abs=1e-4)
    assert seen_masks[0][1] == pytest.approx(8.05, abs=1e-4)

    after = proj.assemble_track_audio(proj.data.get_track("synth"), 1, 9)
    assert audio_sha256(after[:s5]) == before_pre
    assert audio_sha256(after[s7:]) == before_post


def test_immutable_history_undo_redo_diff_checkout_across_api_cli_mcp_web(tmp_path, capsys):
    proj_dir = tmp_path / "hist.daw"
    proj = Project.init(proj_dir, name="History Test", bpm=120.0, key="G", registry=default_registry())
    assert proj.data.revision == 1

    # rev 2: add track
    proj.add_track("keys", "Keys", role="keys", adapter="builtin_synth")
    assert proj.save() == 2

    # rev 3: set chords
    proj.edit_chords(1, 5, [ChordEvent(0, "Gmaj7"), ChordEvent(3840, "Em7")])
    assert proj.save() == 3

    # rev 4: render & change chords
    proj.render_region("keys", 1, 5)
    proj.edit_chords(1, 5, [ChordEvent(0, "Cmaj7"), ChordEvent(3840, "D7")])
    assert proj.save() == 4

    # Structured diff between rev 1 and rev 4
    diff = proj.diff_revisions(1, 4)
    assert diff["tracks_added"] == ["keys"]
    assert len(diff["chord_changes"]) == 2
    assert diff["chord_changes"][0]["to"] == "Cmaj7"

    # Undo back to rev 3 -> chords revert to Gmaj7 / Em7
    u1 = proj.undo()
    assert u1["revision"] == 3 and u1["can_undo"] is True and u1["can_redo"] is True
    assert [c.symbol for c in proj.data.grid.chords] == ["Gmaj7", "Em7"]

    # Redo back to rev 4 -> chords return to Cmaj7 / D7
    r1 = proj.redo()
    assert r1["revision"] == 4 and r1["can_redo"] is False
    assert [c.symbol for c in proj.data.grid.chords] == ["Cmaj7", "D7"]

    # Undo to rev 3 and branch with a new edit -> creates rev 5 WITHOUT overwriting rev 4!
    proj.undo()
    proj.edit_chords(1, 5, [ChordEvent(0, "Am7")])
    assert proj.save() == 5
    assert (proj_dir / "history" / "rev-0004.json").is_file()
    assert (proj_dir / "history" / "rev-0005.json").is_file()

    # Checkout rev 4 non-destructively
    chk = proj.checkout_revision(4)
    assert chk["revision"] == 4
    assert [c.symbol for c in proj.data.grid.chords] == ["Cmaj7", "D7"]

    # Verify CLI history/diff/undo/redo
    capsys.readouterr()
    assert cli_main(["history", str(proj_dir)]) == 0
    hist_out = json.loads(capsys.readouterr().out)
    assert hist_out["active_revision"] == 4
    assert len(hist_out["revisions"]) == 5

    assert cli_main(["diff", str(proj_dir), "3", "5"]) == 0
    diff_cli = json.loads(capsys.readouterr().out)
    assert any(c["to"] == "Am7" for c in diff_cli["chord_changes"])

    # Verify MCP undo/redo/list_revisions/diff_revisions
    mcp = DawMCPServer(Project.open(proj_dir, registry=default_registry()))
    res = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "undo", "arguments": {}}})
    assert res["result"]["isError"] is False
    assert json.loads(res["result"]["content"][0]["text"])["revision"] == 5

    res = mcp.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "redo", "arguments": {}}})
    assert res["result"]["isError"] is False
    assert json.loads(res["result"]["content"][0]["text"])["revision"] == 4

    # Verify daw-web /api/history, /api/undo, /api/redo
    srv = create_server(proj_dir, host="127.0.0.1", port=0)
    host, port = srv.server_address
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/history", timeout=5) as resp:
            web_hist = json.loads(resp.read())
            assert web_hist["active_revision"] == 4
        req_u = urllib.request.Request(
            f"http://{host}:{port}/api/undo",
            data=json.dumps({"steps": 1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_u, timeout=5) as resp:
            assert json.loads(resp.read())["revision"] == 5
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)
