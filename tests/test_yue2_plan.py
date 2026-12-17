"""Tests for YuE2 two-step symbolic planning (action='plan') and ABC edit -> render lifecycle."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from daw_adapters import YuE2Adapter, resolve_yue2_python
from daw_cli.main import main as cli_main
from daw_core import AdapterRegistry, ChordEvent, PinnedRegionError, Project, WorkerManager
from daw_mcp.server import DawMCPServer


def _write_fake_yue2_worker(tmp_path: Path) -> Path:
    """Create a deterministic isolated subprocess worker speaking the yue2_worker.py JSON protocol."""
    log_path = tmp_path / "worker_calls.jsonl"
    worker = tmp_path / "fake_yue2_worker.py"
    worker.write_text(
        f"""#!/usr/bin/env python3
import json
import math
import sys
import wave
from pathlib import Path

LOG_PATH = Path({str(log_path)!r})

def write_sine_wav(path: Path, freq: float, sr: int = 48000, sec: float = 1.0) -> None:
    import struct
    n = int(sr * sec)
    frames = bytearray()
    for i in range(n):
        v = int(max(-1.0, min(1.0, 0.25 * math.sin(2.0 * math.pi * freq * i / sr))) * 32767)
        frames.extend(struct.pack("<hh", v, v))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))

job = json.loads(sys.stdin.readline())
with LOG_PATH.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(job) + "\\n")

out_dir = Path(job["output_dir"])
out_dir.mkdir(parents=True, exist_ok=True)
action = job.get("action", "generate")
req = job["request"]

if action == "plan":
    abc = (
        "X:1\\nT:\\nM:4/4\\nL:1/16\\nQ:1/4=96\\n"
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"\\n'
        'V: Ins clef=treble name="Ins Melody" snm="Inst."\\n'
        "K:C\\nV: Vocal\\n"
        '"Gmaj7"G8B8|"Em7"E8G8|"Am7"A8c8|"D7"d8F8|\\n'
        "V: Ins\\nZ|Z|Z|Z|\\n"
    )
    score_path = out_dir / "score.abc"
    score_path.write_text(abc, encoding="utf-8")
    print(json.dumps({{
        "ok": True,
        "action": "plan",
        "output_dir": str(out_dir),
        "score_path": str(score_path),
        "abc": abc,
        "truncated": False,
        "timing": {{"seconds": 0.12, "output_tokens": 42}},
    }}))
else:
    abc = req.get("abc") or "X:1\\nK:C\\nZ|\\n"
    score_path = out_dir / "score.abc"
    score_path.write_text(abc, encoding="utf-8")
    audio_path = out_dir / "audio.wav"
    freq = 440.0 if "EDITED" in abc else 220.0
    write_sine_wav(audio_path, freq=freq, sr=48000, sec=1.0)
    print(json.dumps({{
        "ok": True,
        "action": "generate",
        "output_dir": str(out_dir),
        "audio_path": str(audio_path),
        "score_path": str(score_path),
        "abc": abc,
        "truncated": {{"abc": False, "semantic": False}},
        "sample_rate": 48000,
        "timing": {{"e2e_seconds": 0.25}},
    }}))
""",
        encoding="utf-8",
    )
    return worker


def _make_registry(tmp_path: Path) -> tuple[AdapterRegistry, Path]:
    worker = _write_fake_yue2_worker(tmp_path)
    reg = AdapterRegistry()
    reg.register_generator(
        YuE2Adapter(
            worker_manager=WorkerManager(),
            python_executable=sys.executable,
            worker_script=worker,
        )
    )
    return reg, tmp_path / "worker_calls.jsonl"


def test_yue2_plan_inspect_edit_render_lifecycle(tmp_path):
    reg, log_path = _make_registry(tmp_path)
    proj = Project.init(tmp_path / "plan.daw", name="Plan Demo", bpm=96.0, key="G", registry=reg)
    proj.add_track("mix", "Draft Mix", role="other", adapter="yue2")
    proj.edit_chords(
        1,
        5,
        [
            ChordEvent(proj.beat_grid.bar_to_tick(1), "Gmaj7"),
            ChordEvent(proj.beat_grid.bar_to_tick(2), "Em7"),
            ChordEvent(proj.beat_grid.bar_to_tick(3), "Am7"),
            ChordEvent(proj.beat_grid.bar_to_tick(4), "D7"),
        ],
    )

    # 1. Request symbolic plan without rendering audio
    plan_out = proj.plan_region("mix", 1, 5, params={"style": "warm indie folk", "lyrics": "[Instrumental]"}, seed=123)
    assert plan_out["adapter"] == "yue2"
    assert plan_out["abc_artifact"] is not None
    assert '"Gmaj7"G8B8' in plan_out["abc"]
    assert proj.data.get_track("mix").clips == []
    assert proj.get_abc("mix") == plan_out["abc"]

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1
    assert calls[0]["action"] == "plan"
    # Critical: plan action must NOT pass auto-exported chord stubs as request['abc']
    assert "abc" not in calls[0]["request"]
    assert calls[0]["request"]["style"] == "warm indie folk"
    assert calls[0]["request"]["lyrics"] == "[Instrumental]"

    # 2. Render audio from the planned ABC
    take1 = proj.render_region("mix", 1, 5, params={"style": "warm indie folk", "lyrics": "[Instrumental]"}, seed=123)
    assert take1.params["used_provided_abc"] is True
    assert take1.params["_abc_artifact"] == plan_out["abc_artifact"]
    clip = proj.data.get_track("mix").clips[0]
    assert clip.stale is False

    # 3. Inspect and edit the stored ABC in the Project Graph -> clip becomes stale!
    edited_abc = plan_out["abc"].replace('"D7"d8F8|', '% EDITED\n"D9"d8A8|')
    new_digest = proj.edit_abc("mix", edited_abc)
    assert new_digest != plan_out["abc_artifact"]
    assert clip.stale is True
    assert any("symbolic" in r for r in clip.stale_reasons)

    # 4. Re-render audio -> worker receives the edited ABC and audio changes!
    audio_before = proj.assemble_track_audio(proj.data.get_track("mix"), 1, 5)
    take2 = proj.render_region("mix", 1, 5, params={"style": "warm indie folk", "lyrics": "[Instrumental]"}, seed=123)
    audio_after = proj.assemble_track_audio(proj.data.get_track("mix"), 1, 5)
    assert take2.parent_take_id == take1.id
    assert clip.stale is False
    assert not np.array_equal(audio_before, audio_after)

    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 3
    assert calls[1]["action"] == "generate"
    assert calls[1]["request"]["abc"] == plan_out["abc"]
    assert calls[2]["action"] == "generate"
    assert calls[2]["request"]["abc"] == edited_abc

    # 5. Symbolic pin blocks both plan_region and edit_abc
    proj.set_pin("mix", 1, 5, lock_audio=False, lock_symbolic=True)
    with pytest.raises(PinnedRegionError):
        proj.plan_region("mix", 1, 5)
    with pytest.raises(PinnedRegionError):
        proj.edit_abc("mix", edited_abc + "% more\n")


def test_yue2_plan_rejects_cot_off(tmp_path):
    reg, _ = _make_registry(tmp_path)
    proj = Project.init(tmp_path / "cot-off.daw", name="CoT Off", registry=reg)
    proj.add_track("mix", "Mix", role="other", adapter="yue2")
    with pytest.raises(ValueError, match="cot='full' or cot='melody'"):
        proj.plan_region("mix", 1, 5, params={"cot": "off"})


def test_mcp_plan_and_edit_abc_roundtrip(tmp_path):
    reg, _ = _make_registry(tmp_path)
    proj = Project.init(tmp_path / "mcp-plan.daw", name="MCP Plan", bpm=96.0, key="G", registry=reg)
    proj.add_track("mix", "Draft Mix", role="other", adapter="yue2")
    proj.save()
    mcp = DawMCPServer(proj)

    r_plan = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "plan_region",
                "arguments": {
                    "track_id": "mix",
                    "start_bar": 1,
                    "end_bar": 5,
                    "seed": 77,
                    "params": {"style": "acoustic folk", "lyrics": "[Instrumental]"},
                },
            },
        }
    )
    assert r_plan["result"]["isError"] is False
    plan_payload = json.loads(r_plan["result"]["content"][0]["text"])
    assert '"Gmaj7"G8B8' in plan_payload["abc"]

    # Read ABC resource
    res = mcp.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "daw://track/mix/abc"}}
    )
    assert res["result"]["contents"][0]["text"] == plan_payload["abc"]

    # Edit ABC via MCP tool
    edited = plan_payload["abc"] + "% EDITED via MCP\n"
    r_edit = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "edit_abc", "arguments": {"track_id": "mix", "abc": edited}},
        }
    )
    assert r_edit["result"]["isError"] is False

    # Render via MCP tool
    r_render = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "render_region",
                "arguments": {
                    "track_id": "mix",
                    "start_bar": 1,
                    "end_bar": 5,
                    "params": {"style": "acoustic folk", "lyrics": "[Instrumental]"},
                },
            },
        }
    )
    assert r_render["result"]["isError"] is False
    take_payload = json.loads(r_render["result"]["content"][0]["text"])
    assert take_payload["params"]["used_provided_abc"] is True


def test_cli_abc_inspect_and_set(tmp_path, capsys):
    proj_dir = tmp_path / "cli-abc.daw"
    assert cli_main(["init", str(proj_dir), "--name", "CLI ABC", "--bpm", "96", "--key", "G"]) == 0
    assert cli_main(["add-track", str(proj_dir), "--id", "mix", "--name", "Mix", "--adapter", "yue2"]) == 0
    capsys.readouterr()

    score_file = tmp_path / "custom.abc"
    score_text = "X:1\nM:4/4\nL:1/16\nK:C\nV: Vocal\n\"Gmaj7\"G16|\n"
    score_file.write_text(score_text, encoding="utf-8")

    assert cli_main(["abc", str(proj_dir), "--track", "mix", "--set-file", str(score_file)]) == 0
    set_out = json.loads(capsys.readouterr().out)
    assert set_out["abc_artifact"] is not None

    assert cli_main(["abc", str(proj_dir), "--track", "mix"]) == 0
    assert capsys.readouterr().out == score_text

    assert cli_main(["abc", str(proj_dir), "--track", "mix", "--clear"]) == 0
    clear_out = json.loads(capsys.readouterr().out)
    assert clear_out["abc_artifact"] is None


def test_resolve_yue2_python_env_override(monkeypatch, tmp_path):
    fake_py = tmp_path / "python3"
    monkeypatch.setenv("YUE2_PYTHON", str(fake_py))
    assert resolve_yue2_python() == fake_py
    explicit = tmp_path / "other_py"
    assert resolve_yue2_python(explicit) == explicit
