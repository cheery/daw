"""Live stdio JSON-RPC 2.0 MCP bounded co-editing session test.

Simulates a human + LLM co-editing workflow over the real `python3 -m daw_mcp.server` stdio process:
  1. Initialize project, ingest 4-bar seed lick (pinned bars 1..5), set sections & initial chords
  2. Extrapolate 16-bar arrangement and explode into stems
  3. Pin drums (bars 1..17) alongside pinned seed lick (bars 1..5)
  4. Ask the LLM to reharmonize bars 9..17 and render two A/B takes on keys[9..17)
  5. Verify pinned conflicts, pin enforcement, non-destructive A/B take switching, and bit-identical pinned audio.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from daw_adapters import default_registry
from daw_core import Project, audio_sha256
from daw_core.store import write_audio_file


class _StdioMCPClient:
    def __init__(self, project_dir: Path) -> None:
        env = dict(os.environ)
        src_dir = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = f"{src_dir}:{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_dir
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "daw_mcp.server",
                "--project",
                str(project_dir),
                "--init-if-missing",
                "--name",
                "Co-Edit Session",
                "--bpm",
                "120",
                "--key",
                "G",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._next_id = 1

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}) + "\n"
        )
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"MCP server exited prematurely; stderr={self.proc.stderr.read() if self.proc.stderr else ''}"
        reply = json.loads(line)
        assert reply["id"] == req_id
        return reply

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> tuple[bool, Any]:
        reply = self.request("tools/call", {"name": name, "arguments": arguments or {}})
        result = reply["result"]
        payload = json.loads(result["content"][0]["text"])
        return bool(result["isError"]), payload

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=10)


def _write_seed_lick(path: Path, bpm: float = 120.0, sr: int = 48000) -> None:
    dur = 4.0 * 4.0 * (60.0 / bpm)  # 4 bars = 8.0s
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    sig = (0.3 * np.sin(2.0 * math.pi * 196.0 * t) + 0.15 * np.sin(2.0 * math.pi * 392.0 * t)).astype(np.float32)
    write_audio_file(path, np.stack([sig, sig * 0.95], axis=-1), sr)


def test_live_stdio_mcp_bounded_coediting_ab_session(tmp_path):
    proj_dir = tmp_path / "coedit.daw"
    lick_wav = tmp_path / "seed.wav"
    _write_seed_lick(lick_wav, bpm=120.0)

    client = _StdioMCPClient(proj_dir)
    try:
        # 1. MCP Handshake + verify all Phase 1 tools are advertised
        init_res = client.request("initialize", {"clientInfo": {"name": "pytest", "version": "1.0"}})
        assert init_res["result"]["serverInfo"]["name"] == "daw-mcp"
        client.notify("notifications/initialized")

        tools_res = client.request("tools/list")
        tool_names = {t["name"] for t in tools_res["result"]["tools"]}
        for required in (
            "ingest_seed",
            "extrapolate",
            "explode_mix",
            "inpaint_region",
            "lock_timbre",
            "plan_region",
            "edit_abc",
            "set_sections",
            "set_track_mix",
            "select_take",
        ):
            assert required in tool_names

        # 2. Ingest 4-bar seed lick (auto-pinned bars 1..5) + transcribe notes
        is_err, ing = client.call_tool(
            "ingest_seed",
            {
                "audio_path": str(lick_wav),
                "track_id": "seed",
                "name": "Seed Lick",
                "role": "guitar",
                "start_bar": 1,
                "end_bar": 5,
                "pin": True,
                "transcribe": True,
                "transcriber_params": {"backend": "dsp"},
            },
        )
        assert not is_err, ing
        assert ing["clip"]["start_bar"] == 1 and ing["clip"]["end_bar"] == 5

        # Set song sections & initial 16-bar chords
        is_err, _ = client.call_tool(
            "set_sections",
            {
                "sections": [
                    {"name": "Intro", "start_bar": 1, "end_bar": 5},
                    {"name": "Verse", "start_bar": 5, "end_bar": 9},
                    {"name": "Chorus", "start_bar": 9, "end_bar": 17},
                ]
            },
        )
        assert not is_err

        is_err, _ = client.call_tool(
            "edit_chords",
            {
                "start_bar": 1,
                "end_bar": 17,
                "chords": [
                    {"bar": 1, "symbol": "Gmaj7"},
                    {"bar": 5, "symbol": "Em7"},
                    {"bar": 9, "symbol": "Am7"},
                    {"bar": 13, "symbol": "D7"},
                ],
            },
        )
        assert not is_err

        # 3. Extrapolate 16 bars & explode into beat-aligned stems
        is_err, ext_out = client.call_tool(
            "extrapolate",
            {"start_bar": 1, "end_bar": 17, "track_id": "draft_mix", "adapter": "builtin_synth", "seed": 11},
        )
        assert not is_err, ext_out
        assert ext_out["mode"] == "render"

        is_err, exp_out = client.call_tool(
            "explode_mix",
            {
                "source_track_id": "draft_mix",
                "start_bar": 1,
                "end_bar": 17,
                "separator_params": {"backend": "dsp"},
                "transcriber_params": {"backend": "dsp"},
            },
        )
        assert not is_err, exp_out
        assert exp_out["muted_source"] is True

        # 4. Human pins drums across the entire song (bars 1..17) so LLM cannot touch drums or seed lick
        is_err, _ = client.call_tool(
            "set_pin",
            {"track_id": "drums", "start_bar": 1, "end_bar": 17, "lock_audio": True, "lock_symbolic": True},
        )
        assert not is_err

        # Snapshot pinned seed, pinned drums, and untouched keys[1..9) directly from disk
        snap_proj = Project.open(proj_dir, registry=default_registry())
        seed_hash_before = audio_sha256(snap_proj.assemble_track_audio(snap_proj.data.get_track("seed"), 1, 5))
        drums_hash_before = audio_sha256(snap_proj.assemble_track_audio(snap_proj.data.get_track("drums"), 1, 17))
        keys_1_9_before = audio_sha256(snap_proj.assemble_track_audio(snap_proj.data.get_track("keys"), 1, 9))

        # 5. LLM tries to mutate pinned drums -> blocked with PinnedRegionError!
        is_err, blocked = client.call_tool(
            "render_region", {"track_id": "drums", "start_bar": 9, "end_bar": 17, "adapter": "builtin_synth"}
        )
        assert is_err is True
        assert blocked["type"] == "PinnedRegionError"

        # 6. LLM reharmonizes bars 9..17 (Option A) -> drums reports pinned_conflict, unpinned keys becomes stale
        is_err, reharm_a = client.call_tool(
            "edit_chords",
            {
                "start_bar": 9,
                "end_bar": 17,
                "chords": [
                    {"bar": 9, "symbol": "Cmaj7"},
                    {"bar": 11, "symbol": "Bm7"},
                    {"bar": 13, "symbol": "Am7"},
                    {"bar": 15, "symbol": "D7"},
                ],
            },
        )
        assert not is_err, reharm_a
        assert any(c["track_id"] == "drums" for c in reharm_a["pinned_conflicts"])
        keys_status = next(t for t in reharm_a["status"]["tracks"] if t["id"] == "keys")
        assert keys_status["clips"][0]["stale"] is True
        keys_clip_id = keys_status["clips"][0]["id"]

        # Render Take A on keys[9..17)
        is_err, take_a = client.call_tool(
            "render_region", {"track_id": "keys", "start_bar": 9, "end_bar": 17, "adapter": "builtin_synth", "seed": 101}
        )
        assert not is_err, take_a
        take_a_id = take_a["id"]
        hash_keys_a = audio_sha256(
            Project.open(proj_dir, registry=default_registry()).assemble_track_audio(
                Project.open(proj_dir, registry=default_registry()).data.get_track("keys"), 9, 17
            )
        )

        # LLM proposes Option B reharmonization for bars 9..17 and renders Take B on keys[9..17)
        is_err, _ = client.call_tool(
            "edit_chords",
            {
                "start_bar": 9,
                "end_bar": 17,
                "chords": [
                    {"bar": 9, "symbol": "Em7"},
                    {"bar": 11, "symbol": "A7"},
                    {"bar": 13, "symbol": "Dm7"},
                    {"bar": 15, "symbol": "G7"},
                ],
            },
        )
        assert not is_err
        is_err, take_b = client.call_tool(
            "render_region", {"track_id": "keys", "start_bar": 9, "end_bar": 17, "adapter": "builtin_synth", "seed": 202}
        )
        assert not is_err, take_b
        take_b_id = take_b["id"]
        assert take_b["parent_take_id"] == take_a_id

        # Inspect daw://project/takes resource for A/B comparison
        takes_res = client.request("resources/read", {"uri": "daw://project/takes"})
        takes_map = json.loads(takes_res["result"]["contents"][0]["text"])
        assert take_a_id in takes_map and take_b_id in takes_map

        hash_keys_b = audio_sha256(
            Project.open(proj_dir, registry=default_registry()).assemble_track_audio(
                Project.open(proj_dir, registry=default_registry()).data.get_track("keys"), 9, 17
            )
        )
        assert hash_keys_a != hash_keys_b

        # Switch non-destructively back to Take A via select_take!
        is_err, sel = client.call_tool(
            "select_take", {"track_id": "keys", "clip_id": keys_clip_id, "take_id": take_a_id}
        )
        assert not is_err, sel
        assert sel["active_take_id"] == take_a_id

        # Adjust track mix & bounce final stereo mix
        is_err, mix_res = client.call_tool("set_track_mix", {"track_id": "keys", "gain_db": -1.5, "pan": 0.2})
        assert not is_err, mix_res
        is_err, bounce_res = client.call_tool("bounce_mix", {"start_bar": 1, "end_bar": 17, "export_stems": False})
        assert not is_err, bounce_res
        assert Path(bounce_res["output"]).is_file()

        # Final invariant audit: pinned seed, pinned drums, untouched keys[1..9) are 100% bit-identical,
        # and selecting Take A restored Take A's exact audio on keys[9..17)!
        final_proj = Project.open(proj_dir, registry=default_registry())
        assert audio_sha256(final_proj.assemble_track_audio(final_proj.data.get_track("seed"), 1, 5)) == seed_hash_before
        assert audio_sha256(final_proj.assemble_track_audio(final_proj.data.get_track("drums"), 1, 17)) == drums_hash_before
        assert audio_sha256(final_proj.assemble_track_audio(final_proj.data.get_track("keys"), 1, 9)) == keys_1_9_before
        assert audio_sha256(final_proj.assemble_track_audio(final_proj.data.get_track("keys"), 9, 17)) == hash_keys_a
    finally:
        client.close()
