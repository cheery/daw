"""End-to-end tests for universal Provenance across daw_core, daw_cli, daw_mcp, and daw_web."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import numpy as np

from daw_adapters import default_registry
from daw_cli.main import main as cli_main
from daw_core import NoteEvent, Project, Provenance, ProvenanceInput
from daw_core.store import write_audio_file
from daw_mcp.server import DawMCPServer
from daw_web.server import create_server


def test_universal_provenance_across_core_cli_mcp_and_web(tmp_path, capsys):
    sr = 48000
    proj_dir = tmp_path / "prov_demo.daw"
    proj = Project.init(proj_dir, name="Provenance Demo", bpm=120.0, key="Am", registry=default_registry())

    # 1. Project-level provenance exists on init
    assert proj.data.provenance is not None
    assert proj.data.provenance.operation == "init"
    assert proj.data.provenance.params["bpm"] == 120.0

    # 2. Ingest external audio -> sets identity + take provenance
    seed_wav = tmp_path / "lick.wav"
    t = np.arange(sr * 4, dtype=np.float32) / float(sr)
    sig = (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    write_audio_file(seed_wav, np.stack([sig, sig], axis=-1), sr)
    seed_clip = proj.ingest_audio_seed(seed_wav, track_id="guitar", name="Guitar", role="guitar", start_bar=1, end_bar=3, pin=False)
    seed_take = proj.data.takes[seed_clip.active_take_id]
    assert seed_take.provenance is not None
    assert seed_take.provenance.operation == "ingest_audio_seed"
    assert any(i.kind == "external_file" and "lick.wav" in i.ref for i in seed_take.provenance.inputs)
    assert proj.data.get_track("guitar").identity.provenance is not None
    assert proj.data.get_track("guitar").identity.provenance.operation == "ingest_audio_seed"

    # 3. Symbolic edit + render_region -> tracks symbolic guide + timbre anchor + parameters
    proj.add_track("lead", "Lead", role="synth", adapter="builtin_synth")
    proj.edit_symbolic(
        "lead",
        1,
        5,
        notes=[
            NoteEvent(id="n1", start_tick=0, duration_ticks=960, pitch=69, velocity=100),
            NoteEvent(id="n2", start_tick=1920, duration_ticks=960, pitch=72, velocity=100),
        ],
    )
    lead_tr = proj.data.get_track("lead")
    assert lead_tr.symbolic.provenance is not None
    assert lead_tr.symbolic.provenance.operation == "edit_symbolic"

    render_tk = proj.render_region("lead", 1, 5, seed=123)
    assert render_tk.provenance is not None
    assert render_tk.provenance.operation == "render_region"
    assert render_tk.provenance.producer == "builtin_synth"
    assert render_tk.provenance.seed == 123
    assert any(i.kind == "symbolic" and i.role == "symbolic_guide" for i in render_tk.provenance.inputs)

    # 4. Split clip -> preserves parent lineage from render_tk
    left_c, right_c = proj.split_clip("lead", 3)
    left_tk = proj.data.takes[left_c.active_take_id]
    assert left_tk.provenance is not None
    assert left_tk.provenance.operation == "split_clip"
    assert left_tk.provenance.params["side"] == "left"
    assert any(i.kind == "take" and i.ref == render_tk.id for i in left_tk.provenance.inputs)

    # 5. Comp region from lead into guitar -> multi-hop lineage DAG (comp -> split -> render + guitar base!)
    comp_tk = proj.comp_region("guitar", "lead", 1, 3, crossfade_ms=20.0)
    assert comp_tk.provenance is not None
    assert comp_tk.provenance.operation == "comp_region"
    lineage = proj.trace_lineage(comp_tk.id)
    ancestor_ids = {a["take_id"] for a in lineage["ancestors"]}
    assert seed_take.id in ancestor_ids
    assert left_tk.id in ancestor_ids
    # Multi-hop: left_tk ancestor resolves back to render_tk!
    left_node = next(a for a in lineage["ancestors"] if a["take_id"] == left_tk.id)
    assert any(g["take_id"] == render_tk.id for g in left_node["ancestors"])

    # 6. Bounce writes <output>.provenance.json sidecar & records bounce in project.data.bounces
    bounce_res = proj.bounce(start_bar=1, end_bar=5)
    prov_file = Path(bounce_res["provenance_file"])
    assert prov_file.is_file()
    sidecar = json.loads(prov_file.read_text(encoding="utf-8"))
    assert sidecar["provenance"]["operation"] == "bounce"
    bounce_take_refs = {i["ref"] for i in sidecar["provenance"]["inputs"] if i["kind"] == "take"}
    assert comp_tk.id in bounce_take_refs
    assert left_tk.id in bounce_take_refs
    assert len(proj.data.bounces) == 1

    # Save & reopen verifies full JSON roundtrip of all provenance fields
    proj.save()
    reopened = Project.open(proj_dir, registry=default_registry())
    assert reopened.data.provenance is not None
    assert reopened.data.takes[comp_tk.id].provenance is not None
    assert reopened.data.takes[comp_tk.id].provenance.operation == "comp_region"
    assert len(reopened.data.bounces) == 1

    # 7. CLI: `daw provenance <proj> --take <id>`
    assert cli_main(["provenance", str(proj_dir), "--take", comp_tk.id]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["kind"] == "take"
    assert cli_out["lineage"]["take_id"] == comp_tk.id

    # 8. MCP: `get_provenance` tool & `daw://project/provenance` resource
    mcp = DawMCPServer(reopened)
    res_list = mcp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "resources/list"})
    assert any(r["uri"] == "daw://project/provenance" for r in res_list["result"]["resources"])
    res_read = mcp.handle_message(
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read", "params": {"uri": "daw://project/provenance"}}
    )
    proj_prov_doc = json.loads(res_read["result"]["contents"][0]["text"])
    assert proj_prov_doc["kind"] == "project"
    assert len(proj_prov_doc["bounces"]) == 1

    tool_call = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "get_provenance", "arguments": {"clip_id": left_c.id}},
        }
    )
    assert tool_call["result"]["isError"] is False
    clip_prov = json.loads(tool_call["result"]["content"][0]["text"])
    assert clip_prov["kind"] == "clip"
    assert clip_prov["clip_id"] == left_c.id

    # 9. Web API: `GET /api/provenance` & `/api/project` includes provenance on every take
    srv = create_server(proj_dir, host="127.0.0.1", port=0)
    host, port = srv.server_address
    base = f"http://{host}:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"{base}/api/project", timeout=10) as r:
            p_json = json.loads(r.read().decode("utf-8"))
        assert p_json["project_provenance"]["operation"] == "init"
        lead_web = next(tr for tr in p_json["tracks"] if tr["id"] == "lead")
        assert lead_web["symbolic_provenance"]["operation"] == "edit_symbolic"
        assert lead_web["clips"][0]["takes_meta"][0]["provenance"]["operation"] == "split_clip"

        with urllib.request.urlopen(f"{base}/api/provenance?take_id={comp_tk.id}", timeout=10) as r:
            web_prov = json.loads(r.read().decode("utf-8"))
        assert web_prov["kind"] == "take"
        assert web_prov["lineage"]["take_id"] == comp_tk.id

        # 10. Instant CPU guide-melody preview (solo and over backing mix) before GPU render
        for with_mix in (False, True):
            req = urllib.request.Request(
                f"{base}/api/tracks/lead/guide-preview",
                data=json.dumps({"start_bar": 1, "end_bar": 3, "with_mix": with_mix}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                wav_data = r.read()
            assert wav_data[:4] == b"RIFF" and len(wav_data) > 44000

        # 11. Web API: horizontal copy_region (`POST /api/tracks/lead/copy-region`)
        copy_req = urllib.request.Request(
            f"{base}/api/tracks/lead/copy-region",
            data=json.dumps(
                {
                    "source_track_id": "lead",
                    "src_start_bar": 1,
                    "src_end_bar": 3,
                    "dest_bar": 5,
                    "crossfade_ms": 15.0,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(copy_req, timeout=10) as r:
            copy_resp = json.loads(r.read().decode("utf-8"))
        assert copy_resp["take"]["provenance"]["operation"] == "copy_region"
        assert copy_resp["take"]["provenance"]["params"]["src_bars"] == [1, 3]
        assert copy_resp["take"]["provenance"]["params"]["dest_bars"] == [5, 7]
        assert any(i["role"] == "copy_source" and i["ref"] == left_tk.id for i in copy_resp["take"]["provenance"]["inputs"])
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5)


def test_copy_region_horizontal_and_cross_clip_splice_provenance(tmp_path):
    """Verify horizontal copy_region, MCP copy_region, and partial cross-clip overlap splicing."""
    proj_dir = tmp_path / "copy_and_splice.daw"
    proj = Project.init(proj_dir, name="Copy & Splice", bpm=120.0, key="C", registry=default_registry())
    proj.add_track("lead", "Lead", role="synth", adapter="builtin_synth")
    proj.add_track("harmony", "Harmony", role="synth", adapter="builtin_synth")
    proj.edit_symbolic(
        "lead",
        1,
        5,
        notes=[
            NoteEvent(id="n1", start_tick=0, duration_ticks=1920, pitch=60, velocity=110),
            NoteEvent(id="n2", start_tick=1920, duration_ticks=1920, pitch=64, velocity=110),
            NoteEvent(id="n3", start_tick=3840, duration_ticks=1920, pitch=67, velocity=110),
            NoteEvent(id="n4", start_tick=5760, duration_ticks=1920, pitch=72, velocity=110),
        ],
    )

    # Render [1..5) and split at bar 3 -> two adjacent clips [1..3) and [3..5)
    orig_tk = proj.render_region("lead", 1, 5, seed=10)
    c_left, c_right = proj.split_clip("lead", 3)
    left_id = c_left.active_take_id
    right_id = c_right.active_take_id

    # 1. Horizontal same-track copy: [1..3) -> bar 5 (landing at [5..7))
    copied_tk = proj.copy_region("lead", 1, 3, dest_bar=5, crossfade_ms=10.0)
    assert copied_tk.provenance is not None
    assert copied_tk.provenance.operation == "copy_region"
    lead_tr = proj.data.get_track("lead")
    src_audio = proj.assemble_track_audio(lead_tr, 1, 3)
    dst_audio = proj.assemble_track_audio(lead_tr, 5, 7)
    assert np.allclose(src_audio, dst_audio, atol=1e-4)
    lin = proj.trace_lineage(copied_tk.id)
    assert any(a["take_id"] == left_id for a in lin["ancestors"])
    left_node = next(a for a in lin["ancestors"] if a["take_id"] == left_id)
    assert any(g["take_id"] == orig_tk.id for g in left_node["ancestors"])

    # 2. Cross-clip partial overlap render: render [2..4) spanning the seam between [1..3) and [3..5)
    bar1_before = proj.assemble_track_audio(lead_tr, 1, 2).copy()
    bar4_before = proj.assemble_track_audio(lead_tr, 4, 5).copy()
    seam_tk = proj.render_region("lead", 2, 4, seed=99)
    assert seam_tk.provenance is not None
    spliced_refs = {i.ref for i in seam_tk.provenance.inputs if i.role == "spliced_base"}
    assert left_id in spliced_refs
    assert right_id in spliced_refs
    # Outer untouched bars [1..2) and [4..5) must stay intact (allowing crossfade at edges)
    bar1_after = proj.assemble_track_audio(lead_tr, 1, 2)
    bar4_after = proj.assemble_track_audio(lead_tr, 4, 5)
    assert np.allclose(bar1_before[: len(bar1_before) // 2], bar1_after[: len(bar1_after) // 2], atol=1e-4)
    assert np.allclose(bar4_before[len(bar4_before) // 2 :], bar4_after[len(bar4_after) // 2 :], atol=1e-4)

    # 3. MCP copy_region tool: cross-track horizontal copy lead [5..7) -> harmony @ bar 9
    proj.save()
    mcp = DawMCPServer(proj)
    res = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 42,
            "method": "tools/call",
            "params": {
                "name": "copy_region",
                "arguments": {
                    "source_track_id": "lead",
                    "src_start_bar": 5,
                    "src_end_bar": 7,
                    "dest_bar": 9,
                    "target_track_id": "harmony",
                },
            },
        }
    )
    assert res["result"]["isError"] is False
    mcp_tk = json.loads(res["result"]["content"][0]["text"])
    assert mcp_tk["provenance"]["operation"] == "copy_region"
    assert mcp_tk["provenance"]["params"]["target_track_id"] == "harmony"
    assert mcp_tk["provenance"]["params"]["dest_bars"] == [9, 11]
    assert any(i["role"] == "copy_source" and i["ref"] == copied_tk.id for i in mcp_tk["provenance"]["inputs"])
