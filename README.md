# `daw`

A modular, local-first hybrid generative DAW where playback, VST/plugin hosting, GUI, piano roll, CLI, and LLM/MCP control are decoupled clients or pluggable modules attached to a small headless kernel (`daw-core`).

- [CHARTER.md](./CHARTER.md) — Vision, principles, creative workflow, and roadmap.
- [DESIGN.md](./DESIGN.md) — Phase 0 `project.json` schema, core engine design, and Phase 1 "4-bar lick" vertical slice blueprint.
- [NEXT_STEPS.md](./NEXT_STEPS.md) — Actionable checklist and handoff notes for upcoming sessions.

## Quickstart (CPU — zero ML dependencies)

```bash
# Run the test suite directly (requires Python 3.12+, numpy, pytest)
PYTHONPATH=src pytest

# Or install editable with uv
uv pip install -e ".[dev]"
```

### Example CLI workflow

```bash
PYTHONPATH=src python3 -m daw_cli.main init demo.daw --name "Demo" --bpm 96 --key G
PYTHONPATH=src python3 -m daw_cli.main add-track demo.daw --id keys --name Keys --role keys
PYTHONPATH=src python3 -m daw_cli.main chords demo.daw --start-bar 1 --end-bar 5 --spec "1:Gmaj7 2:Em7 3:Am7 4:D7"
PYTHONPATH=src python3 -m daw_cli.main render demo.daw --track keys --start-bar 1 --end-bar 5
PYTHONPATH=src python3 -m daw_cli.main bounce demo.daw --stems
```

### Running the lightweight browser UI (`daw-web`)

```bash
PYTHONPATH=src python3 -m daw_web.server --project /path/to/demo.daw --port 8765 --init-if-missing
```

Open `http://127.0.0.1:8765/` for WebAudio multitrack playback (live mute/solo/gain/pan), waveform peaks, drag-to-select bars, pin-lock overlays, A/B take switching, interactive piano roll, chord/ABC editors, and automatic SSE live sync when CLI or MCP modifies the same `.daw` project.

### Running the MCP server

```bash
PYTHONPATH=src python3 -m daw_mcp.server --project /path/to/demo.daw --init-if-missing
```

MCP client configuration example:

```json
{
  "mcpServers": {
    "daw": {
      "command": "python3",
      "args": ["-m", "daw_mcp.server", "--project", "/path/to/my-song.daw", "--init-if-missing"],
      "env": {
        "PYTHONPATH": "/home/henri/daw/src"
      }
    }
  }
}
```

Exposed MCP tools include `project_status`, `add_track`, `set_sections`, `set_track_mix`, `ingest_seed`, `extrapolate`, `explode_mix`, `set_pin`, `unpin`, `edit_chords`, `edit_symbolic`, `plan_region`, `edit_abc`, `render_region`, `inpaint_region`, `lock_timbre`, `select_take`, `bounce_mix`, and `export_abc`, plus resources `daw://project/overview`, `daw://project/chords`, `daw://project/takes`, `daw://track/<id>/symbolic`, and `daw://track/<id>/abc`.

### Using the YuE2 adapter (isolated worker)

`YuE2Adapter` drives an existing local YuE2 installation via `workers/yue2_worker.py`, auto-detecting the installed environment (checking `/home/henri/YuE/.venv/bin/python` and `/home/henri/miniforge3/envs/YuE/bin/python3`, overridable with `YUE2_PYTHON`).

Two-step symbolic planning (`score.abc`) → edit → render workflow:

```bash
PYTHONPATH=src python3 -m daw_cli.main plan demo.daw --track mix --start-bar 1 --end-bar 5 --style "warm acoustic folk" --lyrics "[Instrumental]"
PYTHONPATH=src python3 -m daw_cli.main abc demo.daw --track mix > /tmp/score.abc
# (inspect / edit /tmp/score.abc)
PYTHONPATH=src python3 -m daw_cli.main abc demo.daw --track mix --set-file /tmp/score.abc
PYTHONPATH=src python3 -m daw_cli.main render demo.daw --track mix --start-bar 1 --end-bar 5 --style "warm acoustic folk" --lyrics "[Instrumental]"
```
