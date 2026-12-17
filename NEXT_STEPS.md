# `daw` — Next Steps & Session Handoff

## Current State (Milestone 0.1 Complete)

The headless kernel (`daw-core`), deterministic CPU synth (`builtin_synth`), isolated YuE2 worker bridge (`YuE2Adapter` + `workers/yue2_worker.py`), CLI (`daw_cli`), and zero-dependency MCP stdio server (`daw_mcp`) are implemented and verified.

Run the verification suite anytime with:

```bash
cd /home/henri/daw
PYTHONPATH=src pytest -v
```

---

## Ordered Roadmap for Upcoming Sessions

### 1. Verify `YuE2Adapter` on Local GPU ✅
- [x] Run a live GPU smoke test against the local YuE2 environment (verified on Intel Arc XPU via `/home/henri/miniforge3/envs/YuE/bin/python3`; `resolve_yue2_python()` auto-detects installed `yue2` envs and still honors `YUE2_PYTHON`):
  ```bash
  cd /home/henri/daw
  PYTHONPATH=src python3 -m daw_cli.main init /tmp/yue2-smoke.daw --name "YuE2 Smoke" --bpm 96 --key G
  PYTHONPATH=src python3 -m daw_cli.main add-track /tmp/yue2-smoke.daw --id mix --name "Draft Mix" --role other --adapter yue2
  PYTHONPATH=src python3 -m daw_cli.main chords /tmp/yue2-smoke.daw --start-bar 1 --end-bar 5 --spec "1:Gmaj7 2:Em7 3:Am7 4:D7"
  PYTHONPATH=src python3 -m daw_cli.main render /tmp/yue2-smoke.daw --track mix --start-bar 1 --end-bar 5
  ```
- [x] Add `action="plan"` support to `YuE2Adapter` (`YuE2Adapter.plan`, `Project.plan_region`, `Project.edit_abc`, CLI `plan`/`abc`, MCP `plan_region`/`edit_abc` + `daw://track/<id>/abc`, and `abc_artifact` staleness tracking) so `daw` can request a symbolic plan (`score.abc`) first, inspect/edit it in the Project Graph, and render audio in a separate step.
- [x] Verify VRAM cleanup after `yue2_worker.py` exits so the next GPU worker always starts with full free VRAM (`pipe.close()` + `gc.collect()` before stdout flush; verified zero lingering processes and `allocated == 0` on XPU).

### 2. Build the `Analyzer` Workers & `Project.explode_mix()` ✅
- [x] **`workers/separator_worker.py` + `src/daw_adapters/separator.py`**: Isolated worker & `SeparatorAdapter` wrapping **BS-RoFormer** (`audio-separator`) and **Demucs** (`htdemucs_6s`/`htdemucs`) via `SEPARATOR_PYTHON` (plus zero-ML `backend="dsp"` for offline/CPU tests) to split a stereo mix into canonical stems (`lead_vocal`, `drums`, `bass`, `guitar`, `keys`, `other`).
- [x] **`workers/transcriber_worker.py` + `src/daw_adapters/transcriber.py`**: Isolated worker & `TranscriberAdapter` wrapping `librosa`/onset beat-tracking + **Basic Pitch** / **YourMT3+** / **SheetSage2** via `TRANSCRIBER_PYTHON` (plus zero-ML `backend="dsp"` for offline/CPU tests).
- [x] **Beat-warping in `daw_core/audio.py`**: Added `time_stretch`, `warp_to_beat_map` (with uniform-segment coalescing), `warp_to_grid` (`pyrubberband` → `ffmpeg rubberband` → `ffmpeg atempo` → linear fallback), and `extract_timbre_anchor` so drifting AI stems lock tightly to the master beat grid.
- [x] **`Project.explode_mix(...)` + CLI `explode` + MCP `explode_mix`**: Splits an extrapolated mix into beat-aligned tracks, transcribes each stem into its symbolic lane, extracts an 8–10s timbre anchor clip (`TrackIdentity(type="audio_anchor", ...)`), automatically preserves pinned seed bars untouched, and participates in `deps_hash` staleness tracking.
  > **Note for Phase 1 GPU quality**: Install `audio-separator` (or `demucs`) into `.venvs/separator` and `basic-pitch`/`librosa` (or `sheetsage`/`yourmt3`) into `.venvs/transcriber` (or set `SEPARATOR_PYTHON` / `TRANSCRIBER_PYTHON`) to switch from `backend="dsp"` to neural separation & transcription without changing any `daw` code.

### 3. Build Local Edit & Identity-Locking Adapters ✅
- [x] **`src/daw_adapters/sfizz.py`**: Deterministic MIDI (built-in SMF Type 0 encoder) → 48 kHz stereo renderer (`SfizzAdapter`) supporting `sfizz_render` (`.sfz`), `fluidsynth` (`.sf2` with GM role program mapping and auto-discovery of `/usr/share/sounds/sf2/TimGM6mb.sf2`), and optional `builtin_fallback`.
- [x] **Context audio wiring in `Project.render_region(...)` & `Project.inpaint_region(...)`**: Materializes ±2-bar `pre_roll`, `post_roll`, `window_base`, `anchor`, and active `sibling:<id>` stems into `GenerateRequest.context_audio` and `InpaintRequest.context_stems`.
- [x] **`workers/inpainter_worker.py` + `src/daw_adapters/inpainter.py`**: Isolated `InpainterAdapter` wrapping **ACE-Step** (`task="repaint"`) and **VampNet** via `INPAINTER_PYTHON` (plus zero-ML `backend="dsp"` for offline/CPU tests) for localized `[start_bar, end_bar)` audio/lyric regeneration.
- [x] **`workers/timbre_worker.py` + `src/daw_adapters/timbre_locker.py`**: Isolated `TimbreLockerAdapter` wrapping **Seed-VC** and **RVC** via `TIMBRE_PYTHON` (plus zero-ML `backend="dsp"` cepstral spectral-envelope transfer) anchored to `track.identity.artifact_sha256`, wired into `Project.lock_timbre(...)`, `Project.inpaint_region(..., lock_timbre=True)`, CLI (`inpaint`, `lock-timbre`), and MCP (`inpaint_region`, `lock_timbre`).

### 4. Pass the Phase 1 "4-Bar Lick" GPU Vertical Slice ✅
Executed the full 16-bar loop via [scripts/run_phase1_vertical_slice.py](./scripts/run_phase1_vertical_slice.py) + automated auditor [src/daw_core/audit.py](./src/daw_core/audit.py) on local Intel Arc XPU (`YuE2Adapter` + real `fluidsynth` + beat-warped `explode_mix` + `inpaint_region` + `lock_timbre`) and verified all 5 acceptance checks in [DESIGN.md](./DESIGN.md):
1. [x] Ingest 4-bar lick → beat-align + transcribe + pin bars `1..5`.
2. [x] Extrapolate to 16 bars (`YuE2Adapter` on Intel Arc XPU, 40.0 s / 1,920,000 samples @ 48 kHz).
3. [x] Explode to beat-aligned stems + symbolic lanes + 8–10 s identity anchors (`detected_bpm: 95.24` warped cleanly to 96.0 BPM grid).
4. [x] Perform two surgical 2-bar edits in bars `9..11`:
   - **Test A**: Edit 2 bars of bass notes → re-render deterministically (`sfizz` via host `fluidsynth` + `TimGM6mb.sf2`).
   - **Test B**: Edit 2 bars of vocal lyrics → `inpaint_region(..., lock_timbre=True)` → beat-aligned equal-power splice.
5. [x] Verified bit-identical pinned seed & untouched bars (also fixed 24-bit PCM `8388607 -> 8388608` 1-LSB FLAC roundtrip drift in `daw_core/store.py`), clean seams (`seam_jump <= 0.001`), exact grid lock (`1,920,000` samples), timbre continuity (`envelope_cosine: 0.9502`), and clean single-GPU VRAM handoff.

### 5. Live Human + LLM Co-Editing via MCP ✅
- [x] Expose all Phase 1 & co-editing tools/resources in `src/daw_mcp/server.py`: `ingest_seed`, `extrapolate`, `explode_mix`, `plan_region`, `edit_abc`, `inpaint_region`, `lock_timbre`, `set_sections`, `set_track_mix`, `select_take`, plus `daw://project/takes` and `daw://track/<id>/abc` resources and `--init-if-missing`.
- [x] Test a real live stdio JSON-RPC 2.0 bounded co-editing session (`tests/test_mcp_coediting.py`): pins seed lick + drums, blocks pinned mutations with `PinnedRegionError`, reharmonizes bars 9–16, renders two A/B takes, switches takes non-destructively via `select_take`, and verifies bit-identical pinned & untouched audio.
- [ ] *(Optional — host MCP client setup)* Register `daw-mcp` in your MCP client configuration when you want to drive a project directly from chat:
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

### 6. Decoupled Interactive Clients (Phase 3)
- [x] **Playback / Transport + Browser Multitrack GUI & Piano Roll (`src/daw_web/`)**: Zero-dependency Python HTTP/SSE daemon (`daw-web`) + browser WebAudio multitrack player (live mute/solo/gain/pan + loop + playhead), waveform peaks, diagonal-hatched pin overlays, A/B take selector, interactive piano roll, chord/ABC editors, and live auto-reload when CLI or MCP mutates the project on disk.
- [ ] *(Deferred — build on demand)* **CLAP / VST3 / LV2 Plugin Host Adapter**: Create a headless plugin renderer implementing the `Generator` (and optional effect-chain) protocol when an external plugin instrument/FX is actually needed.
- [ ] *(Optional)* Native desktop audio transport daemon or scriptable bridge to REAPER / Ardour.

---

## Known Small Improvements to Keep in Mind
- [x] Native key signatures & flat spellings in `export_yue2_abc` (`normalize_abc_key`, per-bar accidental tracking, sharp/flat key spelling matching `grid.key`).
- [x] Dedicated `.venv` for `/home/henri/daw` with native `soundfile` + `scipy` + `pytest`, plus isolated ML worker venvs under `.venvs/` (`separator`: PyTorch XPU + `audio-separator`, `transcriber`: `basic-pitch` ONNX + `librosa`, `inpainter`: PyTorch XPU + `ACE-Step 1.5`, `timbre`: PyTorch XPU + `Seed-VC`).
- [x] Crossfade collar extension (`collar_ms` / `GenerateRequest.collar_samples` + `trim_collar` + expanded inpainter mask collar) so neural boundary artifacts fall outside `[start_bar, end_bar)` while untouched audio stays bit-identical.
- [x] Immutable revision history (`list_revisions`, `diff_revisions`, `checkout_revision`, `undo`, `redo`) across `daw-core`, CLI, MCP, and `daw-web`.
