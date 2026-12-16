# `daw` — Phase 0 & Phase 1 Design Specification

This document translates [CHARTER.md](./CHARTER.md) into concrete engineering artifacts:
1. **Phase 0**: Repository layout, `project.json` schema, `daw-core` internals (beat grid, staleness engine, audio splice/bounce, isolated worker protocol), and pluggable adapter contracts.
2. **Phase 1**: The end-to-end **"4-Bar Lick" vertical slice** on a single laptop GPU, including the open-source adapter stack and acceptance checks.

---

## 1. Repository Layout (`/home/henri/daw`)

`daw-core` has **zero ML dependencies** (only Python 3.12, `numpy`, `soundfile`, `scipy`, and `pydantic`). Heavy ML models and audio plugins run as **isolated external workers** behind clean adapter interfaces so conflicting PyTorch/CUDA/Python environments never collide.

```text
/home/henri/daw/
├── CHARTER.md
├── DESIGN.md
├── pyproject.toml                 # Managed with `uv`; lightweight core deps only
├── src/
│   ├── daw_core/                  # Headless DAW kernel (zero ML deps)
│   │   ├── schema.py              # Pydantic models for project.json (v1)
│   │   ├── grid.py                # Beat/bar <-> ticks <-> sample conversion & tempo map
│   │   ├── store.py               # Content-addressed immutable artifact store (SHA-256)
│   │   ├── graph.py               # Dependency hashing, pin enforcement, staleness diff
│   │   ├── audio.py               # Beat-aligned slice, warp, crossfade, mix/bounce
│   │   ├── project.py             # High-level Project API (load, save, mutate, render)
│   │   ├── worker.py              # Sequential GPU job queue + subprocess worker protocol
│   │   └── protocols.py           # Adapter Protocol definitions (4 adapter families)
│   ├── daw_adapters/              # Thin adapter clients (delegate to isolated runtimes)
│   │   ├── builtin_synth.py       # Deterministic sine/poly synth (for fast CPU tests)
│   │   ├── sfizz.py               # Deterministic MIDI -> SFZ sample renderer
│   │   ├── yue2.py                # Wraps existing /home/henri/YuE/.venv as a worker
│   │   ├── separator.py           # BS-RoFormer / Demucs stem separation worker
│   │   ├── transcriber.py         # SheetSage2 / Basic Pitch / beat-tracker worker
│   │   ├── inpainter.py           # ACE-Step repaint / VampNet worker
│   │   └── timbre_locker.py       # Seed-VC / RVC / RAVE worker
│   ├── daw_cli/                   # Thin CLI client over daw_core
│   │   └── main.py
│   └── daw_mcp/                   # Thin MCP server over daw_core (Phase 2)
│       └── server.py
├── workers/                       # Standalone worker scripts invoked in per-model venvs
│   ├── yue2_worker.py
│   ├── separator_worker.py
│   ├── transcriber_worker.py
│   ├── inpainter_worker.py
│   └── timbre_worker.py
└── tests/
    ├── test_grid.py
    ├── test_graph_pins.py
    ├── test_audio_splice.py
    └── test_vertical_slice_cpu.py
```

---

## 2. Project Directory & `project.json` Schema (v1)

### On-Disk Project Layout

```text
my-song.daw/
├── project.json                   # Current project graph (human- and LLM-readable)
├── history/                       # Immutable snapshots of prior project.json revisions
│   └── rev-0001.json
├── store/                         # Content-addressed immutable artifacts (SHA-256)
│   ├── a3f9...flac                # 48 kHz stereo PCM_24 canonical audio takes/stems
│   ├── 8b12...json                # Symbolic lanes / transcription sidecars
│   └── 4c01...abc                 # ABC score projections (e.g., for YuE2 / SheetSage2)
└── bounces/                       # Rendered stereo mixes & exported stems
    └── mix-rev-0003.flac
```

### Canonical Internal Conventions
- **Audio format**: `48000 Hz`, stereo (`2 channels`), `float32` in memory, `PCM_24 FLAC` in `store/`. (Matches YuE2's native 48 kHz stereo output without resampling.)
- **Musical time**: All musical positions use **1-indexed `bar`** and **integer `ticks` at `ppq = 960` per quarter note** (divisible by 2, 3, 4, 5, 6, 8, 12, 16, 32, 64—no floating-point drift across triplets or 1/32 grids). Human/LLM interfaces (CLI & MCP) accept and display convenient bar/beat notation (e.g., `bar 5, beat 1.5`) and convert losslessly to ticks.
- **Bar ranges**: `[start_bar, end_bar)` half-open intervals (so bars 1–4 is `start_bar: 1, end_bar: 5`, length = 4 bars, no off-by-one overlap bugs).

### `project.json` Example

```json
{
  "schema_version": "daw-v1",
  "id": "midnight-riff",
  "name": "Midnight Riff",
  "revision": 3,
  "sample_rate": 48000,
  "ppq": 960,
  "grid": {
    "key": "G",
    "tempo_events": [
      { "tick": 0, "bpm": 96.0 }
    ],
    "time_signatures": [
      { "bar": 1, "numerator": 4, "denominator": 4 }
    ],
    "sections": [
      { "name": "Intro", "start_bar": 1, "end_bar": 5 },
      { "name": "Verse 1", "start_bar": 5, "end_bar": 13 },
      { "name": "Chorus 1", "start_bar": 13, "end_bar": 21 }
    ],
    "chords": [
      { "tick": 0, "symbol": "Gmaj7" },
      { "tick": 3840, "symbol": "Em7" },
      { "tick": 7680, "symbol": "Am7" },
      { "tick": 11520, "symbol": "D7" }
    ]
  },
  "tracks": [
    {
      "id": "guitar",
      "name": "Seed Guitar",
      "role": "guitar",
      "mix": { "gain_db": 0.0, "pan": -0.2, "mute": false, "solo": false },
      "identity": {
        "type": "audio_anchor",
        "artifact_sha256": "a3f9...",
        "anchor_range_bars": [1, 5],
        "prompt": "clean warm neck-pickup electric guitar, light spring reverb"
      },
      "default_renderer": {
        "adapter": "ace_step_repaint",
        "params": {}
      },
      "pins": [
        { "start_bar": 1, "end_bar": 5, "lock_audio": true, "lock_symbolic": true }
      ],
      "symbolic": {
        "notes_artifact": "8b12...",
        "lyrics": []
      },
      "clips": [
        {
          "id": "clip-guitar-01",
          "start_bar": 1,
          "end_bar": 5,
          "active_take_id": "take-seed-01",
          "takes": ["take-seed-01"],
          "stale": false,
          "stale_reasons": []
        },
        {
          "id": "clip-guitar-02",
          "start_bar": 5,
          "end_bar": 13,
          "active_take_id": "take-gen-04",
          "takes": ["take-gen-04"],
          "stale": true,
          "stale_reasons": ["chords changed in bars 9-12"]
        }
      ]
    }
  ],
  "takes": {
    "take-seed-01": {
      "artifact_sha256": "a3f9...",
      "adapter": "ingest_audio",
      "params": { "source_filename": "lick.wav", "warped_to_grid": true },
      "seed": null,
      "deps_hash": "e104...",
      "parent_take_id": null,
      "created_at": "2026-12-16T21:10:00Z",
      "metrics": { "duration_sec": 10.0, "peak_dbfs": -3.2 }
    }
  }
}
```

### Symbolic Event Artifact (`notes_artifact` JSON)
Stored cleanly per track so piano-roll clients, MCP tools, MIDI exporters, and ABC projectors all read one canonical format:

```json
{
  "ppq": 960,
  "notes": [
    { "id": "n1", "start_tick": 0, "duration_ticks": 480, "pitch": 67, "velocity": 96 }
  ],
  "lyrics": [
    { "start_tick": 0, "text": "Hold", "note_ids": ["n1"] }
  ]
}
```

---

## 3. Core Engine Mechanics (`daw-core`)

### A. Beat-Aligned Audio Splicing & Crossfading
Every clip covers `[start_bar, end_bar)`. To avoid clicks, boundary artifacts, or abrupt reverb cuts when locally editing bars `[A, B)`:
1. **Pre-roll / post-roll context**: Renderers and inpainters receive surrounding context (e.g., 2 bars before `A` and 2 bars after `B`) plus the active audio of all other tracks in that window.
2. **Sample-exact grid placement**: Output audio is trimmed/aligned to `[tick_to_sample(A), tick_to_sample(B))` plus a small overlap collar (default **20 ms**; configurable up to 100 ms for reverberant stems).
3. **Equal-power crossfade**: At non-silent clip seams, `daw_core.audio` applies a cosine/sine equal-power crossfade across the collar so the untouched audio outside `[A, B)` remains **bit-identical** outside the tiny crossfade collar.
4. **Tempo warping**: Imported samples or drifting AI stems are optionally beat-warped onto the master grid (using `pyrubberband` if installed, or `ffmpeg`/`scipy` phase-vocoder fallback).

### B. Pin Enforcement & Staleness Graph
Every take stores `deps_hash = sha256(canonical_json({grid_slice, chords_slice, symbolic_slice, track_identity, renderer, context_stem_hashes}))`.

When any mutation occurs (e.g., `edit_chords(9, 13, ...)`):
- `graph.recompute_staleness(project)` recalculates expected hashes for every clip.
- If a clip's `deps_hash` changed:
  - **Unpinned clip**: marked `stale = True` with exact reasons (`"chords changed in bars 9-12"`). Nothing is overwritten automatically; the user or MCP agent explicitly calls `render_region(...)`.
  - **Pinned clip (`lock_audio = True`)**: `render_region` **refuses** to mutate it (raises `PinnedRegionError`) unless explicitly unlocked first; `graph.status()` reports a non-destructive `pinned_conflict` notice.

### C. Sequential GPU Worker Protocol
To stay reliable on one laptop GPU without dependency conflicts:
- Each ML adapter runs as a short-lived (or idle-timed-out) **subprocess worker** launched with its own Python executable (e.g., `/home/henri/YuE/.venv/bin/python workers/yue2_worker.py`).
- **Transport**: Line-delimited JSON over `stdin`/`stdout` (progress/logs on `stderr`), exchanging file paths inside `store/` or a scratch dir—never huge raw audio blobs over JSON.
- **VRAM arbitration**: `WorkerManager` maintains a single GPU lock (`max_concurrent_gpu_jobs = 1`). Before launching GPU worker B, it cleanly shuts down GPU worker A so CUDA memory is completely returned to the OS. CPU workers (`sfizz`, `builtin_synth`, audio bounce, symbolic checks) can run freely without touching the GPU lock.

---

## 4. Pluggable Adapter Contracts (`daw_core/protocols.py`)

All four adapter families share one simple job lifecycle (`request -> immutable store artifacts + metadata`):

```python
class Analyzer(Protocol):
    """Audio -> beats, stems, chords, symbolic notes, or lyrics."""
    name: str
    requires_gpu: bool
    def analyze(self, req: AnalyzeRequest) -> AnalyzeResult: ...

class Generator(Protocol):
    """(Grid, Symbolic, Prompt, TrackIdentity, Context) -> Audio."""
    name: str
    requires_gpu: bool
    def generate(self, req: GenerateRequest) -> RenderResult: ...

class Inpainter(Protocol):
    """(BaseAudio, MaskBars, ContextStems, Symbolic, TrackIdentity) -> Audio."""
    name: str
    requires_gpu: bool
    def inpaint(self, req: InpaintRequest) -> RenderResult: ...

class TimbreLocker(Protocol):
    """(SourceAudio, ReferenceAnchorAudio) -> Identity-Matched Audio."""
    name: str
    requires_gpu: bool
    def match_timbre(self, req: TimbreRequest) -> RenderResult: ...
```

Notice how future traditional DAW integrations fit straight into `Generator` (and an optional `AudioProcessor` effect chain):
- `SfizzAdapter(Generator)`: renders `symbolic.notes` → 48 kHz stereo FLAC via SFZ sample library.
- `PluginHostAdapter(Generator)` *(later)*: hosts a VST3/CLAP/LV2 instrument via headless plugin runner (e.g., Pedalboard / Carla / custom CLAP host) with the exact same `Render(track, bar_range, context) -> Audio` contract.

---

## 5. Phase 1 Blueprint: The "4-Bar Lick" Vertical Slice

Before building any GUI or MCP polish, Phase 1 proves the entire creative loop end-to-end on one real 4-bar lick on your laptop.

### Stage-by-Stage Data Flow

| Stage | Operation | Initial Open-Source Adapter | Artifact Produced |
|---|---|---|---|
| **1. Ingest** | Load 4-bar audio lick (or MIDI), align to BPM grid, transcribe notes + chords, pin bars `1..5` | `BeatTracker` + `BasicPitch` (instruments) or `SheetSage2` (vocal/lead) | `track:seed` (pinned audio + symbolic), master `chords[1..5]` |
| **2. Extrapolate** | Expand 4-bar motif into a 16-bar arrangement | **Path A**: `YuE2Adapter` (reusing `/home/henri/YuE/.venv` with 16-bar ABC skeleton)<br>**Path B**: `ACEStepAdapter` (audio-conditioned extend from seed lick) | Draft 16-bar stereo mix (`48 kHz`) + plan |
| **3. Explode** | Split draft mix into stems, beat-align stems to master grid, transcribe stems to symbolic lanes, extract 8s timbre anchors, mute draft's overlap on pinned seed bars `1..5` | `BSRoFormerAdapter` (or `Demucs`) + `BasicPitch` / `SheetSage2` | Tracks `drums`, `bass`, `keys`, `lead_vocal` (aligned audio + symbolic + identity anchors) |
| **4. Local Edit (Test A — Symbolic)** | Edit 2 bars of `bass` notes (`bars 9..11`) | `SfizzAdapter` (or `BuiltinSynth` in smoke tests) | New take for `bass[9..11]` spliced seamlessly; all other tracks & bars untouched |
| **4. Local Edit (Test B — Neural + Identity Lock)** | Edit 2 bars of `lead_vocal` (new lyric/melody or local repaint) | `ACEStepInpainter` or `DiffSinger` → `SeedVCAdapter` (anchored to `lead_vocal` timbre clip) | New take for `lead_vocal[9..11]` with matched singer voice, equal-power crossfaded into track |
| **5. Bounce & Audit** | Mix all active takes to stereo FLAC + run automated invariants | `daw_core.audio.bounce` | `bounces/mix.flac` + audit report |

### Phase 1 Acceptance Criteria (How We Know It Works)
1. **Zero collateral damage**: SHA-256 of pinned `seed[1..5]` and every untouched track/bar audio segment is **bit-identical** before and after Stage 4 edits.
2. **Grid lock**: Every exploded stem and locally edited 2-bar insert lands on beat 1 of bar 9 and bar 11 with no audible tempo drift.
3. **Clean seams**: Equal-power crossfades at bars 9 and 11 produce zero clicks/pops.
4. **Identity continuity**: In Test B, the singer's voice in bars 9–11 audibly matches the surrounding bars 5–8 and 12–16.
5. **Single-laptop-GPU reliability**: The full pipeline completes cleanly under the sequential GPU worker lock with zero OOMs and zero Python dependency clashes between adapters.

---

## 6. Recommended Build Order

1. **Milestone 0.1 — `daw-core` + CLI + CPU Tests**: Scaffold `pyproject.toml`, `schema.py`, `grid.py`, `store.py`, `graph.py`, `audio.py`, `worker.py`, `builtin_synth.py`, and `daw_cli`. Verify full project lifecycle (init → ingest → pin → edit chords → staleness detection → local re-render → bounce → bit-identical untouched bars) purely on CPU in under 2 seconds.
2. **Milestone 0.2 — First Real Adapter (`YuE2Adapter`)**: Wire `workers/yue2_worker.py` to `/home/henri/YuE/.venv` so `daw` can drive your already-installed YuE2 cleanly without copying weights or environments.
3. **Milestone 1.0 — Explode + Edit Loop**: Add stem separation (`BS-RoFormer` / `Demucs`), transcription (`Basic Pitch` / `SheetSage2`), and local edit + identity locking (`ACE-Step` / `Seed-VC` + `sfizz`) to pass all 5 Phase 1 acceptance checks on a real 4-bar lick.
4. **Milestone 2.0 — `daw-mcp` Server**: Expose `daw-core` resources and tools over MCP for live human + LLM co-editing.
5. **Milestone 3.0 — Clients**: Attach real-time playback/transport, GUI / piano roll client, and/or VST/CLAP host adapter.
