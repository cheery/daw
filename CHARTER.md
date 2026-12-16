# `daw` — Project Charter

**A modular, local-first hybrid generative DAW.**

`daw` sits in the space between black-box AI song generators and traditional manual DAWs. It is designed around a specific creative loop—**start from a lick, theme, or small sample → extrapolate outward → iteratively modify any detail**—without re-rolling the singer, instrument banks, or untouched sections every time you make an edit.

Technically it **is** a DAW, but inverted compared to monolithic desktop workstations: the beat-synchronous project graph, render pipeline, and artifact store form a small headless core, while **playback, VST/plugin hosting, GUI, piano roll, CLI, and LLM/MCP control are all decoupled clients or pluggable modules** built on top of it. It runs locally on a single laptop GPU.

---

## 1. Problem Statement

Current music tools force a false dichotomy:
- **End-to-end AI generators** (like YuE2) produce impressive full-song drafts and even editable symbolic plans, but every edit re-synthesizes the entire mix from scratch—changing singer identity, instrument tone, phrasing, and timing outside the edited bars.
- **Traditional DAWs** give surgical control over every note, stem, and patch, but offer no native way to extrapolate a full musical arrangement from a 4-bar idea or repaint a section in natural audio.

What's missing is a **factorized song representation** where generation and editing are the same operation at different scales—so you can start loose, pin what you love, and zoom in only where you care.

---

## 2. Core Principles

1. **Beat-Synchronous Project Graph as Single Source of Truth**
   Every clip—audio, MIDI, ABC, chords, lyrics, and edit masks—lives on a shared musical timeline (**bars and beats**), not drifting raw seconds. A master tempo map, time-signature track, section map, and chord track keep all tracks aligned for slicing, looping, overdubbing, and crossfading.
2. **One Unified "Track Renderer" Abstraction**
   Every track has both a **symbolic lane** and an **audio lane**. A live recording, a VST/LV2/CLAP plugin host, a deterministic MIDI synth/SFZ sampler, a singing voicebank, and an AI generator/inpainter are all pluggable implementations of the same contract:
   ```text
   Render(track, bar_range, context={grid, other_stems, surrounding_audio, track_identity}) -> Audio
   ```
   A track is never permanently trapped as "AI audio" or "manual MIDI." Any region of any track can use whichever renderer fits the edit.
3. **Persistent Track Identity ("Patches")**
   Each track carries an explicit timbre/voice identity—a synth/SFZ patch, a singing voicebank, a LoRA, or a short **timbre anchor clip** extracted from the track's own audio. Regenerating bars 17–20 conditions on that anchor so the singer and instruments stay consistent across edits.
4. **Pinning, Locality & Staleness Tracking**
   Any `(track, bar_range)` can be **pinned** (frozen). Every rendered clip records its exact inputs in a dependency graph. Editing a chord in bar 12 marks only the dependent, unpinned downstream regions as **stale** instead of silently invalidating the whole song.
5. **Non-Destructive, Content-Addressed Artifacts**
   Takes, stems, plans, latents, and prompts are stored immutably and indexed by hash. A/B comparisons, rollbacks, and provenance inspection are built in from day one.
6. **Single-Laptop-GPU Execution**
   Models are never assumed to fit in VRAM simultaneously. A local sequential worker loads one model at a time, caches intermediate artifacts on disk, and unloads cleanly between stages.
7. **First-Class LLM Control via MCP**
   Because the song is a structured, inspectable graph with bar-addressed operations and hard pin masks, an LLM can connect via MCP as a studio collaborator—reading the score/chords/structure, proposing bounded edits, checking musical invariants, and triggering targeted renders under the exact same safety rules as a human.

---

## 3. Architectural Boundaries & Scope Discipline

`daw` keeps its core small by separating the **project & rendering kernel** from traditional DAW subsystems rather than hardcoding them together:
- **Decoupled clients & pluggable subsystems (not fused into core)**: Real-time playback/transport, VST/LV2/CLAP plugin hosting, mixing console UI, arrangement view, and piano roll are designed as external clients or pluggable adapters/artifacts attached to `daw-core`—never prerequisites for the core engine to work.
- **No monolithic UI-first build**: Early phases prove the headless core, render seams, and MCP/CLI workflows before investing in custom GUI/piano-roll clients or plugin-host modules.
- **No custom foundation model training**: `daw` orchestrates open-source models behind swappable adapters rather than training base generative models from scratch.
- **Local-first**: Cloud models may fit behind an adapter later, but the baseline is 100% local on a single laptop GPU.

---

## 4. Primary Creative Workflow

### Step 1: Ingest a Seed (Lick / Theme / Sample)
- Drop in a small audio recording (e.g., a 4-bar guitar riff, hummed melody, synth loop) or a symbolic motif (MIDI / ABC).
- Detect/set tempo and beat grid, transcribe melody and harmony onto the symbolic and chord lanes, and **pin** the original audio clip on its track.

### Step 2: Extrapolate Outward
- **Symbolic-first draft** (e.g., YuE2): Expand the motif into a fuller score/section plan, generate a full-arrangement draft, then immediately **explode** it—separate into stems, warp stems onto the master beat grid, transcribe stems to symbolic lanes, and preserve the original pinned seed in its bars.
- **Audio-first draft** (e.g., audio-conditioned extension/repainting): Extrapolate directly from the acoustic texture of the seed clip, then explode to beat-aligned stems.

### Step 3: Iterative Local Modification
- **Melody / harmony / bass tweak**: Edit notes or chords in the symbolic lane → re-render *only* that `(track, bar_range)` using either a deterministic synth/SFZ renderer or a conditioned AI stem renderer.
- **Vocal / lyric edit without losing the singer**: Edit vocal notes/lyrics for a phrase → synthesize the replacement phrase (e.g., DiffSinger or vocal repainting) → match singer identity via zero-shot voice conversion anchored to the track's pinned vocal reference → beat-aligned crossfade into the vocal track.
- **Section rework**: Unpin a 4- or 8-bar block on selected tracks, update the chord track or style prompt, and regenerate only that block against the frozen surrounding context.

### Step 4: Human + LLM Co-Editing (via MCP)
- Human pins the parts they want untouched (e.g., *"keep my guitar lick and the chorus vocals"*) and asks an LLM collaborator to reharmonize the bridge, write a contrasting B-section bassline, adapt lyrics to fit note phrasing, or try three drum-fill variations in bar 16—returning A/B playable mixes and a bar-by-bar diff.

---

## 5. System Architecture

```text
┌───────────┐  ┌────────────┐  ┌─────────────────────────┐  ┌──────────────────┐
│    CLI    │  │ MCP Server │  │ GUI / Piano Roll Client │  │ Playback Engine  │
│ (scripts) │  │   (LLMs)   │  │ (Web / Native / Bridge) │  │ (Transport/Audio)│
└─────┬─────┘  └─────┬──────┘  └────────────┬────────────┘  └────────┬─────────┘
      └──────────────┴──────────────────────┴────────────────────────┘
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Headless Core (`daw-core`)                           │
│  • Beat-Synchronous Project Graph (grid, chords, tracks, lanes, pins)        │
│  • Dependency & Staleness Tracker + Immutable Take Store                     │
│  • Beat-Aligned Audio Engine (time-stretch, slice, crossfade, bounce)        │
│  • Sequential Local GPU Job Queue & Model Lifecycle Manager                  │
└───────────────────────────────────────────┬──────────────────────────────────┘
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                        Pluggable Adapter Layer                               │
│  1. Analyzer     : Audio -> beats, stems, chords, MIDI/ABC, lyrics           │
│  2. Generator    : (Grid, Symbolic, Prompt, Context) -> Audio                │
│                    (AI models, DiffSinger, SFZ/FluidSynth, VST/CLAP host)    │
│  3. Inpainter    : (Audio, Mask, Context Stems, Symbolic) -> Audio           │
│  4. TimbreLocker : (Audio, Reference Anchor) -> Identity-Matched Stem        │
└──────────────────────────────────────────────────────────────────────────────┘
```

### Pluggable Adapter Candidates (Initial Open-Source Roster)
Models and audio plugins evolve fast, so nothing is hardcoded into the core graph. Initial candidates per adapter slot:
- **Analyzer**: Beat tracker; **BS-RoFormer / Demucs** (stem separation); **SheetSage2** (lead melody + chords); **Basic Pitch / YourMT3+** (polyphonic stem-to-MIDI); forced lyric aligner.
- **Generator**: **YuE2** (symbolic-planned full-song drafting); **ACE-Step** (fast generation + variation); **DiffSinger** (exact note/phoneme singing synthesis); **sfizz / FluidSynth** (deterministic SFZ/SoundFont MIDI rendering); pluggable **VST/LV2/CLAP host** adapter for external instruments/effects.
- **Inpainter**: **ACE-Step repaint** (time-range & lyric repainting); **VampNet** (masked acoustic token inpainting).
- **TimbreLocker**: **Seed-VC / RVC** (vocal identity locking); **RAVE / DDSP** (monophonic instrument timbre transfer).

---

## 6. Project Data Model (Sketch)

A project is a directory containing a human-readable manifest (`project.json`), immutable artifacts (`store/<sha256>.*`), and rendered mixes (`bounces/`):

- **`grid`**: `bpm` / tempo curve, `time_signatures`, `sections` (`[{name, start_bar, end_bar}]`), `chords` (`[{bar, beat, symbol}]`).
- **`tracks[]`**:
  - `id`, `name`, `role` (`lead_vocal`, `guitar`, `bass`, `drums`, `keys`, `other`)
  - `identity`: `{type: "audio_anchor" | "sfz" | "diffsinger" | "lora", ref: "..."}`
  - `renderer`: default adapter + config for unpinned renders
  - `pins`: `[{start_bar, end_bar, lock_audio: true, lock_symbolic: false}]`
  - `symbolic`: notes (MIDI/ABC events in bar/beat coordinates) and/or lyrics
  - `clips[]`: `{start_bar, end_bar, active_take_id, takes[], deps_hash, stale: bool}`

---

## 7. MCP Control Surface

Exposing `daw-core` as an MCP server turns an LLM into a bounded, auditable music editor:

### Resources (Read-Only Inspection)
- `daw://project/overview` — tempo, key, sections, track list, pin masks, stale regions.
- `daw://project/chords` — master chord progression by bar/beat.
- `daw://track/{id}/symbolic` — melody/MIDI/ABC notes and lyrics for a track.
- `daw://track/{id}/takes` — take history, provenance hashes, and render parameters.

### Tools (Mutations & Rendering)
- `ingest_seed(path, track_role, start_bar, bpm?)` — import & beat-align a lick/sample, transcribe, and pin.
- `set_pin(track_id, start_bar, end_bar, pinned)` — lock or unlock regions.
- `edit_chords(bar_range, chords)` — update master harmony and compute stale regions.
- `edit_symbolic(track_id, bar_range, notes_or_abc, lyrics?)` — edit notes/lyrics (refuses pinned symbolic regions unless explicitly unlocked).
- `extrapolate(source_range, target_range, adapter, style_prompt)` — expand a seed into a broader arrangement and explode to tracks.
- `render_region(track_id, bar_range, adapter?, seed?)` — re-render a specific region, automatically passing track identity and surrounding context.
- `lock_timbre(track_id, bar_range, anchor_ref?)` — run timbre/voice matching against the track's identity anchor.
- `select_take(track_id, bar_range, take_id)` — switch active take non-destructively.
- `bounce_mix(bar_range?, output_name)` — render a beat-aligned stereo mix (plus optional per-stem export) for listening.

### Agent Safety Rules
- **Pin masks are enforced by the engine**, not just by prompt instructions.
- Every tool mutation creates a new revision/take; nothing overwrites prior audio or symbolic data in place.
- Symbolic validation checks (bar lengths, valid chord syntax, preserved notes where requested) run before GPU inference.

---

## 8. Phased Roadmap

### Phase 0 — Core Graph & Beat-Aligned Audio Foundation
- Define the `project.json` schema, content-addressed take store, and dependency/staleness logic.
- Implement beat-grid math (bar/beat ↔ sample conversion), beat-aligned slicing, time-stretching, and clean crossfading/bouncing.
- Minimal CLI (`daw init`, `daw status`, `daw bounce`).

### Phase 1 — The Vertical Slice ("4-Bar Lick Proof")
Prove the hardest creative loop end-to-end on one laptop GPU before building any UI:
1. Ingest a real 4-bar audio or MIDI lick → beat-align and transcribe.
2. Extrapolate to 16 bars via an initial `Generator` adapter (YuE2 or ACE-Step).
3. Auto-explode to beat-aligned stems (`BS-RoFormer`) + symbolic lanes (`SheetSage2` / `Basic Pitch`), keeping the original 4-bar lick pinned.
4. Edit 2 bars of one track (e.g., change chords/notes or a vocal phrase) and locally re-render *only* that region with `TimbreLocker` / `Inpainter`.
5. Bounce the mix and verify that the seam is clean, untouched bars are bit-identical, and the singer/instrument identity holds.

### Phase 2 — MCP Server & Agent Co-Editing
- Wrap `daw-core` in an MCP server exposing the resources and tools above.
- Validate real human+LLM co-editing sessions (e.g., *"keep my riff and drums pinned; reharmonize bars 9–16 with jazzier chords and give me two takes to compare"*).

### Phase 3 — Pluggable Renderers, Playback & Interactive Clients
- Add deterministic MIDI→audio renderers (`sfizz` / `FluidSynth`, and optionally a pluggable VST/LV2/CLAP host adapter) alongside AI renderers so any track can toggle cleanly between generative and exact-MIDI control.
- Attach modular interactive clients to `daw-core`: a real-time playback/transport client, a lightweight GUI / piano-roll client (browser WebAudio or native), and/or a bridge to an existing DAW (REAPER / Ardour).

---

## 9. Definition of Success

`daw` succeeds when you can:
1. Drop in a 4-bar lick on your laptop, extrapolate a 16–32 bar song around it, and keep your original lick intact.
2. Edit a 2-bar chord, melody, or lyric change without altering the untouched bars or losing the singer's voice / track identity.
3. Mix AI-rendered tracks, deterministic MIDI/synth tracks, and live recorded clips seamlessly on the same beat grid.
4. Drive any part of that workflow either directly (CLI/UI) or collaboratively through an LLM over MCP with zero risk of unpinned collateral damage.
