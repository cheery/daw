#!/usr/bin/env python3
"""End-to-end Phase 1 "4-Bar Lick" vertical slice runner & acceptance auditor.

Executes all 5 stages from DESIGN.md:
  1. Ingest a 4-bar lick -> beat-align + transcribe + pin bars 1..5
  2. Extrapolate to 16 bars (YuE2Adapter on GPU or builtin_synth on CPU)
  3. Explode to beat-aligned stems + symbolic lanes + timbre anchors (preserving pinned seed bars)
  4. Perform two surgical 2-bar edits in bars 9..11:
       - Test A: Symbolic bass edit -> deterministic sfizz render
       - Test B: Vocal lyric/phrase edit -> inpaint_region(..., lock_timbre=True) -> equal-power splice
  5. Bounce stereo mix + stems and verify all acceptance checks.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np

from daw_adapters import SfizzAdapter, default_registry
from daw_core import (
    AnalyzeRequest,
    ChordEvent,
    LyricEvent,
    NoteEvent,
    Project,
    Section,
    audit_phase1_edits,
    snapshot_bar_hashes,
)
from daw_core.store import write_audio_file


def generate_demo_lick_wav(path: Path, *, bpm: float = 96.0, sr: int = 48000) -> Path:
    """Synthesize a clean 4-bar guitar-like arpeggio lick in G major at `bpm`."""
    bar_sec = 4.0 * (60.0 / bpm)
    total_sec = 4.0 * bar_sec
    n = int(round(total_sec * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    # 4 bars: Gmaj7 -> Em7 -> Am7 -> D7 (2 notes per bar)
    freqs = [196.00, 246.94, 164.81, 196.00, 220.00, 261.63, 146.83, 220.00]
    seg = n // len(freqs)
    mono = np.zeros(n, dtype=np.float32)
    for i, f in enumerate(freqs):
        a = i * seg
        b = n if i == len(freqs) - 1 else (i + 1) * seg
        lt = t[a:b] - t[a]
        env = np.minimum(1.0, lt / 0.015) * np.exp(-1.4 * lt)
        wave = (0.65 * np.sin(2.0 * math.pi * f * lt) + 0.25 * np.sin(4.0 * math.pi * f * lt) + 0.10 * np.sin(6.0 * math.pi * f * lt))
        mono[a:b] = (0.35 * env * wave).astype(np.float32)
    stereo = np.stack([mono, mono * 0.94], axis=-1)
    write_audio_file(path, stereo, sr)
    return path


def run_phase1_vertical_slice(
    project_dir: Path,
    *,
    lick_wav: Path | None = None,
    bpm: float = 96.0,
    key: str = "G",
    extrapolate_adapter: str = "yue2",
    separator_backend: str = "dsp",
    transcriber_backend: str = "dsp",
    inpainter_backend: str = "dsp",
    timbre_backend: str = "dsp",
    sfizz_backend: str = "auto",
    seed: int = 831001,
    style: str = "warm indie folk band with acoustic guitar, bass, drums, keys and gentle lead vocal, 96 BPM, key G",
    lyrics: str = "[verse]\nWalking down the quiet street tonight\nGolden windows glowing soft and bright\n[chorus]\nHold the melody until the dawn\nEvery simple chord still carries on",
) -> dict[str, Any]:
    if project_dir.exists():
        shutil.rmtree(project_dir)

    reg = default_registry()
    # Allow sfizz builtin_fallback automatically if neither sfizz_render nor fluidsynth is installed
    reg.register_generator(SfizzAdapter(backend=sfizz_backend, allow_builtin_fallback=True))

    proj = Project.init(project_dir, name="Phase 1 4-Bar Lick", bpm=bpm, key=key, registry=reg)
    proj.set_sections(
        [
            Section("Intro", 1, 5),
            Section("Verse", 5, 13),
            Section("Chorus", 13, 17),
        ]
    )

    # ── Stage 1: Ingest 4-bar lick -> beat-align + transcribe + pin bars 1..5 ──
    if lick_wav is None:
        lick_wav = project_dir / "seed-lick.wav"
        generate_demo_lick_wav(lick_wav, bpm=bpm, sr=proj.data.sample_rate)

    seed_clip = proj.ingest_audio_seed(
        lick_wav,
        track_id="seed",
        name="Seed Guitar Lick",
        role="guitar",
        start_bar=1,
        end_bar=5,
        pin=True,
        prompt="clean warm electric guitar lick",
    )
    trans = reg.get_analyzer("transcriber")
    seed_analysis = trans.analyze(
        AnalyzeRequest(
            audio_path=lick_wav,
            tasks=["beats", "notes", "chords"],
            params={"backend": transcriber_backend, "beat_grid": proj.beat_grid, "role": "guitar"},
        )
    )
    if seed_analysis.notes:
        t0, t1 = proj.beat_grid.bar_range_to_ticks(1, 5)
        proj.edit_symbolic("seed", 1, 5, notes=[n for n in seed_analysis.notes if t0 <= n.start_tick < t1])

    # Set 16-bar master chord progression (seed bars 1..5 + extrapolated bars 5..17)
    chord_prog = [
        (1, "Gmaj7"), (2, "Em7"), (3, "Am7"), (4, "D7"),
        (5, "Gmaj7"), (6, "Em7"), (7, "Am7"), (8, "D7"),
        (9, "Cmaj7"), (10, "Bm7"), (11, "Am7"), (12, "D7"),
        (13, "Gmaj7"), (14, "D"), (15, "Em7"), (16, "C"),
    ]
    proj.edit_chords(1, 17, [ChordEvent(proj.beat_grid.bar_to_tick(b), sym) for b, sym in chord_prog])
    proj.save()

    # ── Stage 2: Extrapolate to 16 bars (bars 1..17) ──────────────────────────
    proj.add_track("draft_mix", "Draft 16-Bar Mix", role="other", adapter=extrapolate_adapter)
    extrap_params = {"style": style, "lyrics": lyrics} if extrapolate_adapter == "yue2" else {}
    draft_take = proj.render_region("draft_mix", 1, 17, params=extrap_params, seed=seed)
    proj.save()

    # ── Stage 3: Explode to beat-aligned stems + symbolic lanes + anchors ─────
    explode_report = proj.explode_mix(
        source_track_id="draft_mix",
        start_bar=1,
        end_bar=17,
        separator_params={"backend": separator_backend},
        transcriber_params={"backend": transcriber_backend},
        warp_to_grid_enabled=True,
        transcribe=True,
        extract_anchors=True,
        anchor_sec=9.0,
        mute_source_track=True,
        preserve_pinned_seed_bars=True,
        default_renderer_by_role={"bass": "sfizz", "keys": "sfizz"},
    )
    proj.save()

    # Snapshot bit-exact hashes BEFORE Stage 4 surgical edits
    active_ids = [t.id for t in proj.data.tracks if not t.mix.mute]
    before_hashes = snapshot_bar_hashes(
        proj,
        active_ids,
        [(1, 5), (1, 9), (9, 11), (11, 17), (1, 17)],
    )

    # ── Stage 4A: Symbolic 2-bar edit on bass (bars 9..11) -> deterministic sfizz ──
    t_b9 = proj.beat_grid.bar_to_tick(9)
    proj.edit_symbolic(
        "bass",
        9,
        11,
        notes=[
            NoteEvent("p1-bass-1", t_b9, 1920, 48, 104),         # C3
            NoteEvent("p1-bass-2", t_b9 + 1920, 1920, 47, 100),  # B2
            NoteEvent("p1-bass-3", t_b9 + 3840, 1920, 45, 102),  # A2
            NoteEvent("p1-bass-4", t_b9 + 5760, 1920, 50, 106),  # D3
        ],
    )
    bass_clip = proj.data.get_track("bass").clips[0]
    bass_marked_stale = bass_clip.stale
    bass_take = proj.render_region("bass", 9, 11, adapter="sfizz", crossfade_ms=20.0)

    # ── Stage 4B: Vocal 2-bar edit (bars 9..11) -> inpaint + timbre lock -> splice ──
    proj.edit_symbolic(
        "lead_vocal",
        9,
        11,
        lyrics=[
            LyricEvent(t_b9, "Underneath the silver moonlight glow"),
            LyricEvent(t_b9 + 3840, "Singing softly as the rivers flow"),
        ],
    )
    vocal_take = proj.inpaint_region(
        "lead_vocal",
        9,
        11,
        prompt="warm intimate lead vocal, 96 BPM, key G",
        params={"backend": inpainter_backend},
        seed=seed + 1,
        context_bars=2,
        crossfade_ms=20.0,
        lock_timbre=True,
        timbre_params={"backend": timbre_backend},
    )
    proj.save()

    # ── Stage 5: Bounce stereo mix + stems & run automated acceptance audit ───
    bounce_report = proj.bounce(start_bar=1, end_bar=17, export_stems=True)
    audit = audit_phase1_edits(
        proj,
        before_hashes=before_hashes,
        seed_track_id="seed",
        seed_bars=(1, 5),
        total_bars_range=(1, 17),
        edit_bars=(9, 11),
        edited_track_ids=["bass", "lead_vocal"],
        timbre_track_id="lead_vocal",
    )

    summary = {
        "project_dir": str(project_dir),
        "extrapolate_adapter": extrapolate_adapter,
        "seed_clip_id": seed_clip.id,
        "draft_take_id": draft_take.id,
        "exploded_stems": sorted(explode_report["stems"].keys()),
        "detected_bpm": explode_report["detected_bpm"],
        "bass_marked_stale_before_rerender": bass_marked_stale,
        "bass_take": {"id": bass_take.id, "adapter": bass_take.adapter, "backend": bass_take.params.get("backend")},
        "vocal_take": {
            "id": vocal_take.id,
            "adapter": vocal_take.adapter,
            "timbre_locked": vocal_take.params.get("_timbre_locked"),
        },
        "bounce": bounce_report,
        "audit": audit,
    }
    (project_dir / "phase1-audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Phase 1 4-Bar Lick vertical slice and audit all acceptance checks")
    p.add_argument("project_dir", type=Path)
    p.add_argument("--lick-wav", type=Path, default=None)
    p.add_argument("--bpm", type=float, default=96.0)
    p.add_argument("--key", default="G")
    p.add_argument("--extrapolate-adapter", default="yue2", choices=["yue2", "builtin_synth"])
    p.add_argument("--separator-backend", default="dsp", choices=["auto", "audio_separator", "demucs", "dsp"])
    p.add_argument("--transcriber-backend", default="dsp", choices=["auto", "basic_pitch", "sheetsage", "yourmt3", "dsp"])
    p.add_argument("--inpainter-backend", default="dsp", choices=["auto", "ace_step", "vampnet", "dsp"])
    p.add_argument("--timbre-backend", default="dsp", choices=["auto", "seed_vc", "rvc", "dsp"])
    p.add_argument("--sfizz-backend", default="auto", choices=["auto", "sfizz", "fluidsynth", "builtin_fallback"])
    p.add_argument("--seed", type=int, default=831001)
    args = p.parse_args(argv)

    summary = run_phase1_vertical_slice(
        args.project_dir,
        lick_wav=args.lick_wav,
        bpm=args.bpm,
        key=args.key,
        extrapolate_adapter=args.extrapolate_adapter,
        separator_backend=args.separator_backend,
        transcriber_backend=args.transcriber_backend,
        inpainter_backend=args.inpainter_backend,
        timbre_backend=args.timbre_backend,
        sfizz_backend=args.sfizz_backend,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["audit"]["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
