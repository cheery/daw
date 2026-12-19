"""Musta Joulu v7 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`: LIVE `lyric_encoder_lora` + `decoder`)!

Upgrades Musta Joulu vocals with our Stage 5 dedicated Finnish Vocal XL dual-LoRA:
  - `lyric_encoder_lora` at `lyric_scale=1.0` (100% native Finnish G2P: crisp `ä/ö/y`, `s/h/k`, geminates!)
  - `decoder` LoRA (warm-started from 48 kHz `stage2_xl_super`, zero 16 kHz FLEURS muffling!) at
    `decoder_scale=0.82` for sung sections and `0.68` for `verse3b_spoken`, anchored to v1's baritone singer!
  - Reuses all 5 instrument stems untouched from `musta_joulu_v1.daw` for an exact apples-to-apples A/B vs v6.1!
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5"))

import numpy as np
import soundfile as sf
import torch

from daw_core import (
    BeatGrid,
    ChordEvent,
    Clip,
    LyricEvent,
    NoteEvent,
    Project,
    Provenance,
    ProvenanceInput,
    Section,
    Take,
    TrackIdentity,
)
from daw_core.audio import compute_metrics
from daw_core.store import read_audio_file, write_audio_file
from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION
from daw_instrument.eval import measure_pitch_fidelity
from daw_instrument.guide_synth import GuideNote, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from render_musta_joulu import (
    BAR_CHORDS,
    BPM,
    PPQ,
    SECTION_DEFS,
    SR,
    TOTAL_BARS,
    VOCAL_SECTIONS,
    _bt,
    _install_xpu_vram_patch,
    _norm_rms,
    _soft_gate,
    build_musta_joulu_score,
)
from upgrade_musta_joulu_v4_legato import LEGATO_VOCAL_SECTIONS
from upgrade_musta_joulu_v5_phonetic import apply_subtle_vocal_room
from upgrade_musta_joulu_v6_stage4 import build_stage4_phonetic_guides


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    v1_dir = REPO_ROOT / "projects" / "musta_joulu_v1.daw"
    v1_proj = Project.open(v1_dir)
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"
    if not (s5_lora / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing Stage 5 LoRA at {s5_lora}")

    project_name = "musta_joulu_v7_stage5"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Musta Joulu v7 (Stage 5 Dual-LoRA Finnish Vocal XL)", bpm=BPM, key="Cm")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)],
    )

    sec_guides: dict[str, tuple[list[GuideNote], list[NoteEvent]]] = {}
    all_voc_notes: list[NoteEvent] = []
    for sec in VOCAL_SECTIONS:
        gn, dn = build_stage4_phonetic_guides(sec, BPM, gap_scale=0.65)
        sec_guides[sec["key"]] = (gn, dn)
        all_voc_notes.extend(dn)
    all_voc_notes.sort(key=lambda n: n.start_tick)

    base_score = build_musta_joulu_score()
    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-musta-joulu-v7-"))
    metrics_report: dict[str, Any] = {}

    def attach_clip(
        track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int | None, prov: Provenance
    ) -> str:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        tid_tk = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        cid = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[tid_tk] = Take(
            id=tid_tk, artifact_sha256=sha, artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params, seed=seed, metrics=compute_metrics(audio, SR), provenance=prov,
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=cid, start_bar=start_bar, end_bar=end_bar, active_take_id=tid_tk, takes=[tid_tk])
        )
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(audio))
        stems_full[track_id][s0:s1] = audio[: s1 - s0]
        return tid_tk

    # v1 original baritone singer timbre anchor
    v1_voc_tr = v1_proj.data.get_track("vocals")
    v1_c1_clip = next(c for c in v1_voc_tr.clips if c.start_bar == 17)
    v1_c1_tk = v1_proj.data.takes[v1_c1_clip.active_take_id]
    v1_c1_aud, _ = v1_proj.store.get_audio(v1_c1_tk.artifact_sha256, ext=v1_c1_tk.artifact_ext)
    v1_anchor_wav = tmpdir / "v1_original_singer_anchor.wav"
    sf.write(v1_anchor_wav, v1_c1_aud[: min(len(v1_c1_aud), 8 * SR)], SR, subtype="PCM_24")

    for src_tr in v1_proj.data.tracks:
        tid = src_tr.id
        proj.add_track(tid, src_tr.name, role=src_tr.role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=src_tr.mix.gain_db, pan=src_tr.mix.pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=src_tr.identity.prompt)
        stems_full[tid] = np.zeros((total_samples, 2), dtype=np.float32)
        if tid == "vocals":
            voc_lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_SECTIONS]
            proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=all_voc_notes, lyrics=voc_lyrs)
            continue
        if tid in base_score:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=base_score[tid])
        for clip in src_tr.clips:
            tk = v1_proj.data.takes[clip.active_take_id]
            aud, _ = v1_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            prov = Provenance(
                operation="reuse_stem", producer="daw_core",
                inputs=[ProvenanceInput(kind="take", ref=f"musta_joulu_v1:{tk.id}", role="source_stem", sha256=tk.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                params={"source_project": str(v1_dir), "track_id": tid, "bars": [clip.start_bar, clip.end_bar]},
                seed=tk.seed, created_at=_utc_now(),
            )
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed, prov)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Rendering Musta Joulu v7 (Stage 5 Dual-LoRA: decoder + lyric_encoder) on {device} ===", flush=True)

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5"),
        config_path="acestep-v15-xl-base",
        device=device,
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(msg)

    load_info = load_super_lora(dit, s5_lora, decoder_scale=0.82, lyric_scale=1.0)
    print(f"Loaded Stage 5 Dual-LoRA: {json.dumps(load_info)}", flush=True)

    cap_sing = (
        "solo expressive slightly theatrical smooth legato baritone male singing voice in finnish, "
        "natural human singing phrasing and vibrato, crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
    )
    cap_spoken = (
        "solo dry comedic deadpan baritone male spoken word voice in finnish, natural conversational relaxed human speech, "
        "clear crisp native finnish pronunciation, dry studio vocal only, no singing, no instruments"
    )

    sec_by_key = {s["key"]: s for s in VOCAL_SECTIONS}
    legato_spoken_sec = next(s for s in LEGATO_VOCAL_SECTIONS if s["key"] == "verse3b_spoken")
    sec_per_beat = 60.0 / float(BPM)

    render_order = [
        ("verse1a", 0.82, 1.0, 2.6, 7111),
        ("verse1b", 0.82, 1.0, 2.6, 7222),
        ("chorus1", 0.82, 1.0, 2.6, 7333),
        ("verse2",  0.82, 1.0, 2.6, 7444),
        ("chorus2", 0.82, 1.0, 2.6, 7555),
        ("verse3a", 0.82, 1.0, 2.6, 7666),
        ("verse3b_spoken", 0.68, 1.0, 2.3, 7777),
    ]

    for key, dec_scale, lyr_scale, cfg_val, seed in render_order:
        sec = sec_by_key[key]
        sb, eb = sec["start_bar"], sec["end_bar"]
        is_spoken = bool(sec["spoken"])
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(dec_scale)
        set_lyric_encoder_lora_scale(dit, lyr_scale)

        if is_spoken:
            g_notes = [
                GuideNote(start_sec=b0 * sec_per_beat, end_sec=(b0 + bd) * sec_per_beat, pitch=int(p), velocity=float(v) / 127.0)
                for b0, bd, p, v in legato_spoken_sec["notes"]
            ]
            d_notes = [
                NoteEvent(
                    id=f"sp7_{i:02d}",
                    start_tick=_bt(sb + int(b0 // 4.0), b0 % 4.0),
                    duration_ticks=max(60, int(round(bd * PPQ))),
                    pitch=int(p),
                    velocity=int(v),
                )
                for i, (b0, bd, p, v) in enumerate(legato_spoken_sec["notes"])
            ]
            g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=14.0, release_ms=20.0)
            cap = cap_spoken
            lyrics_in = sec["lyrics"]
        else:
            g_notes, d_notes = sec_guides[key]
            g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=8.0, release_ms=12.0)
            cap = cap_sing
            # Use [Chorus] tag for singing sections so Stage 5 stays 100% in singing mode while keeping native Finnish lyric_encoder!
            lyrics_in = sec["lyrics"].replace("[Verse]", "[Chorus]", 1)

        src_wav = tmpdir / f"src_{key}.wav"
        write_audio_file(src_wav, g_arr, SR)

        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(v1_anchor_wav),
            repainting_start=0.0,
            repainting_end=dur,
            caption=cap,
            lyrics=lyrics_in,
            instrumental=False,
            vocal_language="fi",
            bpm=int(round(BPM)),
            keyscale="C minor",
            timesignature="4",
            duration=dur,
            inference_steps=32,
            guidance_scale=cfg_val,
            use_adg=True,
            shift=3.0,
            seed=seed,
            thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"v7 Stage 5 vocal failed {key}: {res.error or res.status_message}")
        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt_v = round(time.perf_counter() - t0, 1)
        pf = measure_pitch_fidelity(g_arr, va, SR, fmin=70.0)

        va = _soft_gate(va, d_notes, grid, sb, release_sec=0.65 if is_spoken else 0.55)
        va = _norm_rms(va, 0.178 if is_spoken else 0.184)
        va = apply_subtle_vocal_room(va, SR, wet=0.025 if is_spoken else 0.070)

        print(
            f"  [v7 stage5 | {key:14s}] (dec={dec_scale} lyr={lyr_scale}) {dt_v:4.1f}s "
            f"oct_fold={pf['within_1_semitone_octave_folded']:.3f}",
            flush=True,
        )
        attach_clip(
            "vocals", sb, eb, va,
            {
                "config_path": "acestep-v15-xl-base",
                "lora": "stage5_fi_vocal_xl",
                "lyric_encoder_lora": True,
                "steps": 32,
                "lora_scale": dec_scale,
                "lyric_lora_scale": lyr_scale,
                "guidance_scale": cfg_val,
                "caption": cap,
                "lyrics": lyrics_in,
            },
            seed,
            Provenance(
                operation="render_region",
                producer="super_instrument",
                model="acestep-v15-xl-base",
                lora=str(s5_lora),
                inputs=[
                    ProvenanceInput(kind="take", ref=f"musta_joulu_v1:{v1_c1_tk.id}", role="timbre_anchor", sha256=v1_c1_tk.artifact_sha256, range_bars=[17, 25]),
                    ProvenanceInput(kind="symbolic", ref=f"vocals:{sb}-{eb}", role="stage5_finnish_guide_notes", range_bars=[sb, eb]),
                ],
                params={"steps": 32, "lora_scale": dec_scale, "lyric_lora_scale": lyr_scale, "guidance_scale": cfg_val, "vocal_language": "fi", "seed": seed},
                seed=seed,
                created_at=_utc_now(),
            ),
        )
        metrics_report[f"voc_{key}"] = {
            "lora": "stage5_fi_vocal_xl",
            "dec_scale": dec_scale,
            "lyr_scale": lyr_scale,
            "sec": dt_v,
            "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3),
        }

    proj.data.get_track("vocals").clips.sort(key=lambda c: c.start_bar)
    proj.save()

    mix = (
        0.72 * stems_full["drums"]
        + 0.82 * stems_full["bass"]
        + 0.56 * stems_full["bells"]
        + 0.50 * stems_full["chords_synth"]
        + 0.60 * stems_full["strings"]
        + 1.32 * stems_full["vocals"]
    )
    pk = float(np.max(np.abs(mix))) + 1e-9
    if pk > 0.88:
        mix = mix * (0.88 / pk)
    mix = np.tanh(mix * 1.03).astype(np.float32) * 0.95

    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    master_wav = bounces_dir / f"{project_name}_master.wav"
    master_flac = bounces_dir / f"{project_name}_master.flac"
    master_mp3 = bounces_dir / f"{project_name}_master.mp3"
    sf.write(master_wav, mix, SR, subtype="PCM_24")
    sf.write(master_flac, mix, SR)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(master_wav), "-b:a", "320k", str(master_mp3)], check=True)

    summary = {
        "project": str(proj_dir),
        "master_wav": str(master_wav),
        "master_mp3": str(master_mp3) if master_mp3.is_file() else None,
        "duration_sec": round(float(total_samples) / float(SR), 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": compute_metrics(mix, SR),
        "vocals": metrics_report,
    }
    (bounces_dir / "render_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== MUSTA JOULU v7 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
