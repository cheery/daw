"""Autonominen (Tuote) v4 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`: `lyric_encoder_lora` + `decoder`)!

Reuses the cohesive 2B Turbo instrument stems AND the iconic v2 `salesman` (male commercial announcer)
& `product` (fragile emotional female synth-pop) voice timbre anchors from `autonominen_v2_xl_vocals.daw`,
then re-renders all 13 vocal sections with Stage 5 Dual-LoRA:
  - `lyric_encoder_lora` at `lyric_scale=1.0` (100% native Finnish `ä/ö/y`, `s/h/k`, geminates!)
  - `decoder` LoRA (warm-started from 48 kHz `stage2_xl_super`, zero 16 kHz FLEURS muffling!) at
    `decoder_scale=0.82` singing / `0.72` spoken!
"""
from __future__ import annotations

import json
import os
import re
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
from render_autonominen_turbo import (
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
    build_autonominen_score,
)
from upgrade_autonominen_v3_fi_phonetic import AUTO_SYLLABLES
from upgrade_musta_joulu_v5_phonetic import (
    VOICELESS,
    apply_subtle_vocal_room,
    finnish_boundary_gap_sec,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_stage5_auto_section(sec: dict[str, Any], bpm: float, gap_scale: float = 0.65) -> tuple[list[GuideNote], list[NoteEvent]]:
    """Smooth phonetic voicing-aware boundaries tuned for Stage 5 Dual-LoRA."""
    key = sec["key"]
    sb = sec["start_bar"]
    raw_notes = sec["notes"]
    words = AUTO_SYLLABLES[key]
    flat_syls: list[tuple[int, str]] = [(w_i, syl) for w_i, w in enumerate(words) for syl in w]
    if len(flat_syls) != len(raw_notes):
        raise ValueError(f"Syllable mismatch in {key}: {len(flat_syls)} syls vs {len(raw_notes)} notes")

    sec_per_beat = 60.0 / float(bpm)
    g_notes: list[GuideNote] = []
    daw_notes: list[NoteEvent] = []

    for i, (b0, bd, pitch, vel) in enumerate(raw_notes):
        w_i, syl = flat_syls[i]
        s0 = b0 * sec_per_beat
        orig_end = (b0 + bd) * sec_per_beat

        if i < len(raw_notes) - 1:
            next_b0 = raw_notes[i + 1][0]
            next_s0 = next_b0 * sec_per_beat
            next_w_i, next_syl = flat_syls[i + 1]
            same_word = (w_i == next_w_i)
            orig_rest = next_s0 - orig_end
            if not same_word and orig_rest >= 0.20:
                clean = re.sub(r"[^a-zäöå]", "", syl.lower())
                s1 = max(s0 + 0.055, orig_end - (0.025 if (clean and clean[-1] in VOICELESS) else 0.0))
            else:
                gap = finnish_boundary_gap_sec(syl, next_syl, same_word=same_word)
                if gap > 0:
                    gap *= gap_scale
                s1 = max(s0 + 0.055, next_s0 - gap)
        else:
            clean = re.sub(r"[^a-zäöå]", "", syl.lower())
            s1 = max(s0 + 0.055, orig_end - (0.030 if (clean and clean[-1] in VOICELESS) else 0.0))

        g_notes.append(GuideNote(start_sec=s0, end_sec=s1, pitch=int(pitch), velocity=float(vel) / 127.0))
        next_cap = (raw_notes[i + 1][0] * sec_per_beat) if i < len(raw_notes) - 1 else s1
        daw_dur_b = max(0.08, (min(s1, next_cap) - s0) / sec_per_beat)
        daw_notes.append(
            NoteEvent(
                id=f"au_s5_{key}_{i:03d}",
                start_tick=_bt(sb + int(b0 // 4.0), b0 % 4.0),
                duration_ticks=max(60, int(round(daw_dur_b * PPQ))),
                pitch=int(pitch),
                velocity=int(vel),
            )
        )
    return g_notes, daw_notes


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    v2_dir = REPO_ROOT / "projects" / "autonominen_v2_xl_vocals.daw"
    v2_proj = Project.open(v2_dir)
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"
    if not (s5_lora / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing Stage 5 LoRA at {s5_lora}")

    project_name = "autonominen_v4_stage5"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Autonominen (Tuote) — v4 Stage 5 Dual-LoRA Finnish Vocal XL", bpm=BPM, key="F")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)],
    )

    sec_guides: dict[str, tuple[list[GuideNote], list[NoteEvent]]] = {}
    voc_notes_by_track: dict[str, list[NoteEvent]] = {"salesman": [], "product": []}
    for sec in VOCAL_SECTIONS:
        gn, dn = build_stage5_auto_section(sec, BPM, gap_scale=0.65)
        sec_guides[sec["key"]] = (gn, dn)
        voc_notes_by_track[sec["track"]].extend(dn)
    for lst in voc_notes_by_track.values():
        lst.sort(key=lambda n: n.start_tick)
    print(
        f"Validated Autonominen v4 Stage 5 score: "
        f"{len(voc_notes_by_track['salesman'])} salesman + {len(voc_notes_by_track['product'])} product notes!",
        flush=True,
    )

    base_score = build_autonominen_score()
    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-autonominen-v4-"))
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

    # Reuse v2 voice anchors: salesman (hook1 @ bar 5) and product (v1_product @ bar 11)
    v2_anchors: dict[str, tuple[Path, str, str]] = {}
    for vtid, anchor_bar in (("salesman", 5), ("product", 11)):
        tr_src = v2_proj.data.get_track(vtid)
        c_anc = next(c for c in tr_src.clips if c.start_bar == anchor_bar)
        tk_anc = v2_proj.data.takes[c_anc.active_take_id]
        aud_anc, _ = v2_proj.store.get_audio(tk_anc.artifact_sha256, ext=tk_anc.artifact_ext)
        anc_p = tmpdir / f"v2_anchor_{vtid}.wav"
        sf.write(anc_p, aud_anc[: min(len(aud_anc), 8 * SR)], SR, subtype="PCM_24")
        v2_anchors[vtid] = (anc_p, tk_anc.id, tk_anc.artifact_sha256)

    for src_tr in v2_proj.data.tracks:
        tid = src_tr.id
        proj.add_track(tid, src_tr.name, role=src_tr.role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=src_tr.mix.gain_db, pan=src_tr.mix.pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=src_tr.identity.prompt)
        stems_full[tid] = np.zeros((total_samples, 2), dtype=np.float32)
        if tid in ("salesman", "product"):
            lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_SECTIONS if s["track"] == tid]
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=voc_notes_by_track[tid], lyrics=lyrs)
            continue
        if tid in base_score:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=base_score[tid])
        for clip in src_tr.clips:
            tk = v2_proj.data.takes[clip.active_take_id]
            aud, _ = v2_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            prov = Provenance(
                operation="reuse_stem", producer="daw_core",
                inputs=[ProvenanceInput(kind="take", ref=f"autonominen_v2_xl_vocals:{tk.id}", role="source_stem", sha256=tk.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                params={"source_project": str(v2_dir), "track_id": tid, "bars": [clip.start_bar, clip.end_bar]},
                seed=tk.seed, created_at=_utc_now(),
            )
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed, prov)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Rendering Autonominen v4 (Stage 5 Dual-LoRA) on {device} (13 sections) ===", flush=True)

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

    for s_idx, sec in enumerate(VOCAL_SECTIONS, start=1):
        key = sec["key"]
        vtid = sec["track"]
        sb, eb = sec["start_bar"], sec["end_bar"]
        is_spoken = bool(sec["spoken"])

        if is_spoken:
            cap = (
                "solo cheerful crisp male spoken word commercial announcer in finnish, clear native finnish pronunciation, dry studio vocal only, no singing, no instruments"
                if vtid == "salesman"
                else "solo soft fragile tender female spoken word voice in finnish, intimate quiet clear native finnish pronunciation, dry studio vocal only, no singing, no instruments"
            )
            dec_scale = 0.70
            cfg_val = 2.4
            lyrics_in = sec["lyrics"]
        else:
            cap = (
                "solo crisp cheerful smooth legato male pop singing voice in finnish, natural singing phrasing, clear native finnish articulation, 80s commercial jingle vocal, clean dry studio acapella singing vocals only, no instruments"
                if vtid == "salesman"
                else "solo delicate fragile emotional smooth legato female pop singing voice in finnish, natural singing vibrato, crystal clear native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
            )
            dec_scale = 0.82
            cfg_val = 2.6
            # Keep Stage 5 firmly in singing mode on sung sections while lyric_encoder supplies native Finnish!
            lyrics_in = re.sub(r"^\[[^\]]+\]", "[Chorus]", sec["lyrics"].strip(), count=1)
            if not lyrics_in.startswith("["):
                lyrics_in = f"[Chorus]\n{lyrics_in}"

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(dec_scale)
        set_lyric_encoder_lora_scale(dit, 1.0)

        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        g_notes, d_notes = sec_guides[key]
        g_arr = render_notes_to_guide(
            g_notes,
            dur,
            sample_rate=SR,
            attack_ms=10.0 if is_spoken else 7.0,
            release_ms=14.0 if is_spoken else 11.0,
        )
        src_wav = tmpdir / f"src_{vtid}_{key}.wav"
        write_audio_file(src_wav, g_arr, SR)

        anc_p, anc_tk_id, anc_sha = v2_anchors[vtid]
        seed = 9400 + s_idx * 47
        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(anc_p),
            repainting_start=0.0,
            repainting_end=dur,
            caption=cap,
            lyrics=lyrics_in,
            instrumental=False,
            vocal_language="fi",
            bpm=int(round(BPM)),
            keyscale="F major",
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
            raise RuntimeError(f"Autonominen v4 Stage 5 vocal failed {key}: {res.error or res.status_message}")
        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt_v = round(time.perf_counter() - t0, 1)
        pf = measure_pitch_fidelity(g_arr, va, SR, fmin=75.0)

        va = _soft_gate(va, d_notes, grid, sb, release_sec=0.55)
        va = _norm_rms(va, 0.180 if vtid == "product" else 0.170)
        va = apply_subtle_vocal_room(va, SR, wet=0.025 if is_spoken else 0.065)

        print(
            f"  [v4 stage5 | {vtid:8s} | {key:13s}] (dec={dec_scale} lyr=1.0) {dt_v:4.1f}s "
            f"oct_fold={pf['within_1_semitone_octave_folded']:.3f}",
            flush=True,
        )
        attach_clip(
            vtid, sb, eb, va,
            {
                "config_path": "acestep-v15-xl-base",
                "lora": "stage5_fi_vocal_xl",
                "lyric_encoder_lora": True,
                "steps": 32,
                "lora_scale": dec_scale,
                "lyric_lora_scale": 1.0,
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
                    ProvenanceInput(kind="take", ref=f"autonominen_v2_xl_vocals:{anc_tk_id}", role="timbre_anchor", sha256=anc_sha),
                    ProvenanceInput(kind="symbolic", ref=f"{vtid}:{sb}-{eb}", role="stage5_finnish_guide_notes", range_bars=[sb, eb]),
                ],
                params={"steps": 32, "lora_scale": dec_scale, "lyric_lora_scale": 1.0, "guidance_scale": cfg_val, "vocal_language": "fi", "seed": seed},
                seed=seed,
                created_at=_utc_now(),
            ),
        )
        metrics_report[f"{vtid}_{key}"] = {
            "lora": "stage5_fi_vocal_xl",
            "dec_scale": dec_scale,
            "lyr_scale": 1.0,
            "sec": dt_v,
            "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3),
        }

    for vtid in ("salesman", "product"):
        proj.data.get_track(vtid).clips.sort(key=lambda c: c.start_bar)
    proj.save()

    mix = (
        0.74 * stems_full["drums"]
        + 0.82 * stems_full["bass"]
        + 0.62 * stems_full["epiano_jingle"]
        + 0.58 * stems_full["strings_pad"]
        + 0.60 * stems_full["lead_hook"]
        + 1.18 * stems_full["salesman"]
        + 1.28 * stems_full["product"]
    )
    pk = float(np.max(np.abs(mix))) + 1e-9
    if pk > 0.88:
        mix = mix * (0.88 / pk)
    mix = np.tanh(mix * 1.03).astype(np.float32) * 0.95

    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    m_wav = bounces_dir / f"{project_name}_master.wav"
    m_flac = bounces_dir / f"{project_name}_master.flac"
    m_mp3 = bounces_dir / f"{project_name}_master.mp3"
    sf.write(m_wav, mix, SR, subtype="PCM_24")
    sf.write(m_flac, mix, SR)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m_wav), "-b:a", "320k", str(m_mp3)], check=True)

    summary = {
        "project": str(proj_dir),
        "master_wav": str(m_wav),
        "master_mp3": str(m_mp3) if m_mp3.is_file() else None,
        "duration_sec": round(total_samples / SR, 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": compute_metrics(mix, SR),
        "vocals": metrics_report,
    }
    (bounces_dir / "render_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AUTONOMINEN v4 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
