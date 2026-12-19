"""Paha Kärpänen v2 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`: `lyric_encoder_lora` + `decoder`)!

Reuses ALL 5 iconic instrument stems untouched from `projects/karpanen_super_v1_5_xl_fly_lead.daw`
(`guitar`, `bass`, `karpanen_orig`, `drums`, `fly_lead`) + anchors to v1.5's gritty raspy rock
singer timbre (`take-vocals-13-21`), then re-renders all 7 Finnish vocal clips with Stage 5 Dual-LoRA
so every single `ä` ("Olen paha kärpänen, läven paitaas vetäsen, kättäs ovelasti väistäen, Kuolet! Splät!")
cuts through the industrial punk-rock mix with 100% native Finnish clarity!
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
from scipy.signal import butter, fftconvolve, sosfiltfilt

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
from daw_instrument.guide_synth import GuideNote, notes_from_daw_events, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from render_karpanen_super import (
    BAR_CHORDS,
    BPM,
    PPQ,
    SECTION_DEFS,
    SR,
    TOTAL_BARS,
    VOCAL_LYRICS_BY_SECTION,
    _bar_beat_tick,
    _normalize_rms,
    _soft_compressor,
    _soft_gate_from_notes,
    build_karpanen_parts,
)
from render_musta_joulu import _install_xpu_vram_patch


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    v15_dir = REPO_ROOT / "projects" / "karpanen_super_v1_5_xl_fly_lead.daw"
    v15_proj = Project.open(v15_dir)
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"

    project_name = "karpanen_v2_stage5"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Paha Kärpänen v2 (Stage 5 Dual-LoRA Finnish Rock)", bpm=BPM, key="Dm")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sn, start_bar=sb, end_bar=eb) for _, sn, sb, eb in SECTION_DEFS])
    proj.edit_chords(1, TOTAL_BARS + 1, [ChordEvent(tick=_bar_beat_tick(i, 0.0), symbol=c) for i, c in enumerate(BAR_CHORDS, 1)])

    parts = build_karpanen_parts()
    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems: dict[str, np.ndarray] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-karpanen-v2-s5-"))

    def attach_clip(
        track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int | None, prov: Provenance, *, additive: bool = False
    ) -> str:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        tk_id = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        cid = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[tk_id] = Take(
            id=tk_id, artifact_sha256=sha, artifact_ext=ext,
            adapter="super_instrument" if track_id in ("vocals", "guitar", "bass", "fly_lead") else "builtin_synth",
            params=params, seed=seed, metrics=compute_metrics(audio, SR), provenance=prov,
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=cid, start_bar=start_bar, end_bar=end_bar, active_take_id=tk_id, takes=[tk_id])
        )
        s0, s1 = grid.bar_range_to_samples(start_bar, end_bar)
        n_copy = min(len(audio), total_samples - s0, s1 - s0)
        if additive:
            stems[track_id][s0 : s0 + n_copy] += audio[:n_copy]
        else:
            stems[track_id][s0 : s0 + n_copy] = audio[:n_copy]
        return tk_id

    # Extract iconic v1.5 gritty rock male singer anchor from Chorus 1 (bars 13..21)
    v15_voc_tr = v15_proj.data.get_track("vocals")
    v15_c1_clip = next(c for c in v15_voc_tr.clips if c.start_bar == 13)
    v15_c1_tk = v15_proj.data.takes[v15_c1_clip.active_take_id]
    v15_c1_aud, _ = v15_proj.store.get_audio(v15_c1_tk.artifact_sha256, ext=v15_c1_tk.artifact_ext)
    voc_anchor_wav = tmpdir / "v15_rock_singer_anchor.wav"
    sf.write(voc_anchor_wav, v15_c1_aud[: min(len(v15_c1_aud), 8 * SR)], SR, subtype="PCM_24")

    # Copy all 5 instrument tracks untouched from v1.5
    for src_tr in v15_proj.data.tracks:
        tid = src_tr.id
        proj.add_track(tid, src_tr.name, role=src_tr.role, adapter=("super_instrument" if tid in ("vocals", "guitar", "bass", "fly_lead") else "builtin_synth"))
        proj.set_track_mix(tid, gain_db=src_tr.mix.gain_db, pan=src_tr.mix.pan)
        if src_tr.identity:
            proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=src_tr.identity.prompt)
        stems[tid] = np.zeros((total_samples, 2), dtype=np.float32)
        if tid == "vocals":
            lyrs = [
                LyricEvent(start_tick=_bar_beat_tick(sb, 0.0), text=VOCAL_LYRICS_BY_SECTION[sid])
                for sid, _sn, sb, _eb in SECTION_DEFS
                if sid in VOCAL_LYRICS_BY_SECTION
            ]
            proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=parts["vocals"], lyrics=lyrs)
            continue
        if tid in parts:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=parts[tid])
        for clip in src_tr.clips:
            tk = v15_proj.data.takes[clip.active_take_id]
            aud, _ = v15_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            prov = Provenance(
                operation="reuse_stem", producer="daw_core",
                inputs=[ProvenanceInput(kind="take", ref=f"karpanen_v1_5:{tk.id}", role="source_stem", sha256=tk.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                params={"source_project": str(v15_dir), "track_id": tid, "bars": [clip.start_bar, clip.end_bar]},
                seed=tk.seed, created_at=_utc_now(),
            )
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed, prov)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Rendering Paha Kärpänen v2 (Stage 5 Dual-LoRA) on {device} ===", flush=True)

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

    cap_rock = (
        "solo gritty raspy aggressive male punk rock baritone singing voice in finnish, "
        "intense theatrical industrial rock energy, crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
    )
    cap_shout = (
        "solo fierce aggressive shouting raspy male rock voice in finnish, dramatic theatrical shouted exclamation, "
        "crisp native finnish pronunciation, dry studio vocal only, no instruments"
    )

    sec_jobs = [
        ("verse1",    5, 13, False, 0.82, 2.6, 5105, "[Chorus]\nOlen paha kärpänen.\nLäven paitaas vetäsen.\nKättäs ovelasti väistäen."),
        ("chorus1",  13, 21, False, 0.82, 2.6, 5113, "[Chorus]\nOlen paha kärpäääänen.\nIhoasi luvatta maistanen.\nTauteja kantaen.\nJee!"),
        ("verse2",   21, 29, False, 0.82, 2.6, 5121, "[Chorus]\nOlen paha kärpänen.\nIso mutta viekas,\nnäkymiltä liukas."),
        ("splat",    29, 31, True,  0.74, 2.4, 5129, "[Spoken Word]\nKuolet! Splät!"),
        ("breakdown",32, 37, False, 0.82, 2.6, 5133, "[Chorus]\nVielä en kuolekaan,\nyhä mä surisen!"),
        ("chorus2",  37, 45, False, 0.82, 2.6, 5137, "[Chorus]\nOlen paha kärpäääänen.\nIhoasi luvatta maistanen.\nTauteja kantaen.\nJee!"),
        ("outro",    45, 49, False, 0.82, 2.6, 5145, "[Chorus]\nOlen paha kärpänen.\nHyvin paha kärpänen."),
    ]
    metrics_report: dict[str, Any] = {}
    sec_per_beat = 60.0 / BPM

    for key, sb, eb, is_shout, dec_scale, cfg_val, seed, lyr_text in sec_jobs:
        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(dec_scale)
        set_lyric_encoder_lora_scale(dit, 1.0)

        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)

        if is_shout:
            # Punchy 2-bar shout contour: "Kuo-let!" (bar 29 beats 0.0..1.4) + "Splät!" (bar 29 beat 2.2..3.6)
            raw_sp = [
                (0.10, 0.55, 58, 124), (0.70, 0.65, 55, 122),  # Kuo-let!
                (2.10, 1.25, 62, 127),                         # SPLÄT!
            ]
            g_notes = [GuideNote(b0 * sec_per_beat, (b0 + bd) * sec_per_beat, p, v / 127.0) for b0, bd, p, v in raw_sp]
            sec_notes = [NoteEvent(id=f"sp_{i}", start_tick=_bar_beat_tick(sb, b0), duration_ticks=int(round(bd * PPQ)), pitch=p, velocity=v) for i, (b0, bd, p, v) in enumerate(raw_sp)]
            g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=8.0, release_ms=12.0)
            cap = cap_shout
        else:
            t0_tick = grid.bar_to_tick(sb)
            t1_tick = grid.bar_to_tick(eb)
            sec_notes = [n for n in parts["vocals"] if (n.start_tick + n.duration_ticks) > t0_tick and n.start_tick < t1_tick]
            g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=t0_tick)
            g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=7.0, release_ms=11.0)
            cap = cap_rock

        src_wav = tmpdir / f"src_{key}.wav"
        write_audio_file(src_wav, g_arr, SR)

        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(voc_anchor_wav),
            repainting_start=0.0,
            repainting_end=dur,
            caption=cap,
            lyrics=lyr_text,
            instrumental=False,
            vocal_language="fi",
            bpm=int(round(BPM)),
            keyscale="D minor",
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
            raise RuntimeError(f"Karpanen v2 vocal failed {key}: {res.error or res.status_message}")
        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt = round(time.perf_counter() - t0, 1)
        pf = measure_pitch_fidelity(g_arr, va, SR, fmin=70.0)
        va = _soft_gate_from_notes(va, sec_notes, grid, start_bar=sb, release_sec=0.55)
        va = _normalize_rms(va, 0.190 if is_shout else 0.185)

        print(f"  [karpanen v2 stage5 | {key:10s} {sb:2d}..{eb:2d}] {dt:4.1f}s oct_fold={pf['within_1_semitone_octave_folded']:.3f}", flush=True)
        attach_clip(
            "vocals", sb, eb, va,
            {"config_path": "acestep-v15-xl-base", "lora": "stage5_fi_vocal_xl", "lyric_encoder_lora": True, "lora_scale": dec_scale, "lyric_lora_scale": 1.0, "steps": 32, "guidance_scale": cfg_val, "caption": cap, "lyrics": lyr_text},
            seed,
            Provenance(
                operation="render_region", producer="super_instrument", model="acestep-v15-xl-base", lora=str(s5_lora),
                inputs=[ProvenanceInput(kind="take", ref=f"karpanen_v1_5:{v15_c1_tk.id}", role="timbre_anchor", sha256=v15_c1_tk.artifact_sha256, range_bars=[13, 21])],
                params={"steps": 32, "lora_scale": dec_scale, "lyric_lora_scale": 1.0, "vocal_language": "fi", "seed": seed},
                seed=seed, created_at=_utc_now(),
            ),
            additive=False,
        )
        metrics_report[f"voc_{key}"] = {"sec": dt, "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3)}

    proj.data.get_track("vocals").clips.sort(key=lambda c: c.start_bar)
    proj.save()

    # Exact v1.5 industrial rock master chain (with crisp +1.5dB Stage 5 vocal presence!)
    sos_hp110 = butter(2, 110.0, btype="highpass", fs=SR, output="sos")
    sos_hp35 = butter(2, 35.0, btype="highpass", fs=SR, output="sos")
    sos_hp320 = butter(2, 320.0, btype="highpass", fs=SR, output="sos")

    def apply_hp(arr: np.ndarray, sos: np.ndarray) -> np.ndarray:
        return np.stack([sosfiltfilt(sos, arr[:, c]) for c in range(2)], axis=-1).astype(np.float32)

    voc_clean = _soft_compressor(apply_hp(stems["vocals"], sos_hp110), threshold=0.18, ratio=3.5)
    slap_d = int(0.110 * SR)
    voc_fx = voc_clean.copy()
    voc_fx[slap_d:] += 0.10 * voc_clean[:-slap_d]
    ir_v = np.random.default_rng(7).normal(0, 1, (int(0.45 * SR), 2)).astype(np.float32) * np.exp(-np.arange(int(0.45 * SR))[:, None] / (0.10 * SR))
    ir_v[0] = 0.0
    voc_fx += 0.12 * np.stack([fftconvolve(voc_clean[:, c], ir_v[:, c], mode="full")[:total_samples] for c in range(2)], axis=-1)

    t_arr = np.arange(total_samples, dtype=np.float32) / float(SR)
    bar_arr = t_arr * (BPM / 60.0) / 4.0
    splat_boost = np.where((bar_arr >= 28.0) & (bar_arr < 30.2), 1.35, 1.0).astype(np.float32)
    voc_fx = (voc_fx * splat_boost[:, None]).astype(np.float32)

    gtr_clean = apply_hp(stems["guitar"], sos_hp110)
    haas = int(0.012 * SR)
    gtr_wide = gtr_clean.copy()
    gtr_wide[haas:, 1] = gtr_clean[:-haas, 1]

    bass_clean = apply_hp(stems["bass"], sos_hp35)
    b_mono = 0.5 * (bass_clean[:, 0] + bass_clean[:, 1])
    bass_fx = np.stack([b_mono, b_mono], axis=-1).astype(np.float32)

    fly_clean = apply_hp(stems["fly_lead"], sos_hp320)
    d_l, d_r = int(0.150 * SR), int(0.300 * SR)
    fly_fx = fly_clean.copy()
    fly_fx[d_l:, 0] += 0.28 * fly_clean[:-d_l, 1]
    fly_fx[d_r:, 1] += 0.24 * fly_clean[:-d_r, 0]
    lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.42 * t_arr).astype(np.float32)
    fly_fx[:, 0] *= (0.78 + 0.44 * lfo)
    fly_fx[:, 1] *= (0.78 + 0.44 * (1.0 - lfo))

    drums_stem = stems["drums"]
    drums_compressed = np.tanh(drums_stem * 2.8).astype(np.float32) * 0.65
    drums_front = (0.65 * drums_stem + 0.85 * drums_compressed).astype(np.float32)
    d_mono = np.max(np.abs(drums_stem), axis=1).astype(np.float32)
    d_env = np.convolve(d_mono, np.ones(max(1, int(0.035 * SR)), dtype=np.float32) / max(1, int(0.035 * SR)), mode="same")
    d_duck = np.clip(1.0 - 0.35 * d_env, 0.80, 1.0).astype(np.float32)[:, None]

    outro_env = np.where(bar_arr >= 47.4, np.clip(1.0 - (bar_arr - 47.4) / 0.6, 0.0, 1.0), 1.0)[:, None]
    mix = (
        0.64 * voc_fx
        + 1.18 * (gtr_wide * d_duck)
        + 1.14 * (bass_fx * d_duck)
        + 1.18 * stems["karpanen_orig"]
        + 0.66 * (fly_fx * d_duck)
        + 1.55 * drums_front
    ) * outro_env
    p999 = float(np.percentile(np.abs(mix), 99.9)) + 1e-9
    mix = np.tanh((mix / max(0.82, p999)) * 1.16).astype(np.float32) * 0.90

    bdir = proj_dir / "bounces"
    bdir.mkdir(parents=True, exist_ok=True)
    m_wav = bdir / f"{project_name}_master.wav"
    m_flac = bdir / f"{project_name}_master.flac"
    m_mp3 = bdir / f"{project_name}_master.mp3"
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
    (bdir / "render_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PAHA KÄRPÄNEN v2 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
