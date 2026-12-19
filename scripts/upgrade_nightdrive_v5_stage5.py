"""Nightdrive v5 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`: `lyric_encoder_lora` + `decoder`)!

Reuses ALL 4 approved v4.1 instrument stems (`bass`, `pad`, `lead`, `drums`) + the iconic v4.1
female synthwave singer timbre anchor (`1a82eab5...`), then re-renders all 7 Finnish vocal sections
with Stage 5 Dual-LoRA (`lyric_scale=1.0`, `decoder_scale=0.82`) and applies v4.1's polished
master chain (smooth vocal compression + Bridge vocal automation on "Elän ilman sydäntä")!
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
from daw_instrument.guide_synth import notes_from_daw_events, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from polish_nightdrive_v4_1 import _soft_vocal_compressor
from render_musta_joulu import _install_xpu_vram_patch
from render_nightdrive_super import (
    BAR_CHORDS,
    BPM,
    CHORD_NAME,
    PPQ,
    SECTION_DEFS,
    SR,
    TOTAL_BARS,
    VOCAL_LYRICS_BY_SECTION,
    _bar_beat_tick,
    add_stereo_fx,
    build_nightdrive_parts,
    normalize_rms,
)
from render_nightdrive_v4_cohesive import _soft_gate_from_notes


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    v41_dir = REPO_ROOT / "projects" / "nightdrive_super_v4_1_xl_polished.daw"
    v41_proj = Project.open(v41_dir)
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"

    project_name = "nightdrive_v5_stage5"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Nightdrive v5 (Stage 5 Dual-LoRA Finnish Vocal XL)", bpm=BPM, key="Am")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bar_beat_tick(b_i, 0.0), symbol=CHORD_NAME[c]) for b_i, c in enumerate(BAR_CHORDS, start=1)],
    )

    parts = build_nightdrive_parts()
    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-nightdrive-v5-s5-"))

    def attach_clip(
        track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int | None, prov: Provenance
    ) -> str:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        tk_id = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        cid = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[tk_id] = Take(
            id=tk_id, artifact_sha256=sha, artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params, seed=seed, metrics=compute_metrics(audio, SR), provenance=prov,
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=cid, start_bar=start_bar, end_bar=end_bar, active_take_id=tk_id, takes=[tk_id])
        )
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(audio))
        stems_full[track_id][s0:s1] = audio[: s1 - s0]
        return tk_id

    # Extract iconic v4.1 female synthwave singer anchor
    v41_voc_tr = v41_proj.data.get_track("vocals")
    anc_sha_src = v41_voc_tr.identity.artifact_sha256 if v41_voc_tr.identity else None
    if anc_sha_src:
        anc_aud, _ = v41_proj.store.get_audio(anc_sha_src, ext="flac")
    else:
        c21 = next(c for c in v41_voc_tr.clips if c.start_bar == 21)
        t21 = v41_proj.data.takes[c21.active_take_id]
        anc_aud, _ = v41_proj.store.get_audio(t21.artifact_sha256, ext=t21.artifact_ext)
        anc_sha_src = t21.artifact_sha256
    voc_anchor_wav = tmpdir / "v41_singer_anchor.wav"
    sf.write(voc_anchor_wav, anc_aud[: min(len(anc_aud), 8 * SR)], SR, subtype="PCM_24")

    # Copy all 4 instrument tracks untouched from v4.1
    for src_tr in v41_proj.data.tracks:
        tid = src_tr.id
        proj.add_track(tid, src_tr.name, role=src_tr.role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=src_tr.mix.gain_db, pan=src_tr.mix.pan)
        if src_tr.identity:
            proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=src_tr.identity.prompt)
        stems_full[tid] = np.zeros((total_samples, 2), dtype=np.float32)
        if tid == "vocals":
            lyrs = [
                LyricEvent(start_tick=_bar_beat_tick(sb, 0.0), text=VOCAL_LYRICS_BY_SECTION[sid])
                for sid, _sn, sb, _eb, _ch in SECTION_DEFS
                if sid in VOCAL_LYRICS_BY_SECTION
            ]
            proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=parts["vocals"], lyrics=lyrs)
            continue
        if tid in parts:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=parts[tid])
        for clip in src_tr.clips:
            tk = v41_proj.data.takes[clip.active_take_id]
            aud, _ = v41_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            prov = Provenance(
                operation="reuse_stem", producer="daw_core",
                inputs=[ProvenanceInput(kind="take", ref=f"nightdrive_v4_1:{tk.id}", role="source_stem", sha256=tk.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                params={"source_project": str(v41_dir), "track_id": tid, "bars": [clip.start_bar, clip.end_bar]},
                seed=tk.seed, created_at=_utc_now(),
            )
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed, prov)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Rendering Nightdrive v5 (Stage 5 Dual-LoRA) on {device} (7 vocal sections) ===", flush=True)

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

    voc_cap = (
        "solo expressive intimate emotional smooth legato female synthwave pop singing voice in finnish, "
        "natural human singing phrasing and vibrato, crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
    )
    voc_secs = [(sid, sb, eb) for sid, _sn, sb, eb, _ch in SECTION_DEFS if sid in VOCAL_LYRICS_BY_SECTION]
    metrics_report: dict[str, Any] = {}

    for s_idx, (sid, sb, eb) in enumerate(voc_secs, start=1):
        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(0.82)
        set_lyric_encoder_lora_scale(dit, 1.0)

        t0_tick = grid.bar_to_tick(sb)
        t1_tick = grid.bar_to_tick(eb)
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in parts["vocals"] if (n.start_tick + n.duration_ticks) > t0_tick and n.start_tick < t1_tick]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=t0_tick)
        g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=8.0, release_ms=12.0)
        src_wav = tmpdir / f"src_{sid}.wav"
        write_audio_file(src_wav, g_arr, SR)

        # Keep Stage 5 firmly in singing mode while lyric_encoder provides 100% native Finnish!
        lyr_raw = VOCAL_LYRICS_BY_SECTION[sid].strip()
        lyr_in = re.sub(r"^\[[^\]]+\]", "[Chorus]", lyr_raw, count=1)
        seed = 6500 + s_idx * 37
        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(voc_anchor_wav),
            repainting_start=0.0,
            repainting_end=dur,
            caption=voc_cap,
            lyrics=lyr_in,
            instrumental=False,
            vocal_language="fi",
            bpm=int(round(BPM)),
            keyscale="A minor",
            timesignature="4",
            duration=dur,
            inference_steps=32,
            guidance_scale=2.6,
            use_adg=True,
            shift=3.0,
            seed=seed,
            thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Nightdrive v5 vocal failed {sid}: {res.error or res.status_message}")
        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt = round(time.perf_counter() - t0, 1)
        pf = measure_pitch_fidelity(g_arr, va, SR, fmin=75.0)
        va = _soft_gate_from_notes(va, sec_notes, grid, start_bar=sb, release_sec=0.60)
        va = normalize_rms(va, 0.175)

        print(f"  [nightdrive v5 stage5 | {sid:8s} {sb:2d}..{eb:2d}] {dt:4.1f}s oct_fold={pf['within_1_semitone_octave_folded']:.3f}", flush=True)
        attach_clip(
            "vocals", sb, eb, va,
            {"config_path": "acestep-v15-xl-base", "lora": "stage5_fi_vocal_xl", "lyric_encoder_lora": True, "lora_scale": 0.82, "lyric_lora_scale": 1.0, "steps": 32, "guidance_scale": 2.6, "caption": voc_cap, "lyrics": lyr_in},
            seed,
            Provenance(
                operation="render_region", producer="super_instrument", model="acestep-v15-xl-base", lora=str(s5_lora),
                inputs=[ProvenanceInput(kind="take", ref=f"nightdrive_v4_1:anchor", role="timbre_anchor", sha256=anc_sha_src, range_bars=[21, 25])],
                params={"steps": 32, "lora_scale": 0.82, "lyric_lora_scale": 1.0, "vocal_language": "fi", "seed": seed},
                seed=seed, created_at=_utc_now(),
            ),
        )
        metrics_report[f"voc_{sid}"] = {"sec": dt, "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3)}

    proj.data.get_track("vocals").clips.sort(key=lambda c: c.start_bar)
    proj.save()

    # Exact v4.1 polished synthwave master chain + Bridge vocal automation
    t_arr = np.arange(total_samples, dtype=np.float32) / float(SR)
    bar_arr = t_arr * (BPM / 60.0) / 4.0

    voc_env = np.ones(total_samples, dtype=np.float32)
    voc_env = np.where((bar_arr >= 44.0) & (bar_arr < 48.0), 0.68, voc_env)
    voc_env = np.where((bar_arr >= 48.0) & (bar_arr < 52.0), 0.84, voc_env)
    k_sm = int(0.25 * SR)
    voc_env = np.convolve(voc_env, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same")

    voc_leveled = _soft_vocal_compressor(stems_full["vocals"], sr=SR, threshold=0.22, ratio=3.2)
    voc_leveled = (voc_leveled * voc_env[:, None]).astype(np.float32)

    pad_fx = add_stereo_fx(stems_full["pad"], hpf_hz=120.0, sidechain_depth=0.58, reverb_mix=0.22, stereo_width=1.35)
    lead_fx = add_stereo_fx(stems_full["lead"], hpf_hz=200.0, sidechain_depth=0.35, delay_mix=0.34, reverb_mix=0.24, stereo_width=1.15)
    bass_fx = add_stereo_fx(stems_full["bass"], hpf_hz=32.0, sidechain_depth=0.18, stereo_width=0.20)
    voc_fx = add_stereo_fx(voc_leveled, hpf_hz=110.0, delay_mix=0.14, reverb_mix=0.22, stereo_width=1.05)
    lead_fx[:, 0] *= 0.88
    lead_fx[:, 1] *= 1.12

    outro_env = np.where(bar_arr >= 62.5, np.clip(1.0 - (bar_arr - 62.5) / 1.5, 0.0, 1.0), 1.0)[:, None]
    mix = (1.20 * voc_fx + 0.88 * bass_fx + 0.68 * pad_fx + 0.58 * lead_fx + 0.74 * stems_full["drums"]) * outro_env
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.85:
        mix = mix * (0.85 / peak)
    mix = np.tanh(mix * 1.05).astype(np.float32) * 0.95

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
    print("\n=== NIGHTDRIVE v5 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
