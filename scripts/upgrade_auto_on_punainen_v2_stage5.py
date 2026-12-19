"""Auto on punainen v2 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`: `lyric_encoder_lora` + `decoder`)!

Reuses ALL 5 chaotic instrument stems untouched from `projects/auto_on_punainen_v1.daw`
(`drums`, `bass`, `brass_circus`, `keys_chaos`, `gtr_punk`) and re-renders all 8 unhinged
vocal personas ("Auto on punainen" x 8!) with Stage 5 Dual-LoRA for razor-sharp native Finnish!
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
from daw_instrument.guide_synth import GuideNote, notes_from_daw_events, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from render_auto_on_punainen import (
    BAR_CHORDS,
    BPM,
    PPQ,
    SECTION_DEFS,
    SR,
    TOTAL_BARS,
    VOCAL_SECTIONS,
    _bt,
    build_score,
)
from render_musta_joulu import _install_xpu_vram_patch, _norm_rms, _soft_gate
from upgrade_musta_joulu_v5_phonetic import apply_subtle_vocal_room


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    v1_dir = REPO_ROOT / "projects" / "auto_on_punainen_v1.daw"
    v1_proj = Project.open(v1_dir)
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"

    project_name = "auto_on_punainen_v2_stage5"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    proj = Project.init(proj_dir, name="Auto on punainen v2 (Stage 5 Dual-LoRA 8-Persona)", bpm=BPM, key="Dm")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(1, TOTAL_BARS + 1, [ChordEvent(tick=_bt(b_i, 0.0), symbol=sym) for b_i, sym in enumerate(BAR_CHORDS, start=1)])

    score = build_score()
    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-auto-v2-s5-"))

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

    for src_tr in v1_proj.data.tracks:
        tid = src_tr.id
        proj.add_track(tid, src_tr.name, role=src_tr.role, adapter=("builtin_synth" if tid == "drums" else "super_instrument"))
        proj.set_track_mix(tid, gain_db=src_tr.mix.gain_db, pan=src_tr.mix.pan)
        if src_tr.identity:
            proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=src_tr.identity.prompt)
        stems_full[tid] = np.zeros((total_samples, 2), dtype=np.float32)
        if tid == "vocals":
            voc_lyrs = [LyricEvent(start_tick=_bt(s["start_bar"], 0.0), text=s["lyrics"]) for s in VOCAL_SECTIONS]
            proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=score["vocals"], lyrics=voc_lyrs)
            continue
        if tid in score:
            proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=score[tid])
        for clip in src_tr.clips:
            tk = v1_proj.data.takes[clip.active_take_id]
            aud, _ = v1_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            prov = Provenance(
                operation="reuse_stem", producer="daw_core",
                inputs=[ProvenanceInput(kind="take", ref=f"auto_on_punainen_v1:{tk.id}", role="source_stem", sha256=tk.artifact_sha256, range_bars=[clip.start_bar, clip.end_bar])],
                params={"source_project": str(v1_dir), "track_id": tid, "bars": [clip.start_bar, clip.end_bar]},
                seed=tk.seed, created_at=_utc_now(),
            )
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed, prov)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Rendering Auto on punainen v2 (Stage 5 Dual-LoRA) on {device} (8 personas) ===", flush=True)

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
    load_info = load_super_lora(dit, s5_lora, decoder_scale=0.80, lyric_scale=1.0)
    print(f"Loaded Stage 5 Dual-LoRA: {json.dumps(load_info)}", flush=True)

    sec_per_beat = 60.0 / BPM
    metrics_report: dict[str, Any] = {}

    for sec in VOCAL_SECTIONS:
        key = sec["key"]
        sb, eb = sec["start_bar"], sec["end_bar"]
        is_spoken = bool(sec["spoken"])
        dec_scale = 0.70 if is_spoken else 0.82
        cfg_val = 2.4 if is_spoken else 2.6
        seed = int(sec["seed"]) + 100
        cap = str(sec["caption"])

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(dec_scale)
        set_lyric_encoder_lora_scale(dit, 1.0)

        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)

        if key == "s8_deadpan":
            raw_notes = [
                (10.0, 0.90, 50, 96), (10.95, 0.85, 49, 92),
                (11.95, 0.70, 48, 88),
                (12.80, 0.80, 49, 94), (13.65, 0.85, 47, 92), (14.55, 1.40, 45, 88),
            ]
            g_notes = [GuideNote(b0 * sec_per_beat, (b0 + bd) * sec_per_beat, p, v / 127.0) for b0, bd, p, v in raw_notes]
            d_notes = [NoteEvent(id=f"s8_{i}", start_tick=_bt(sb + int(b0 // 4.0), b0 % 4.0), duration_ticks=int(round(bd * PPQ)), pitch=p, velocity=v) for i, (b0, bd, p, v) in enumerate(raw_notes)]
            lyr_in = sec["lyrics"]
        else:
            t0_tick = grid.bar_to_tick(sb)
            t1_tick = grid.bar_to_tick(eb)
            d_notes = [n for n in score["vocals"] if (n.start_tick + n.duration_ticks) > t0_tick and n.start_tick < t1_tick]
            g_notes = notes_from_daw_events(d_notes, grid, offset_tick=t0_tick)
            lyr_in = sec["lyrics"] if is_spoken else re.sub(r"^\[[^\]]+\]", "[Chorus]", sec["lyrics"].strip(), count=1)

        g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=12.0 if is_spoken else 8.0, release_ms=16.0 if is_spoken else 12.0)
        src_wav = tmpdir / f"src_{key}.wav"
        write_audio_file(src_wav, g_arr, SR)

        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=None,
            repainting_start=0.0,
            repainting_end=dur,
            caption=cap,
            lyrics=lyr_in,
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
            raise RuntimeError(f"Auto v2 vocal failed {key}: {res.error or res.status_message}")
        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt = round(time.perf_counter() - t0, 1)
        pf = measure_pitch_fidelity(g_arr, va, SR, fmin=70.0)

        va = _soft_gate(va, d_notes, grid, sb, release_sec=0.65 if is_spoken else 0.55)
        target_rms = 0.160 if key == "s1_whisper" else (0.195 if key == "s7_punkchaos" else 0.180)
        va = _norm_rms(va, target_rms)
        wet = 0.13 if key == "s3_opera" else (0.09 if key == "s5_doom" else (0.02 if is_spoken else 0.06))
        va = apply_subtle_vocal_room(va, SR, wet=wet)

        print(f"  [auto v2 stage5 | {key:14s} {sb:2d}..{eb:2d}] {dt:4.1f}s oct_fold={pf['within_1_semitone_octave_folded']:.3f}", flush=True)
        attach_clip(
            "vocals", sb, eb, va,
            {"config_path": "acestep-v15-xl-base", "lora": "stage5_fi_vocal_xl", "lyric_encoder_lora": True, "lora_scale": dec_scale, "lyric_lora_scale": 1.0, "steps": 32, "guidance_scale": cfg_val, "caption": cap, "lyrics": lyr_in},
            seed,
            Provenance(
                operation="render_region", producer="super_instrument", model="acestep-v15-xl-base", lora=str(s5_lora),
                inputs=[ProvenanceInput(kind="symbolic", ref=f"vocals:{sb}-{eb}", role="persona_guide", range_bars=[sb, eb])],
                params={"steps": 32, "lora_scale": dec_scale, "lyric_lora_scale": 1.0, "vocal_language": "fi", "seed": seed},
                seed=seed, created_at=_utc_now(),
            ),
        )
        metrics_report[f"voc_{key}"] = {"sec": dt, "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3)}

    proj.data.get_track("vocals").clips.sort(key=lambda c: c.start_bar)
    proj.save()

    mix = (
        0.74 * stems_full["drums"]
        + 0.80 * stems_full["bass"]
        + 0.56 * stems_full["brass_circus"]
        + 0.52 * stems_full["keys_chaos"]
        + 0.58 * stems_full["gtr_punk"]
        + 1.32 * stems_full["vocals"]
    )
    pk = float(np.max(np.abs(mix))) + 1e-9
    if pk > 0.88:
        mix = mix * (0.88 / pk)
    mix = np.tanh(mix * 1.04).astype(np.float32) * 0.95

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
    print("\n=== AUTO ON PUNAINEN v2 (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
