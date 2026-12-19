"""Yöhön lentää (`projects/demonstration.daw`) v2 — Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`)!

Reuses the chamber ensemble stems (`cello`, `violin`, `clarinet`) untouched from `demonstration.daw`
and upgrades the Finnish vocal track ("Yöhön lentää pieni lintu / yllä hiljaisen maan / laulu jää vielä soimaan...")
from Stage 1 (`stage1_super`) to Stage 5 Dual-LoRA (`stage5_fi_vocal_xl`), keeping non-destructive
takes and bouncing a fresh master!
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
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
    NoteEvent,
    Project,
    Provenance,
    ProvenanceInput,
    Take,
)
from daw_core.audio import compute_metrics
from daw_core.store import read_audio_file, write_audio_file
from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION
from daw_instrument.eval import measure_pitch_fidelity
from daw_instrument.guide_synth import notes_from_daw_events, render_notes_to_guide
from daw_instrument.lora_utils import load_super_lora, set_lyric_encoder_lora_scale
from render_musta_joulu import _install_xpu_vram_patch

SR = 48000


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    proj_dir = REPO_ROOT / "projects" / "demonstration.daw"
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"
    proj = Project.open(proj_dir)
    grid = BeatGrid(proj.data.grid, ppq=getattr(proj.data, "ppq", 960), sample_rate=SR)
    bpm = float(proj.data.grid.tempo_events[0].bpm) if proj.data.grid.tempo_events else 100.0

    # Recover exact vocal symbolic notes & lyrics from demonstration.daw/store/
    sym_p = next(
        (p for p in sorted((proj_dir / "store").glob("*.json")) if "Yöhön" in p.read_text(encoding="utf-8")),
        None,
    )
    if sym_p is None:
        raise FileNotFoundError("Could not find Yöhön lentää vocal symbolic JSON in demonstration.daw/store/")
    raw_sym = json.loads(sym_p.read_text(encoding="utf-8"))
    notes = [
        NoteEvent(
            id=str(n["id"]),
            start_tick=int(n["start_tick"]),
            duration_ticks=int(n["duration_ticks"]),
            pitch=int(n["pitch"]),
            velocity=int(n.get("velocity", 96)),
        )
        for n in raw_sym.get("notes", [])
    ]
    lyr_lines = [str(l["text"]).strip() for l in raw_sym.get("lyrics", []) if str(l.get("text", "")).strip()]
    lyr_in = "[Chorus]\n" + "\n".join(lyr_lines)
    print(f"Recovered Yöhön lentää symbolic ({len(notes)} notes):\n{lyr_in}", flush=True)

    voc_tr = proj.data.get_track("vocals")
    clip = voc_tr.clips[0]
    prev_tk = proj.data.takes[clip.active_take_id]
    sb, eb = int(clip.start_bar), int(clip.end_bar)
    n_samp = grid.bar_range_duration_samples(sb, eb)
    dur = float(n_samp) / float(SR)

    g_notes = notes_from_daw_events(notes, grid, offset_tick=grid.bar_to_tick(sb))
    g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=8.0, release_ms=12.0)
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-demo-s5-"))
    src_wav = tmpdir / "src_yohon.wav"
    write_audio_file(src_wav, g_arr, SR)

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Upgrading Yöhön lentää (demonstration.daw) to Stage 5 Dual-LoRA on {device} ===", flush=True)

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
    load_super_lora(dit, s5_lora, decoder_scale=0.82, lyric_scale=1.0)
    set_lyric_encoder_lora_scale(dit, 1.0)

    cap = (
        "solo expressive clear emotional smooth legato female chamber pop singing voice in finnish, "
        "natural human singing vibrato, crisp native finnish articulation, clean dry studio acapella singing vocals only, no instruments"
    )
    seed = 5101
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
        bpm=int(round(bpm)),
        keyscale="D minor",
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
        raise RuntimeError(f"Demo vocal failed: {res.error or res.status_message}")
    va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
    va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
    dt = round(time.perf_counter() - t0, 1)
    pf = measure_pitch_fidelity(g_arr, va, SR, fmin=75.0)

    # Match loudness cleanly to original vocal take
    prev_rms_db = float(prev_tk.metrics.get("rms_dbfs", -18.0)) if prev_tk.metrics else -18.0
    target_rms = float(np.clip(10.0 ** (prev_rms_db / 20.0), 0.12, 0.20))
    cur_rms = float(np.sqrt(np.mean(va.astype(np.float64) ** 2))) + 1e-9
    va = (va * min(3.0, target_rms / cur_rms)).astype(np.float32)
    pk = float(np.max(np.abs(va))) + 1e-9
    if pk > 0.90:
        va = va * (0.90 / pk)

    sha, ext = proj.store.put_audio(va, SR, ext="flac")
    new_tk_id = f"take-s5-{uuid.uuid4().hex[:8]}"
    proj.data.takes[new_tk_id] = Take(
        id=new_tk_id,
        artifact_sha256=sha,
        artifact_ext=ext,
        adapter="super_instrument",
        params={"config_path": "acestep-v15-xl-base", "lora": "stage5_fi_vocal_xl", "lyric_encoder_lora": True, "lora_scale": 0.82, "lyric_lora_scale": 1.0, "steps": 32, "guidance_scale": 2.6, "caption": cap, "lyrics": lyr_in},
        seed=seed,
        metrics=compute_metrics(va, SR),
        provenance=Provenance(
            operation="rework_from_provenance", producer="super_instrument", model="acestep-v15-xl-base", lora=str(s5_lora),
            inputs=[
                ProvenanceInput(kind="take", ref=prev_tk.id, role="rework_source", sha256=prev_tk.artifact_sha256, range_bars=[sb, eb]),
                ProvenanceInput(kind="symbolic", ref=sym_p.stem, role="symbolic_guide", sha256=sym_p.stem, range_bars=[sb, eb]),
            ],
            params={"steps": 32, "lora_scale": 0.82, "lyric_lora_scale": 1.0, "vocal_language": "fi", "seed": seed},
            seed=seed, actor="agent", created_at=_utc_now(),
        ),
    )
    clip.takes.append(new_tk_id)
    clip.active_take_id = new_tk_id
    proj.save()

    bdir = proj_dir / "bounces"
    bdir.mkdir(parents=True, exist_ok=True)
    m_wav = bdir / "demonstration_stage5_master.wav"
    m_mp3 = bdir / "demonstration_stage5_master.mp3"
    proj.bounce(m_wav)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m_wav), "-b:a", "320k", str(m_mp3)], check=True)

    summary = {
        "project": str(proj_dir),
        "master_wav": str(m_wav),
        "master_mp3": str(m_mp3) if m_mp3.is_file() else None,
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "new_take": new_tk_id,
        "voc_sec": dt,
        "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 3),
    }
    (bdir / "stage5_rework_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== YÖHÖN LENTÄÄ (STAGE 5 DUAL-LORA) DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
