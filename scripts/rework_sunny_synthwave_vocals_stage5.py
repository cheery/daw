"""Rework all 5 vocal clips in `projects/sunny_synthwave_starter.daw` from their exact provenance
using Stage 5 Dual-LoRA (`loras/stage5_fi_vocal_xl`: `decoder` + `lyric_encoder_lora`).

For each vocal clip, reads its active take's provenance:
  - exact symbolic guide snapshot from `store/<sha256>.json` (sliced to clip's `[start_bar, end_bar)`)
  - exact `caption`, `lyrics`, `vocal_language`, and `seed`
Re-renders with `stage5_fi_vocal_xl` (`lyric_scale=1.0` for crisp native Finnish G2P), attaches
each new take non-destructively to the existing clip (preserving all prior takes for A/B switching
in `daw-web` + saving an immutable revision snapshot), and bounces the updated master mix!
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


def _load_symbolic_notes_for_range(
    proj_dir: Path,
    sym_sha: str | None,
    grid: BeatGrid,
    start_bar: int,
    end_bar: int,
) -> list[NoteEvent]:
    if not sym_sha:
        return []
    sym_p = proj_dir / "store" / f"{sym_sha}.json"
    if not sym_p.is_file():
        return []
    raw = json.loads(sym_p.read_text(encoding="utf-8"))
    t0 = grid.bar_to_tick(start_bar)
    t1 = grid.bar_to_tick(end_bar)
    out: list[NoteEvent] = []
    for n in raw.get("notes", []):
        st = int(n["start_tick"])
        dur = int(n["duration_ticks"])
        if (st + dur) > t0 and st < t1:
            out.append(
                NoteEvent(
                    id=str(n.get("id", f"n_{st}")),
                    start_tick=st,
                    duration_ticks=dur,
                    pitch=int(n["pitch"]),
                    velocity=int(n.get("velocity", 96)),
                )
            )
    out.sort(key=lambda x: (x.start_tick, x.pitch))
    return out


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    proj_dir = REPO_ROOT / "projects" / "sunny_synthwave_starter.daw"
    s5_lora = REPO_ROOT / "loras" / "stage5_fi_vocal_xl"
    if not (s5_lora / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing Stage 5 LoRA at {s5_lora}")

    proj = Project.open(proj_dir)
    grid = BeatGrid(proj.data.grid, ppq=getattr(proj.data, "ppq", 960), sample_rate=SR)
    bpm = float(proj.data.grid.tempo_events[0].bpm) if proj.data.grid.tempo_events else 118.0
    key_str = str(proj.data.grid.key or "G")
    keyscale = f"{key_str} major" if len(key_str) <= 2 and not key_str.endswith("m") else key_str

    voc_tr = proj.data.get_track("vocals")
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-sunny-s5-"))

    _install_xpu_vram_patch()
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n=== Reworking {len(voc_tr.clips)} vocal clips in sunny_synthwave_starter.daw with Stage 5 Dual-LoRA ({device}) ===", flush=True)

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

    load_info = load_super_lora(dit, s5_lora, decoder_scale=0.72, lyric_scale=1.0)
    print(f"Loaded Stage 5 Dual-LoRA: {json.dumps(load_info)}", flush=True)

    report: list[dict[str, Any]] = []

    for idx, clip in enumerate(voc_tr.clips, start=1):
        prev_tk_id = clip.active_take_id
        prev_tk = proj.data.takes[prev_tk_id]
        prev_prov = prev_tk.provenance
        pp = dict(prev_prov.params) if (prev_prov and prev_prov.params) else dict(prev_tk.params)

        sb, eb = int(clip.start_bar), int(clip.end_bar)
        n_samp = grid.bar_range_duration_samples(sb, eb)
        dur = float(n_samp) / float(SR)

        # Recover exact provenance metadata
        caption = str(pp.get("caption") or voc_tr.identity.prompt or "")
        orig_lyrics = str(pp.get("lyrics") or "[Verse]")
        vocal_language = str(pp.get("vocal_language") or "fi")
        seed = int(prev_tk.seed) if prev_tk.seed is not None else (5500 + idx * 17)

        sym_inp = next((inp for inp in (prev_prov.inputs if prev_prov else []) if inp.kind == "symbolic"), None)
        sym_sha = sym_inp.sha256 if sym_inp else None
        expected_notes = int(pp.get("notes_count", 0))
        notes = _load_symbolic_notes_for_range(proj_dir, sym_sha, grid, sb, eb) if expected_notes > 0 else []

        is_spoken = ("[spoken word]" in orig_lyrics.lower()) or ("spoken word" in caption.lower())
        is_thunder_fx = "thunder" in caption.lower()

        if is_spoken:
            dec_scale = 0.68
            cfg_val = 2.3
            lyrics_in = orig_lyrics
            att_ms, rel_ms = 10.0, 14.0
        elif is_thunder_fx:
            dec_scale = 0.72
            cfg_val = 2.2
            lyrics_in = orig_lyrics
            att_ms, rel_ms = 8.0, 12.0
        else:
            # Pop singing clip: keep Stage 5 firmly in singing mode while lyric_encoder provides crisp Finnish
            dec_scale = 0.82
            cfg_val = 2.5
            lyrics_in = re.sub(r"^\[Verse\]", "[Chorus]", orig_lyrics.strip(), count=1, flags=re.IGNORECASE)
            att_ms, rel_ms = 8.0, 12.0

        offset_tick = grid.bar_to_tick(sb)
        g_notes = notes_from_daw_events(notes, grid, offset_tick=offset_tick)
        g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR, attack_ms=att_ms, release_ms=rel_ms)
        src_wav = tmpdir / f"src_clip{idx}_{sb}_{eb}.wav"
        write_audio_file(src_wav, g_arr, SR)

        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(dec_scale)
        set_lyric_encoder_lora_scale(dit, 1.0)

        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=None,
            repainting_start=0.0,
            repainting_end=dur,
            caption=caption,
            lyrics=lyrics_in,
            instrumental=False,
            vocal_language=vocal_language,
            bpm=int(round(bpm)),
            keyscale=keyscale,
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
            raise RuntimeError(f"Stage 5 rework failed on clip {clip.id}: {res.error or res.status_message}")

        va, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        va = va[:n_samp] if len(va) >= n_samp else np.pad(va, ((0, n_samp - len(va)), (0, 0)))
        dt = round(time.perf_counter() - t0, 1)

        # Match loudness cleanly to the original take's RMS (capped to safe studio range)
        prev_rms_db = float(prev_tk.metrics.get("rms_dbfs", -18.0)) if prev_tk.metrics else -18.0
        target_rms = float(np.clip(10.0 ** (prev_rms_db / 20.0), 0.11, 0.20))
        cur_rms = float(np.sqrt(np.mean(va.astype(np.float64) ** 2))) + 1e-9
        if cur_rms > 1e-4:
            va = va * min(3.0, target_rms / cur_rms)
        pk = float(np.max(np.abs(va))) + 1e-9
        if pk > 0.90:
            va = va * (0.90 / pk)
        va = va.astype(np.float32)

        oct_fold = None
        if g_notes:
            pf = measure_pitch_fidelity(g_arr, va, SR, fmin=70.0)
            oct_fold = round(float(pf["within_1_semitone_octave_folded"]), 3)

        sha, ext = proj.store.put_audio(va, SR, ext="flac")
        new_tk_id = f"take-s5-{uuid.uuid4().hex[:8]}"
        prov_inputs = [
            ProvenanceInput(
                kind="take",
                ref=prev_tk_id,
                role="rework_source_provenance",
                sha256=prev_tk.artifact_sha256,
                range_bars=[sb, eb],
            ),
        ]
        if sym_sha:
            prov_inputs.append(
                ProvenanceInput(
                    kind="symbolic",
                    ref=sym_sha,
                    role="symbolic_guide",
                    sha256=sym_sha,
                    range_bars=[sb, eb],
                )
            )
        new_tk = Take(
            id=new_tk_id,
            artifact_sha256=sha,
            artifact_ext=ext,
            adapter="super_instrument",
            params={
                "backend": "ace_step",
                "config_path": "acestep-v15-xl-base",
                "lora_path": str(s5_lora),
                "lora_scale": dec_scale,
                "lyric_lora_scale": 1.0,
                "steps": 32,
                "guidance_scale": cfg_val,
                "caption": caption,
                "lyrics": lyrics_in,
                "vocal_language": vocal_language,
                "notes_count": len(g_notes),
            },
            seed=seed,
            metrics=compute_metrics(va, SR),
            provenance=Provenance(
                operation="rework_from_provenance",
                producer="super_instrument",
                model="acestep-v15-xl-base",
                lora=str(s5_lora),
                inputs=prov_inputs,
                params={
                    "caption": caption,
                    "lyrics": lyrics_in,
                    "vocal_language": vocal_language,
                    "lora_path": str(s5_lora),
                    "lora_scale": dec_scale,
                    "lyric_lora_scale": 1.0,
                    "guidance_scale": cfg_val,
                    "steps": 32,
                    "notes_count": len(g_notes),
                    "track_id": "vocals",
                    "bars": [sb, eb],
                },
                seed=seed,
                actor="agent",
                created_at=_utc_now(),
            ),
        )
        proj.data.takes[new_tk_id] = new_tk
        clip.takes.append(new_tk_id)
        clip.active_take_id = new_tk_id

        entry = {
            "clip_id": clip.id,
            "bars": [sb, eb],
            "prev_take": prev_tk_id,
            "new_take": new_tk_id,
            "notes": len(g_notes),
            "dec_scale": dec_scale,
            "lyr_scale": 1.0,
            "seed": seed,
            "sec": dt,
            "oct_fold": oct_fold,
            "caption": caption[:72],
            "lyrics": lyrics_in,
        }
        report.append(entry)
        print(
            f"  [clip {idx} | bars {sb:2d}..{eb:2d}] {new_tk_id} ({len(g_notes):2d} notes, dec={dec_scale}, {dt:4.1f}s, oct={oct_fold})",
            flush=True,
        )

    proj.save()
    print("\nSaved non-destructive Stage 5 takes into sunny_synthwave_starter.daw!", flush=True)

    # Bounce updated master mix cleanly via daw_core Project.bounce()
    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    wav_out = bounces_dir / "sunny_synthwave_starter_stage5_master.wav"
    mp3_out = bounces_dir / "sunny_synthwave_starter_stage5_master.mp3"
    bounce_res = proj.bounce(wav_out)
    if shutil.which("ffmpeg"):
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav_out), "-b:a", "320k", str(mp3_out)],
            check=True,
        )

    summary = {
        "project": str(proj_dir),
        "master_wav": str(wav_out),
        "master_mp3": str(mp3_out) if mp3_out.is_file() else None,
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "bounce": bounce_res,
        "reworked_clips": report,
    }
    (bounces_dir / "stage5_rework_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUNNY SYNTHWAVE STARTER STAGE 5 REWORK DONE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
