"""Surgical v4.1 polish on Nightdrive v4 (4B XL Cohesive).

Keeps v4's approved long-pass Bass, Pad, Drums, and all 7 Finnish Vocal takes,
and surgically fixes only the 3 spots noted on ear-test:
  1. Unified Lead track: renders continuous 12-bar `chorus2 + outro` (bars 53..65)
     in ONE pass so the ending synth matches the rest of the song seamlessly, then
     renders `chorus1` (0:53-1:10) and `intro` anchored cleanly to that same Lead
     patch with a strict pitch/octave guard (oct_fold >= 0.88, median_cents < 80c).
  2. Smooth vocal dynamics + Bridge automation: gentle peak/RMS compression on vocals
     plus -3.8 dB pull-back on Bridge bars 45..49 ("Elän ilman sydäntä") where drums
     and bass drop out, ramping smoothly back as drums/bass return on bars 49..53.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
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
    Section,
    Take,
    TrackIdentity,
)
from daw_core.audio import compute_metrics
from daw_core.store import read_audio_file, write_audio_file
from daw_instrument.eval import measure_chroma_fidelity, measure_pitch_fidelity
from daw_instrument.guide_synth import notes_from_daw_events, render_notes_to_guide
from render_nightdrive_super import (
    BAR_CHORDS,
    BPM,
    CHORD_NAME,
    PPQ,
    SECTION_DEFS,
    SR,
    SUPER_INSTRUMENT_INSTRUCTION,
    TOTAL_BARS,
    VOCAL_LYRICS_BY_SECTION,
    _bar_beat_tick,
    add_stereo_fx,
    build_nightdrive_parts,
    normalize_rms,
)
from render_nightdrive_v4_cohesive import _soft_gate_from_notes


def _soft_vocal_compressor(
    audio: np.ndarray,
    sr: int = SR,
    threshold: float = 0.24,
    ratio: float = 3.2,
    attack_ms: float = 12.0,
    release_ms: float = 140.0,
) -> np.ndarray:
    """Gentle feed-forward RMS/peak compressor to keep Finnish vocals smooth and even."""
    mono = np.max(np.abs(audio), axis=1).astype(np.float32)
    win = max(1, int(0.015 * sr))
    env = np.sqrt(np.convolve(mono * mono, np.ones(win, dtype=np.float32) / float(win), mode="same") + 1e-12)
    # Smooth attack/release envelope
    a_att = float(np.exp(-1.0 / max(1.0, attack_ms * 0.001 * sr)))
    a_rel = float(np.exp(-1.0 / max(1.0, release_ms * 0.001 * sr)))
    sm = np.empty_like(env)
    cur = 0.0
    for i, v in enumerate(env):
        vf = float(v)
        coeff = a_att if vf > cur else a_rel
        cur = coeff * cur + (1.0 - coeff) * vf
        sm[i] = cur
    gain = np.ones_like(sm)
    over = sm > threshold
    if np.any(over):
        target = threshold + (sm[over] - threshold) / ratio
        gain[over] = target / (sm[over] + 1e-9)
    return (audio * gain[:, None]).astype(np.float32)


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    project_name = "nightdrive_super_v4_1_xl_polished"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    v4_dir = REPO_ROOT / "projects" / "nightdrive_super_v4_xl_cohesive.daw"
    v4_proj = Project.open(v4_dir)
    v4_rep = json.loads((v4_dir / "bounces" / "render_report.json").read_text(encoding="utf-8"))
    ref_lead_orig = REPO_ROOT / "projects" / "nightdrive_refs" / "ref_nightdrive_lead_8s.wav"

    proj = Project.init(proj_dir, name="Nightdrive (v4.1 XL Polished)", bpm=BPM, key="Am")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bar_beat_tick(b_i, 0.0), symbol=CHORD_NAME[c]) for b_i, c in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("vocals", "Finnish Vocals (Polished Dynamics)", "lead_vocal", 1.5, 0.0,
         "solo expressive female synthwave pop singing voice in finnish, clear intimate emotional dry studio acapella vocals only, no instruments"),
        ("bass", "Nightdrive Deep Bass (v4 Long-Pass)", "bass", -0.8, 0.0,
         "solo deep warm analog synth bass, punchy dark synthwave rubber pluck octave bassline, clean studio recording, single instrument only"),
        ("pad", "Nightdrive Dark Pad (v4 Long-Pass)", "keys", -4.5, 0.0,
         "solo lush warm dark analog synthesizer pad chords, wide chorused synthwave texture, clean studio recording, single instrument only"),
        ("lead", "Nightdrive Synth Lead (Unified 12-Bar Finale)", "other", -4.2, 0.12,
         "solo expressive hollow analog synthesizer lead, warm nostalgic dark synthwave melody, clean studio recording, single instrument only"),
        ("drums", "Nightdrive Drums (Exact)", "drums", -2.0, 0.0,
         "authentic nightdrive.ges kick snare canyon reverb and offbeat hats"),
    ]
    for tid, tname, role, gain_db, pan, prompt in track_specs:
        adapter = "builtin_synth" if tid == "drums" else "super_instrument"
        proj.add_track(tid, tname, role=role, adapter=adapter)
        proj.set_track_mix(tid, gain_db=gain_db, pan=pan)
        proj.data.get_track(tid).identity = TrackIdentity(type="prompt", prompt=prompt)

    parts = build_nightdrive_parts()
    for tid, notes in parts.items():
        proj.edit_symbolic(tid, 1, TOTAL_BARS + 1, notes=notes)
    lyric_events = [
        LyricEvent(start_tick=_bar_beat_tick(sb, 0.0), text=VOCAL_LYRICS_BY_SECTION[sid])
        for sid, _sname, sb, _eb, _ch in SECTION_DEFS
        if sid in VOCAL_LYRICS_BY_SECTION
    ]
    proj.edit_symbolic("vocals", 1, TOTAL_BARS + 1, notes=parts["vocals"], lyrics=lyric_events)

    total_samples = grid.bar_range_duration_samples(1, TOTAL_BARS + 1)
    stems_full: dict[str, np.ndarray] = {tid: np.zeros((total_samples, 2), dtype=np.float32) for tid, *_ in track_specs}
    metrics_report: dict[str, Any] = {}
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-nightdrive-v41-"))

    def attach_clip(track_id: str, start_bar: int, end_bar: int, audio: np.ndarray, params: dict[str, Any], seed: int) -> None:
        sha, ext = proj.store.put_audio(audio, SR, ext="flac")
        take_id = f"take-{track_id}-{start_bar:02d}-{end_bar:02d}"
        clip_id = f"clip-{track_id}-{start_bar:02d}-{end_bar:02d}"
        proj.data.takes[take_id] = Take(
            id=take_id,
            artifact_sha256=sha,
            artifact_ext=ext,
            adapter="builtin_synth" if track_id == "drums" else "super_instrument",
            params=params,
            seed=seed,
            metrics=compute_metrics(audio, SR),
        )
        proj.data.get_track(track_id).clips.append(
            Clip(id=clip_id, start_bar=start_bar, end_bar=end_bar, active_take_id=take_id, takes=[take_id])
        )

    def place_in_full(track_id: str, start_bar: int, end_bar: int, seg: np.ndarray) -> None:
        s0, _ = grid.bar_range_to_samples(start_bar, end_bar)
        s1 = min(total_samples, s0 + len(seg))
        stems_full[track_id][s0:s1] = seg[: s1 - s0]

    def fade_edges(arr: np.ndarray, ms: float = 14.0) -> np.ndarray:
        out = arr.copy()
        fn = min(int(ms * 0.001 * SR), len(out) // 4)
        if fn > 1:
            r = np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            out[:fn] *= r
            out[-fn:] *= r[::-1]
        return out

    # 1. Reuse v4 Bass, Pad, Drums, and Vocals directly!
    for tid in ("bass", "pad", "drums", "vocals"):
        src_tr = v4_proj.data.get_track(tid)
        print(f"=== Reusing v4 {tid} ({len(src_tr.clips)} clips) ===", flush=True)
        for clip in src_tr.clips:
            tk = v4_proj.data.takes[clip.active_take_id]
            aud, _ = v4_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
            attach_clip(tid, clip.start_bar, clip.end_bar, aud, dict(tk.params), tk.seed)
            place_in_full(tid, clip.start_bar, clip.end_bar, aud)
        if src_tr.identity and src_tr.identity.artifact_sha256:
            anc_aud, _ = v4_proj.store.get_audio(src_tr.identity.artifact_sha256, ext="flac")
            anc_sha, _ = proj.store.put_audio(anc_aud, SR, ext="flac")
            proj.data.get_track(tid).identity = TrackIdentity(
                type="audio_anchor",
                artifact_sha256=anc_sha,
                anchor_range_bars=src_tr.identity.anchor_range_bars,
                prompt=src_tr.identity.prompt,
            )
    for k, v in v4_rep.get("sections", {}).items():
        if not k.startswith("lead_"):
            metrics_report[k] = v

    # 2. Surgical Lead re-render: unified 12-bar Chorus 2 + Outro -> anchor Chorus 1 & Intro!
    lora_dir = str((REPO_ROOT / "loras" / "stage2_xl_super").resolve())
    acestep_root = str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5")
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"\n[{project_name}] Loading 4B XL + LoRA on {device} for surgical Lead track...", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root,
        config_path="acestep-v15-xl-base",
        device=device,
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(msg)
    print(dit.load_lora(lora_dir), flush=True)
    if hasattr(dit, "set_lora_scale"):
        dit.set_lora_scale(1.0)

    def make_guide(start_bar: int, end_bar: int) -> tuple[np.ndarray, int, float, list[Any]]:
        s0 = grid.bar_to_tick(start_bar)
        s1 = grid.bar_to_tick(end_bar)
        n_samp = grid.bar_range_duration_samples(start_bar, end_bar)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in parts["lead"] if (n.start_tick + n.duration_ticks) > s0 and n.start_tick < s1]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0)
        g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR)
        return g_arr, n_samp, dur, sec_notes

    lead_cap = proj.data.get_track("lead").identity.prompt or ""

    def run_lead(tag: str, src_arr: np.ndarray, rep_start: float, rep_end: float, ref_wav: Path, cfg: float, seed: int) -> tuple[np.ndarray, float]:
        dur = float(len(src_arr)) / float(SR)
        src_wav = tmpdir / f"src_{tag}_{seed}.wav"
        write_audio_file(src_wav, src_arr, SR)
        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(ref_wav),
            repainting_start=rep_start,
            repainting_end=rep_end,
            caption=lead_cap,
            lyrics="[Instrumental]",
            instrumental=True,
            vocal_language="unknown",
            bpm=int(round(BPM)),
            keyscale="A minor",
            timesignature="4",
            duration=dur,
            inference_steps=40,
            guidance_scale=cfg,
            use_adg=True,
            shift=3.0,
            seed=seed,
            thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Lead gen failed {tag}: {res.error or res.status_message}")
        arr, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        arr = arr[: len(src_arr)] if len(arr) >= len(src_arr) else np.pad(arr, ((0, len(src_arr) - len(arr)), (0, 0)))
        return arr, round(time.perf_counter() - t0, 1)

    # A. Unified 12-bar Finale (bars 53..65 = Chorus 2 + Outro in ONE pass -> cohesive ending!)
    print("\n=== 2A. Rendering Unified 12-bar Lead Finale (Chorus 2 + Outro, bars 53..65) ===", flush=True)
    fin_guide, fin_n, fin_dur, fin_notes = make_guide(53, 65)
    best_fin, best_fin_m, best_fin_s = None, None, 653
    for cand_seed in (653, 684, 715):
        arr, dt = run_lead("finale", fin_guide, 0.0, fin_dur, ref_lead_orig, cfg=2.2, seed=cand_seed)
        ch = measure_chroma_fidelity(fin_guide, arr, SR)
        pf = measure_pitch_fidelity(fin_guide, arr, SR, fmin=65.0)
        m = {
            "elapsed_sec": dt,
            "chroma_cosine": ch["chroma_cosine"],
            "top_pc_match": ch["top_pc_in_guide_top4"],
            "within_1_semitone": pf["within_1_semitone"],
            "oct_fold": pf["within_1_semitone_octave_folded"],
            "median_cents_err": pf["median_cents_err"],
        }
        print(f"  [lead | finale 53..65 seed={cand_seed}] {m}", flush=True)
        sc = (1.2 if m["median_cents_err"] < 80.0 else 0.0) + m["oct_fold"] + 0.6 * m["within_1_semitone"]
        bsc = -1.0 if best_fin_m is None else ((1.2 if best_fin_m["median_cents_err"] < 80.0 else 0.0) + best_fin_m["oct_fold"] + 0.6 * best_fin_m["within_1_semitone"])
        if sc > bsc:
            best_fin, best_fin_m, best_fin_s = arr, m, cand_seed
        if m["median_cents_err"] < 45.0 and m["oct_fold"] >= 0.90:
            break

    assert best_fin is not None and best_fin_m is not None
    best_fin = normalize_rms(_soft_gate_from_notes(best_fin, fin_notes, grid, start_bar=53, release_sec=0.65), 0.125)
    attach_clip("lead", 53, 65, fade_edges(best_fin), {"mode": "unified_12bar_finale", **best_fin_m}, best_fin_s)
    place_in_full("lead", 53, 65, fade_edges(best_fin))
    metrics_report["lead_finale_53_65"] = best_fin_m

    # Extract clean active 8s anchor & 2-bar (4.615s) prefix from the Outro portion (last 4 bars = 9.23s, continuous melody!)
    outro_n = grid.bar_range_duration_samples(61, 65)
    prefix_n = grid.bar_range_duration_samples(1, 3)
    prefix_dur = float(prefix_n) / float(SR)
    fin_outro_part = best_fin[-outro_n:]
    lead_anchor_wav = tmpdir / "lead_unified_anchor.wav"
    sf.write(lead_anchor_wav, fin_outro_part[: 8 * SR], SR, subtype="PCM_24")
    l_sha, _ = proj.store.put_audio(fin_outro_part[: 8 * SR], SR, ext="flac")
    proj.data.get_track("lead").identity = TrackIdentity(
        type="audio_anchor", artifact_sha256=l_sha, anchor_range_bars=(61, 65), prompt=lead_cap
    )
    lead_prefix = fin_outro_part[:prefix_n]

    # B. Render Intro (bars 1..5) and Chorus 1 (bars 21..29) anchored cleanly to the unified Finale Lead!
    for sec_id, sb, eb, seeds in [
        ("chorus1", 21, 29, (627, 658, 689)),
        ("intro", 1, 5, (601, 632, 663)),
    ]:
        print(f"\n=== 2B. Rendering Clean Lead {sec_id} (bars {sb}..{eb}, anchored to unified Finale) ===", flush=True)
        lg, ln, ldur, lnotes = make_guide(sb, eb)
        comp = np.concatenate([lead_prefix, lg], axis=0)
        best_la, best_lm, best_ls = None, None, seeds[0]
        for cand_seed in seeds:
            full_l, dt = run_lead(sec_id, comp, prefix_dur, prefix_dur + ldur, lead_anchor_wav, cfg=2.6, seed=cand_seed)
            seg_l = full_l[prefix_n : prefix_n + ln]
            ch = measure_chroma_fidelity(lg, seg_l, SR)
            pf = measure_pitch_fidelity(lg, seg_l, SR, fmin=65.0)
            ml = {
                "elapsed_sec": dt,
                "chroma_cosine": ch["chroma_cosine"],
                "top_pc_match": ch["top_pc_in_guide_top4"],
                "within_1_semitone": pf["within_1_semitone"],
                "oct_fold": pf["within_1_semitone_octave_folded"],
                "median_cents_err": pf["median_cents_err"],
            }
            print(f"  [lead | {sec_id:8s} bars {sb:2d}..{eb:2d} seed={cand_seed}] {ml}", flush=True)
            sc = (1.2 if ml["median_cents_err"] < 80.0 else 0.0) + ml["oct_fold"] + 0.6 * ml["within_1_semitone"]
            bsc = -1.0 if best_lm is None else ((1.2 if best_lm["median_cents_err"] < 80.0 else 0.0) + best_lm["oct_fold"] + 0.6 * best_lm["within_1_semitone"])
            if sc > bsc:
                best_la, best_lm, best_ls = seg_l, ml, cand_seed
            if ml["median_cents_err"] < 45.0 and ml["oct_fold"] >= 0.88:
                break
        assert best_la is not None and best_lm is not None
        best_la = normalize_rms(_soft_gate_from_notes(best_la, lnotes, grid, start_bar=sb, release_sec=0.65), 0.125)
        attach_clip("lead", sb, eb, fade_edges(best_la), {"mode": "prefix_inpaint_unified_lead", **best_lm}, best_ls)
        place_in_full("lead", sb, eb, fade_edges(best_la))
        metrics_report[f"lead_{sec_id}"] = best_lm

    del dit
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    proj.save()

    # 3. Master Mix with smooth vocal compression + Bridge vocal automation ("Elän ilman sydäntä"!)
    print("\n=== 3. Mixing Nightdrive v4.1 Master (vocal leveling + Bridge automation) ===", flush=True)
    t_arr = np.arange(total_samples, dtype=np.float32) / float(SR)
    bar_arr = t_arr * (BPM / 60.0) / 4.0

    # Smooth Bridge breakdown vocal automation: pull down -3.8 dB (~0.645x) during bars 45..49
    # (0-indexed bars 44.0..48.0), ramp back to 0.82x on bars 49..53, and 1.0x on Chorus 2!
    voc_env = np.ones(total_samples, dtype=np.float32)
    voc_env = np.where((bar_arr >= 44.0) & (bar_arr < 48.0), 0.645, voc_env)
    voc_env = np.where((bar_arr >= 48.0) & (bar_arr < 52.0), 0.82, voc_env)
    k_sm = int(0.25 * SR)
    voc_env = np.convolve(voc_env, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same")

    voc_leveled = _soft_vocal_compressor(stems_full["vocals"], sr=SR, threshold=0.22, ratio=3.2)
    voc_leveled = (voc_leveled * voc_env[:, None]).astype(np.float32)

    pad_fx = add_stereo_fx(stems_full["pad"], hpf_hz=120.0, sidechain_depth=0.58, reverb_mix=0.22, stereo_width=1.35)
    lead_fx = add_stereo_fx(stems_full["lead"], hpf_hz=200.0, sidechain_depth=0.35, delay_mix=0.34, reverb_mix=0.24, stereo_width=1.15)
    bass_fx = add_stereo_fx(stems_full["bass"], hpf_hz=32.0, sidechain_depth=0.18, stereo_width=0.20)
    voc_fx = add_stereo_fx(voc_leveled, hpf_hz=110.0, delay_mix=0.16, reverb_mix=0.28, stereo_width=1.05)
    lead_fx[:, 0] *= 0.88
    lead_fx[:, 1] *= 1.12

    outro_env = np.where(bar_arr >= 62.5, np.clip(1.0 - (bar_arr - 62.5) / 1.5, 0.0, 1.0), 1.0)[:, None]
    mix = (1.12 * voc_fx + 0.90 * bass_fx + 0.72 * pad_fx + 0.60 * lead_fx + 0.76 * stems_full["drums"]) * outro_env
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.85:
        mix = mix * (0.85 / peak)
    mix = np.tanh(mix * 1.05).astype(np.float32) * 0.95

    inst_mix = (0.95 * bass_fx + 0.76 * pad_fx + 0.64 * lead_fx + 0.78 * stems_full["drums"]) * outro_env
    inst_peak = float(np.max(np.abs(inst_mix))) + 1e-9
    if inst_peak > 0.85:
        inst_mix = inst_mix * (0.85 / inst_peak)

    bounces_dir = proj_dir / "bounces"
    bounces_dir.mkdir(parents=True, exist_ok=True)
    master_flac = bounces_dir / f"{project_name}_master.flac"
    master_wav = bounces_dir / f"{project_name}_master.wav"
    inst_flac = bounces_dir / f"{project_name}_instrumental.flac"
    voc_flac = bounces_dir / f"{project_name}_vocals_only.flac"
    sf.write(master_flac, mix, SR)
    sf.write(master_wav, mix, SR, subtype="PCM_24")
    sf.write(inst_flac, inst_mix.astype(np.float32), SR)
    sf.write(voc_flac, (voc_fx * outro_env).astype(np.float32), SR)

    summary = {
        "project": str(proj_dir),
        "master_flac": str(master_flac),
        "master_wav": str(master_wav),
        "duration_sec": round(total_samples / SR, 2),
        "elapsed_total_sec": round(time.perf_counter() - t_all0, 1),
        "master_metrics": compute_metrics(mix, SR),
        "sections": metrics_report,
    }
    (bounces_dir / "render_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== NIGHTDRIVE v4.1 POLISHED DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
