"""Render Nightdrive v4 (4B XL Cohesive Long-Pass + Prefix-Inpaint Anchoring).

Solves the 8-bar synth drift problem discovered in v3/v3.1 by combining:
  1. Long single-pass renders (32-bar = 73.85s halves) for Bass & Pad so every
     section shares identical self-attention, patch, filter, and stereo space.
  2. Prefix-Inpaint continuation (task_type='lego', repainting_start=4.615s)
     connecting Half 1 -> Half 2 seamlessly from lossless Oobleck VAE latents.
  3. Anchoring ALL Lead sections via Prefix-Inpaint from the user's favorite
     end-of-song Lead synth (`v3.1` outro lead), with octave-lock guard.
  4. Reusing v3's best Finnish vocals + upgrading Verse 2a/2b via Prefix-Inpaint
     so the vocal timbre and room stay continuous across Verse 2.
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
    compute_metrics,
    normalize_rms,
    read_audio_file,
    write_audio_file,
)


def _soft_gate_from_notes(
    audio: np.ndarray,
    notes: list[Any],
    grid: BeatGrid,
    start_bar: int,
    release_sec: float = 0.65,
    attack_sec: float = 0.04,
) -> np.ndarray:
    """Soft-gate strictly silent guide regions while preserving release tails."""
    s0_t = grid.bar_to_tick(start_bar)
    g_notes = notes_from_daw_events(notes, grid, offset_tick=s0_t)
    gate = np.zeros(len(audio), dtype=np.float32)
    for gn in g_notes:
        i0 = max(0, int((gn.start_sec - attack_sec) * SR))
        i1 = min(len(audio), int((gn.end_sec + release_sec) * SR))
        gate[i0:i1] = 1.0
    k = max(1, int(0.06 * SR))
    gate = np.convolve(gate, np.ones(k, dtype=np.float32) / float(k), mode="same")
    return (audio * gate[:, None]).astype(np.float32)


def main() -> int:
    from acestep.handler import AceStepHandler  # type: ignore
    from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

    t_all0 = time.perf_counter()
    project_name = "nightdrive_super_v4_xl_cohesive"
    proj_dir = REPO_ROOT / "projects" / f"{project_name}.daw"
    if proj_dir.exists():
        shutil.rmtree(proj_dir)

    v3_1_dir = REPO_ROOT / "projects" / "nightdrive_super_v3_1_xl_anchored.daw"
    ab_dir = REPO_ROOT / "projects" / "anchoring_ab_test"
    drums_wav = REPO_ROOT / "projects" / "nightdrive_refs" / "nightdrive_drums_148s.wav"

    src_proj = Project.open(v3_1_dir)
    lora_dir = str((REPO_ROOT / "loras" / "stage2_xl_super").resolve())
    acestep_root = str(REPO_ROOT / ".venvs" / "repos" / "ACE-Step-1.5")

    proj = Project.init(proj_dir, name="Nightdrive (v4 XL Cohesive)", bpm=BPM, key="Am")
    grid = BeatGrid(proj.data.grid, ppq=PPQ, sample_rate=SR)
    proj.set_sections([Section(name=sname, start_bar=sb, end_bar=eb) for _sid, sname, sb, eb, _c in SECTION_DEFS])
    proj.edit_chords(
        1,
        TOTAL_BARS + 1,
        [ChordEvent(tick=_bar_beat_tick(b_i, 0.0), symbol=CHORD_NAME[c]) for b_i, c in enumerate(BAR_CHORDS, start=1)],
    )

    track_specs = [
        ("vocals", "Finnish Vocals", "lead_vocal", 1.5, 0.0,
         "solo expressive female synthwave pop singing voice in finnish, clear intimate emotional dry studio acapella vocals only, no instruments"),
        ("bass", "Nightdrive Deep Bass (Long-Pass)", "bass", -0.8, 0.0,
         "solo deep warm analog synth bass, punchy dark synthwave rubber pluck octave bassline, clean studio recording, single instrument only"),
        ("pad", "Nightdrive Dark Pad (Long-Pass)", "keys", -4.5, 0.0,
         "solo lush warm dark analog synthesizer pad chords, wide chorused synthwave texture, clean studio recording, single instrument only"),
        ("lead", "Nightdrive Synth Lead (Outro-Anchored)", "other", -3.8, 0.12,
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
    tmpdir = Path(tempfile.mkdtemp(prefix="daw-nightdrive-v4-"))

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

    def load_src_take(take_id: str) -> np.ndarray:
        tk = src_proj.data.takes[take_id]
        arr, _ = src_proj.store.get_audio(tk.artifact_sha256, ext=tk.artifact_ext)
        return arr.astype(np.float32)

    def make_guide(track_id: str, start_bar: int, end_bar: int) -> tuple[np.ndarray, int, float]:
        s0 = grid.bar_to_tick(start_bar)
        s1 = grid.bar_to_tick(end_bar)
        n_samp = grid.bar_range_duration_samples(start_bar, end_bar)
        dur = float(n_samp) / float(SR)
        sec_notes = [n for n in parts[track_id] if (n.start_tick + n.duration_ticks) > s0 and n.start_tick < s1]
        g_notes = notes_from_daw_events(sec_notes, grid, offset_tick=s0)
        g_arr = render_notes_to_guide(g_notes, dur, sample_rate=SR)
        return g_arr, n_samp, dur

    def fade_edges(arr: np.ndarray, ms: float = 14.0) -> np.ndarray:
        out = arr.copy()
        fn = min(int(ms * 0.001 * SR), len(out) // 4)
        if fn > 1:
            r = np.linspace(0.0, 1.0, fn, dtype=np.float32)[:, None]
            out[:fn] *= r
            out[-fn:] *= r[::-1]
        return out

    # Load 4B XL + LoRA on Intel Arc XPU
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    print(f"[{project_name}] Initializing acestep-v15-xl-base + {lora_dir} (shift=3.0) on {device}...", flush=True)
    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=acestep_root,
        config_path="acestep-v15-xl-base",
        device=device,
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"Init failed: {msg}")
    print(f"[{project_name}] {dit.load_lora(lora_dir)}", flush=True)

    def run_gen(
        tag: str,
        src_arr: np.ndarray,
        rep_start: float,
        rep_end: float,
        *,
        caption: str,
        ref_wav: Path | None,
        lyrics: str = "[Instrumental]",
        vocal_language: str = "unknown",
        lora_scale: float = 1.0,
        cfg_scale: float = 2.5,
        steps: int = 40,
        seed: int = 42,
    ) -> tuple[np.ndarray, float]:
        dur = float(len(src_arr)) / float(SR)
        src_wav = tmpdir / f"src_{tag}_{seed}.wav"
        write_audio_file(src_wav, src_arr, SR)
        if hasattr(dit, "set_lora_scale"):
            dit.set_lora_scale(float(lora_scale))
        instrumental = vocal_language == "unknown" or lyrics.strip() in ("", "[Instrumental]")
        t0 = time.perf_counter()
        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(src_wav),
            reference_audio=str(ref_wav) if ref_wav else None,
            repainting_start=rep_start,
            repainting_end=rep_end,
            caption=caption,
            lyrics=lyrics,
            instrumental=instrumental,
            vocal_language=vocal_language,
            bpm=int(round(BPM)),
            keyscale="A minor",
            timesignature="4",
            duration=dur,
            inference_steps=steps,
            guidance_scale=cfg_scale,
            use_adg=True,
            shift=3.0,
            seed=seed,
            thinking=False,
        )
        gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav")
        res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(tmpdir / "gen"))
        if not res.success or not res.audios:
            raise RuntimeError(f"Generation failed for {tag}: {res.error or res.status_message}")
        arr, _ = read_audio_file(Path(res.audios[0]["path"]), target_sr=SR)
        if len(arr) < len(src_arr):
            arr = np.pad(arr, ((0, len(src_arr) - len(arr)), (0, 0)))
        else:
            arr = arr[: len(src_arr)]
        dt = round(time.perf_counter() - t0, 1)
        return arr, dt

    prefix_2bars_n = grid.bar_range_duration_samples(1, 3)  # exact 2 bars = 4.615s
    prefix_2bars_dur = float(prefix_2bars_n) / float(SR)

    # ══════════════════════════════════════════════════════════════════════════
    # 1. BASS: 2 x 32-bar LONG PASSES connected seamlessly via 2-bar Prefix-Inpaint!
    # ══════════════════════════════════════════════════════════════════════════
    print("\n=== 1. Nightdrive Deep Bass (32-bar Half 1 + Prefix-Inpainted 32-bar Half 2) ===", flush=True)
    bass_cap = proj.data.get_track("bass").identity.prompt or ""
    bass_h1_guide, bass_h1_n, bass_h1_dur = make_guide("bass", 1, 33)
    cached_bass_h1 = ab_dir / "01_bass_32bars_singlepass.flac"
    if cached_bass_h1.is_file():
        print(f"  [bass_half1] Reusing approved 32-bar deep bass from {cached_bass_h1.name}", flush=True)
        bass_h1, _ = read_audio_file(cached_bass_h1, target_sr=SR)
        bass_h1 = bass_h1[:bass_h1_n] if len(bass_h1) >= bass_h1_n else np.pad(bass_h1, ((0, bass_h1_n - len(bass_h1)), (0, 0)))
    else:
        bass_init_ref = tmpdir / "bass_init_ref.wav"
        sf.write(bass_init_ref, load_src_take("take-bass-01-05")[: 8 * SR], SR, subtype="PCM_24")
        bass_h1, dt = run_gen("bass_h1", bass_h1_guide, 0.0, bass_h1_dur, caption=bass_cap, ref_wav=bass_init_ref, cfg_scale=2.5, steps=40, seed=301)
        print(f"  [bass_half1] rendered in {dt}s", flush=True)
    bass_h1 = normalize_rms(bass_h1, 0.19)
    ch1 = measure_chroma_fidelity(bass_h1_guide, bass_h1, SR)
    pf1 = measure_pitch_fidelity(bass_h1_guide, bass_h1, SR, fmin=35.0)
    metrics_report["bass_half1_bars_1_33"] = {
        "chroma_cosine": ch1["chroma_cosine"],
        "within_1_semitone": pf1["within_1_semitone"],
        "oct_fold": pf1["within_1_semitone_octave_folded"],
        "median_cents_err": pf1["median_cents_err"],
    }
    print(f"  [bass_half1 1..33] {metrics_report['bass_half1_bars_1_33']}", flush=True)

    bass_ref_wav = tmpdir / "bass_h1_anchor.wav"
    sf.write(bass_ref_wav, bass_h1[: 8 * SR], SR, subtype="PCM_24")
    b_sha, _ = proj.store.put_audio(bass_h1[: 8 * SR], SR, ext="flac")
    proj.data.get_track("bass").identity = TrackIdentity(type="audio_anchor", artifact_sha256=b_sha, anchor_range_bars=(1, 5), prompt=bass_cap)

    # Half 2: bars 33..65 (32 bars) preceded by REAL bars 31..33 from Half 1!
    bass_h2_guide, bass_h2_n, bass_h2_dur = make_guide("bass", 33, 65)
    bass_prefix_31_33 = bass_h1[-prefix_2bars_n:]
    bass_h2_composite = np.concatenate([bass_prefix_31_33, bass_h2_guide], axis=0)
    best_bh2, best_bh2_m, best_bh2_seed = None, None, 333
    for cand_seed in (333, 362):
        raw_h2_full, dt = run_gen(
            "bass_h2",
            bass_h2_composite,
            prefix_2bars_dur,
            prefix_2bars_dur + bass_h2_dur,
            caption=bass_cap,
            ref_wav=bass_ref_wav,
            cfg_scale=2.5,
            steps=40,
            seed=cand_seed,
        )
        raw_h2 = raw_h2_full[prefix_2bars_n : prefix_2bars_n + bass_h2_n]
        ch2 = measure_chroma_fidelity(bass_h2_guide, raw_h2, SR)
        pf2 = measure_pitch_fidelity(bass_h2_guide, raw_h2, SR, fmin=35.0)
        m2 = {
            "elapsed_sec": dt,
            "chroma_cosine": ch2["chroma_cosine"],
            "within_1_semitone": pf2["within_1_semitone"],
            "oct_fold": pf2["within_1_semitone_octave_folded"],
            "median_cents_err": pf2["median_cents_err"],
        }
        print(f"  [bass_half2 33..65 seed={cand_seed}] {m2}", flush=True)
        score = (1.0 if m2["median_cents_err"] < 120.0 else 0.0) + m2["within_1_semitone"]
        best_score = -1.0 if best_bh2_m is None else ((1.0 if best_bh2_m["median_cents_err"] < 120.0 else 0.0) + best_bh2_m["within_1_semitone"])
        if score > best_score:
            best_bh2, best_bh2_m, best_bh2_seed = raw_h2, m2, cand_seed
        if m2["median_cents_err"] < 60.0 and m2["within_1_semitone"] >= 0.72:
            break

    assert best_bh2 is not None and best_bh2_m is not None
    # Soft-gate silent Bridge bars 45..49 cleanly
    s0_h2_tick = grid.bar_to_tick(33)
    s1_h2_tick = grid.bar_to_tick(65)
    h2_bass_notes = [n for n in parts["bass"] if (n.start_tick + n.duration_ticks) > s0_h2_tick and n.start_tick < s1_h2_tick]
    best_bh2 = _soft_gate_from_notes(best_bh2, h2_bass_notes, grid, start_bar=33, release_sec=0.45)
    best_bh2 = normalize_rms(best_bh2, 0.19)
    metrics_report["bass_half2_bars_33_65"] = best_bh2_m

    attach_clip("bass", 1, 33, fade_edges(bass_h1), {"mode": "long_pass_32bars", **metrics_report["bass_half1_bars_1_33"]}, 301)
    attach_clip("bass", 33, 65, fade_edges(best_bh2), {"mode": "prefix_inpaint_32bars", **best_bh2_m}, best_bh2_seed)
    place_in_full("bass", 1, 33, fade_edges(bass_h1))
    place_in_full("bass", 33, 65, fade_edges(best_bh2))

    # ══════════════════════════════════════════════════════════════════════════
    # 2. PAD: 2 x 32-bar LONG PASSES connected seamlessly via 2-bar Prefix-Inpaint!
    # ══════════════════════════════════════════════════════════════════════════
    print("\n=== 2. Nightdrive Dark Pad (32-bar Half 1 + Prefix-Inpainted 32-bar Half 2) ===", flush=True)
    pad_cap = proj.data.get_track("pad").identity.prompt or ""
    pad_init_ref = tmpdir / "pad_init_ref.wav"
    sf.write(pad_init_ref, load_src_take("take-pad-01-05")[: 8 * SR], SR, subtype="PCM_24")

    pad_h1_guide, pad_h1_n, pad_h1_dur = make_guide("pad", 1, 33)
    pad_h1, dt_p1 = run_gen("pad_h1", pad_h1_guide, 0.0, pad_h1_dur, caption=pad_cap, ref_wav=pad_init_ref, cfg_scale=2.5, steps=40, seed=401)
    pad_h1 = normalize_rms(pad_h1, 0.14)
    ch_p1 = measure_chroma_fidelity(pad_h1_guide, pad_h1, SR)
    metrics_report["pad_half1_bars_1_33"] = {"elapsed_sec": dt_p1, "chroma_cosine": ch_p1["chroma_cosine"], "top_pc_match": ch_p1["top_pc_in_guide_top4"]}
    print(f"  [pad_half1 1..33] {metrics_report['pad_half1_bars_1_33']}", flush=True)

    pad_ref_wav = tmpdir / "pad_h1_anchor.wav"
    sf.write(pad_ref_wav, pad_h1[: 8 * SR], SR, subtype="PCM_24")
    p_sha, _ = proj.store.put_audio(pad_h1[: 8 * SR], SR, ext="flac")
    proj.data.get_track("pad").identity = TrackIdentity(type="audio_anchor", artifact_sha256=p_sha, anchor_range_bars=(1, 5), prompt=pad_cap)

    pad_h2_guide, pad_h2_n, pad_h2_dur = make_guide("pad", 33, 65)
    pad_h2_composite = np.concatenate([pad_h1[-prefix_2bars_n:], pad_h2_guide], axis=0)
    pad_h2_full, dt_p2 = run_gen(
        "pad_h2",
        pad_h2_composite,
        prefix_2bars_dur,
        prefix_2bars_dur + pad_h2_dur,
        caption=pad_cap,
        ref_wav=pad_ref_wav,
        cfg_scale=2.5,
        steps=40,
        seed=433,
    )
    pad_h2 = normalize_rms(pad_h2_full[prefix_2bars_n : prefix_2bars_n + pad_h2_n], 0.14)
    ch_p2 = measure_chroma_fidelity(pad_h2_guide, pad_h2, SR)
    metrics_report["pad_half2_bars_33_65"] = {"elapsed_sec": dt_p2, "chroma_cosine": ch_p2["chroma_cosine"], "top_pc_match": ch_p2["top_pc_in_guide_top4"]}
    print(f"  [pad_half2 33..65] {metrics_report['pad_half2_bars_33_65']}", flush=True)

    attach_clip("pad", 1, 33, fade_edges(pad_h1), {"mode": "long_pass_32bars", **metrics_report["pad_half1_bars_1_33"]}, 401)
    attach_clip("pad", 33, 65, fade_edges(pad_h2), {"mode": "prefix_inpaint_32bars", **metrics_report["pad_half2_bars_33_65"]}, 433)
    place_in_full("pad", 1, 33, fade_edges(pad_h1))
    place_in_full("pad", 33, 65, fade_edges(pad_h2))

    # ══════════════════════════════════════════════════════════════════════════
    # 3. LEAD: Anchored via Prefix-Inpaint directly from user's favorite v3.1 Outro Lead!
    # ══════════════════════════════════════════════════════════════════════════
    print("\n=== 3. Nightdrive Synth Lead (Anchored on favorite v3.1 Outro Lead!) ===", flush=True)
    lead_cap = proj.data.get_track("lead").identity.prompt or ""
    lead_outro_fav = load_src_take("take-lead-61-65")  # 9.23s favorite end-of-song lead synth!
    lead_ref_wav = tmpdir / "lead_outro_fav.wav"
    sf.write(lead_ref_wav, lead_outro_fav[: 8 * SR], SR, subtype="PCM_24")
    l_sha, _ = proj.store.put_audio(lead_outro_fav[: 8 * SR], SR, ext="flac")
    proj.data.get_track("lead").identity = TrackIdentity(type="audio_anchor", artifact_sha256=l_sha, anchor_range_bars=(61, 65), prompt=lead_cap)

    lead_prefix = lead_outro_fav[:prefix_2bars_n]
    for sec_id, sb, eb, base_seed in [("intro", 1, 5, 601), ("chorus1", 21, 29, 621), ("chorus2", 53, 61, 653)]:
        lg, ln, ldur = make_guide("lead", sb, eb)
        comp = np.concatenate([lead_prefix, lg], axis=0)
        best_la, best_lm, best_ls = None, None, base_seed
        for attempt in range(2):
            seed = base_seed + attempt * 31
            full_l, dt_l = run_gen(
                f"lead_{sec_id}",
                comp,
                prefix_2bars_dur,
                prefix_2bars_dur + ldur,
                caption=lead_cap,
                ref_wav=lead_ref_wav,
                cfg_scale=2.6,
                steps=40,
                seed=seed,
            )
            seg_l = full_l[prefix_2bars_n : prefix_2bars_n + ln]
            ch_l = measure_chroma_fidelity(lg, seg_l, SR)
            pf_l = measure_pitch_fidelity(lg, seg_l, SR, fmin=65.0)
            ml = {
                "elapsed_sec": dt_l,
                "chroma_cosine": ch_l["chroma_cosine"],
                "top_pc_match": ch_l["top_pc_in_guide_top4"],
                "within_1_semitone": pf_l["within_1_semitone"],
                "oct_fold": pf_l["within_1_semitone_octave_folded"],
                "median_cents_err": pf_l["median_cents_err"],
            }
            print(f"  [lead | {sec_id:8s} bars {sb:2d}..{eb:2d} seed={seed}] {ml}", flush=True)
            sc = (1.0 if ml["median_cents_err"] < 150.0 else 0.0) + ml["oct_fold"] + 0.5 * ml["within_1_semitone"]
            bsc = -1.0 if best_lm is None else ((1.0 if best_lm["median_cents_err"] < 150.0 else 0.0) + best_lm["oct_fold"] + 0.5 * best_lm["within_1_semitone"])
            if sc > bsc:
                best_la, best_lm, best_ls = seg_l, ml, seed
            if ml["median_cents_err"] < 120.0 and ml["oct_fold"] >= 0.85:
                break
        assert best_la is not None and best_lm is not None
        s0_t = grid.bar_to_tick(sb)
        s1_t = grid.bar_to_tick(eb)
        sec_n = [n for n in parts["lead"] if (n.start_tick + n.duration_ticks) > s0_t and n.start_tick < s1_t]
        best_la = normalize_rms(_soft_gate_from_notes(best_la, sec_n, grid, start_bar=sb, release_sec=0.65), 0.13)
        attach_clip("lead", sb, eb, fade_edges(best_la), {"mode": "prefix_inpaint_outro_anchor", **best_lm}, best_ls)
        place_in_full("lead", sb, eb, fade_edges(best_la))
        metrics_report[f"lead_{sec_id}"] = best_lm

    # Keep user's favorite outro lead verbatim!
    outro_n = grid.bar_range_duration_samples(61, 65)
    lead_outro_clean = normalize_rms(lead_outro_fav[:outro_n], 0.13)
    attach_clip("lead", 61, 65, fade_edges(lead_outro_clean), {"mode": "verbatim_v3_1_favorite"}, 661)
    place_in_full("lead", 61, 65, fade_edges(lead_outro_clean))
    metrics_report["lead_outro"] = {"mode": "verbatim_v3_1_favorite"}

    # ══════════════════════════════════════════════════════════════════════════
    # 4. VOCALS: Keep v3 best takes + upgrade Verse 2a/2b via Prefix-Inpaint!
    # ══════════════════════════════════════════════════════════════════════════
    print("\n=== 4. Finnish Vocals (v3 best takes + Prefix-Inpaint Verse 2a/2b) ===", flush=True)
    voc_cap = proj.data.get_track("vocals").identity.prompt or ""
    voc_c1_real = load_src_take("take-vocals-21-29")
    voc_ref_wav = tmpdir / "voc_c1_anchor.wav"
    sf.write(voc_ref_wav, voc_c1_real[: 8 * SR], SR, subtype="PCM_24")
    v_sha, _ = proj.store.put_audio(voc_c1_real[: 8 * SR], SR, ext="flac")
    proj.data.get_track("vocals").identity = TrackIdentity(type="audio_anchor", artifact_sha256=v_sha, anchor_range_bars=(21, 25), prompt=voc_cap)

    src_rep = json.loads((v3_1_dir / "bounces" / "render_report.json").read_text(encoding="utf-8"))
    for sec_id, sb, eb, take_id in [
        ("verse1a", 5, 13, "take-vocals-05-13"),
        ("verse1b", 13, 21, "take-vocals-13-21"),
        ("chorus1", 21, 29, "take-vocals-21-29"),
        ("bridge", 45, 53, "take-vocals-45-53"),
        ("chorus2", 53, 61, "take-vocals-53-61"),
    ]:
        va = load_src_take(take_id)
        attach_clip("vocals", sb, eb, va, {"source": "v3_xl_reused"}, 0)
        place_in_full("vocals", sb, eb, va)
        if f"vocals_{sec_id}" in src_rep.get("sections", {}):
            metrics_report[f"vocals_{sec_id}"] = src_rep["sections"][f"vocals_{sec_id}"]

    # Verse 2a: reuse the improved 89.1% Prefix-Inpaint take from A/B test (or re-render)
    v2a_guide, v2a_n, v2a_dur = make_guide("vocals", 29, 37)
    cached_v2a = ab_dir / "04b_vocals_prefix_inpaint_verse2a_only.flac"
    if cached_v2a.is_file():
        v2a_aud, _ = read_audio_file(cached_v2a, target_sr=SR)
        v2a_aud = normalize_rms(v2a_aud[:v2a_n], 0.16)
        ch_v2a = measure_chroma_fidelity(v2a_guide, v2a_aud, SR)
        pf_v2a = measure_pitch_fidelity(v2a_guide, v2a_aud, SR, fmin=65.0)
        m_v2a = {"mode": "prefix_inpaint_reused", "chroma_cosine": ch_v2a["chroma_cosine"], "within_1_semitone": pf_v2a["within_1_semitone"], "median_cents_err": pf_v2a["median_cents_err"]}
    else:
        comp_v2a = np.concatenate([voc_c1_real[:prefix_2bars_n], v2a_guide], axis=0)
        comb_lyr = "[Chorus]\nAutonominen ja elinvoimainen\n\n" + VOCAL_LYRICS_BY_SECTION["verse2a"]
        full_v2a, dt_v2a = run_gen("voc_v2a", comp_v2a, prefix_2bars_dur, prefix_2bars_dur + v2a_dur, caption=voc_cap, ref_wav=voc_ref_wav, lyrics=comb_lyr, vocal_language="fi", lora_scale=0.85, cfg_scale=2.6, steps=44, seed=829)
        v2a_aud = normalize_rms(full_v2a[prefix_2bars_n : prefix_2bars_n + v2a_n], 0.16)
        pf_v2a = measure_pitch_fidelity(v2a_guide, v2a_aud, SR, fmin=65.0)
        m_v2a = {"elapsed_sec": dt_v2a, "within_1_semitone": pf_v2a["within_1_semitone"], "median_cents_err": pf_v2a["median_cents_err"]}
    print(f"  [vocals | verse2a  bars 29..37] {m_v2a}", flush=True)
    attach_clip("vocals", 29, 37, fade_edges(v2a_aud), m_v2a, 829)
    place_in_full("vocals", 29, 37, fade_edges(v2a_aud))
    metrics_report["vocals_verse2a"] = m_v2a

    # Verse 2b: Prefix-Inpaint continuing seamlessly from the last 2 bars of Verse 2a!
    v2b_guide, v2b_n, v2b_dur = make_guide("vocals", 37, 45)
    comp_v2b = np.concatenate([v2a_aud[-prefix_2bars_n:], v2b_guide], axis=0)
    comb_lyr_2b = "[Verse 2]\nvaikka sisälläni kulkee vain kylmä sähkö\n\n" + VOCAL_LYRICS_BY_SECTION["verse2b"]
    full_v2b, dt_v2b = run_gen(
        "voc_v2b",
        comp_v2b,
        prefix_2bars_dur,
        prefix_2bars_dur + v2b_dur,
        caption=voc_cap,
        ref_wav=voc_ref_wav,
        lyrics=comb_lyr_2b,
        vocal_language="fi",
        lora_scale=0.85,
        cfg_scale=2.6,
        steps=44,
        seed=837,
    )
    v2b_aud = normalize_rms(full_v2b[prefix_2bars_n : prefix_2bars_n + v2b_n], 0.16)
    ch_v2b = measure_chroma_fidelity(v2b_guide, v2b_aud, SR)
    pf_v2b = measure_pitch_fidelity(v2b_guide, v2b_aud, SR, fmin=65.0)
    m_v2b = {
        "elapsed_sec": dt_v2b,
        "mode": "prefix_inpaint_from_verse2a",
        "chroma_cosine": ch_v2b["chroma_cosine"],
        "within_1_semitone": pf_v2b["within_1_semitone"],
        "oct_fold": pf_v2b["within_1_semitone_octave_folded"],
        "median_cents_err": pf_v2b["median_cents_err"],
    }
    print(f"  [vocals | verse2b  bars 37..45] {m_v2b}", flush=True)
    attach_clip("vocals", 37, 45, fade_edges(v2b_aud), m_v2b, 837)
    place_in_full("vocals", 37, 45, fade_edges(v2b_aud))
    metrics_report["vocals_verse2b"] = m_v2b

    del dit
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.empty_cache()

    # ══════════════════════════════════════════════════════════════════════════
    # 5. DRUMS & MASTER MIX
    # ══════════════════════════════════════════════════════════════════════════
    print("\n=== 5. Loading Exact nightdrive.ges Drums & Mixing Master ===", flush=True)
    drums_raw, _ = read_audio_file(drums_wav, target_sr=SR)
    drums_full = drums_raw[:total_samples].copy() if len(drums_raw) >= total_samples else np.pad(drums_raw, ((0, total_samples - len(drums_raw)), (0, 0)))
    t_arr = np.arange(total_samples, dtype=np.float32) / float(SR)
    bar_arr = t_arr * (BPM / 60.0) / 4.0
    drum_env = np.where((bar_arr >= 44.0) & (bar_arr < 48.0), 0.25, 1.0).astype(np.float32)
    k_sm = int(0.08 * SR)
    drum_env = np.convolve(drum_env, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same")
    drums_full = (drums_full * drum_env[:, None]).astype(np.float32)
    attach_clip("drums", 1, TOTAL_BARS + 1, drums_full, {"source": "gestate nightdrive.ges exact drums"}, 7)
    stems_full["drums"] = drums_full
    proj.save()

    pad_fx = add_stereo_fx(stems_full["pad"], hpf_hz=120.0, sidechain_depth=0.58, reverb_mix=0.22, stereo_width=1.35)
    lead_fx = add_stereo_fx(stems_full["lead"], hpf_hz=200.0, sidechain_depth=0.35, delay_mix=0.36, reverb_mix=0.24, stereo_width=1.15)
    bass_fx = add_stereo_fx(stems_full["bass"], hpf_hz=32.0, sidechain_depth=0.18, stereo_width=0.20)
    voc_fx = add_stereo_fx(stems_full["vocals"], hpf_hz=110.0, delay_mix=0.16, reverb_mix=0.28, stereo_width=1.05)
    lead_fx[:, 0] *= 0.88
    lead_fx[:, 1] *= 1.12

    outro_env = np.where(bar_arr >= 62.5, np.clip(1.0 - (bar_arr - 62.5) / 1.5, 0.0, 1.0), 1.0)[:, None]
    mix = (1.15 * voc_fx + 0.90 * bass_fx + 0.72 * pad_fx + 0.65 * lead_fx + 0.76 * drums_full) * outro_env
    peak = float(np.max(np.abs(mix))) + 1e-9
    if peak > 0.85:
        mix = mix * (0.85 / peak)
    mix = np.tanh(mix * 1.05).astype(np.float32) * 0.95

    inst_mix = (0.95 * bass_fx + 0.76 * pad_fx + 0.68 * lead_fx + 0.78 * drums_full) * outro_env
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
    print("\n=== NIGHTDRIVE v4 COHESIVE DONE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
