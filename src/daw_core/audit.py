"""Automated audio & graph acceptance audit helpers for local edits and Phase 1 verification."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from .audio import ensure_stereo_f32
from .project import Project


def audio_sha256(audio: np.ndarray) -> str:
    """Bit-exact SHA-256 of canonical stereo float32 PCM bytes."""
    arr = np.ascontiguousarray(ensure_stereo_f32(audio), dtype="<f4")
    return hashlib.sha256(arr.tobytes()).hexdigest()


def snapshot_bar_hashes(
    project: Project,
    track_ids: list[str],
    bar_ranges: list[tuple[int, int]],
) -> dict[str, dict[str, str]]:
    """Capture bit-exact audio SHA-256 digests per track and bar range."""
    snap: dict[str, dict[str, str]] = {}
    for tid in track_ids:
        track = project.data.get_track(tid)
        snap[tid] = {}
        for b0, b1 in bar_ranges:
            arr = project.assemble_track_audio(track, b0, b1)
            snap[tid][f"{b0}..{b1}"] = audio_sha256(arr)
    return snap


def measure_seam_click(audio: np.ndarray, boundary_sample: int, *, radius: int = 256) -> dict[str, Any]:
    """Check for hard click/step discontinuities across `boundary_sample`."""
    arr = ensure_stereo_f32(audio)
    n = len(arr)
    if boundary_sample <= 1 or boundary_sample >= n - 1:
        return {"boundary_sample": boundary_sample, "seam_jump": 0.0, "baseline_jump": 0.0, "clean": True}

    seam_jump = float(np.max(np.abs(arr[boundary_sample] - arr[boundary_sample - 1])))
    lo = max(1, boundary_sample - radius)
    hi = min(n, boundary_sample + radius)
    left_diffs = np.abs(np.diff(arr[lo:boundary_sample], axis=0))
    right_diffs = np.abs(np.diff(arr[boundary_sample:hi], axis=0))
    surround = np.concatenate([left_diffs.reshape(-1), right_diffs.reshape(-1)])
    baseline_jump = float(np.percentile(surround, 99)) if len(surround) else 0.0
    # Clean if step jump is small in absolute terms or consistent with surrounding signal slew
    clean = seam_jump < 0.15 or seam_jump <= max(0.05, 4.0 * baseline_jump)
    return {
        "boundary_sample": int(boundary_sample),
        "seam_jump": round(seam_jump, 6),
        "baseline_jump": round(baseline_jump, 6),
        "clean": bool(clean),
    }


def _cepstral_envelope(audio: np.ndarray, n_fft: int = 2048, hop: int = 512, order: int = 36) -> np.ndarray:
    mono = np.mean(ensure_stereo_f32(audio), axis=1)
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    win = np.hanning(n_fft).astype(np.float32)
    n_frames = 1 + (len(mono) - n_fft) // hop
    acc = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for i in range(n_frames):
        seg = mono[i * hop : i * hop + n_fft]
        if float(np.sqrt(np.mean(seg * seg))) < 1e-4:
            continue
        acc += np.log(np.abs(np.fft.rfft(seg * win)) + 1e-6)
        count += 1
    if count == 0:
        return np.zeros(n_fft // 2 + 1, dtype=np.float32)
    mean_log = acc / float(count)
    cep = np.fft.irfft(mean_log, n=n_fft)
    lifter = np.zeros(n_fft, dtype=np.float64)
    lifter[0] = 1.0
    lifter[1:order] = 1.0
    lifter[n_fft - order + 1 :] = 1.0
    return np.fft.rfft(cep * lifter, n=n_fft).real.astype(np.float32)


def measure_timbre_continuity(segment: np.ndarray, anchor: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Quantify spectral-envelope similarity between an edited vocal/instrument segment and its anchor."""
    seg = ensure_stereo_f32(segment)
    anc = ensure_stereo_f32(anchor)
    env_seg = _cepstral_envelope(seg)
    env_anc = _cepstral_envelope(anc)

    # Zero-mean cosine similarity of smooth log-spectral envelopes
    a = env_seg - float(np.mean(env_seg))
    b = env_anc - float(np.mean(env_anc))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0

    def _centroid(arr: np.ndarray) -> float:
        m = np.mean(arr, axis=1)
        if len(m) == 0:
            return 0.0
        mag = np.abs(np.fft.rfft(m * np.hanning(len(m))))
        freqs = np.fft.rfftfreq(len(m), d=1.0 / float(sample_rate))
        tot = float(np.sum(mag))
        return float(np.sum(freqs * mag) / tot) if tot > 1e-12 else 0.0

    seg_c = _centroid(seg)
    anc_c = _centroid(anc)
    return {
        "envelope_cosine": round(cosine, 4),
        "segment_centroid_hz": round(seg_c, 1),
        "anchor_centroid_hz": round(anc_c, 1),
        "continuous": bool(cosine >= 0.5),
    }


def audit_phase1_edits(
    project: Project,
    *,
    before_hashes: dict[str, dict[str, str]],
    seed_track_id: str,
    seed_bars: tuple[int, int],
    total_bars_range: tuple[int, int],
    edit_bars: tuple[int, int],
    edited_track_ids: list[str],
    timbre_track_id: str | None = None,
) -> dict[str, Any]:
    """Run automated Phase 1 acceptance checks (collateral damage, grid lock, seams, timbre continuity)."""
    start_bar, end_bar = total_bars_range
    eb0, eb1 = edit_bars
    untouched_ranges: list[tuple[int, int]] = []
    if eb0 > start_bar:
        untouched_ranges.append((start_bar, eb0))
    if eb1 < end_bar:
        untouched_ranges.append((eb1, end_bar))

    # 1. Zero collateral damage
    collateral_failures: list[str] = []
    seed_before = before_hashes.get(seed_track_id, {}).get(f"{seed_bars[0]}..{seed_bars[1]}")
    seed_after = audio_sha256(project.assemble_track_audio(project.data.get_track(seed_track_id), seed_bars[0], seed_bars[1]))
    if seed_before != seed_after:
        collateral_failures.append(f"Pinned seed {seed_track_id}[{seed_bars[0]}..{seed_bars[1]}) changed")

    edited_set = set(edited_track_ids)
    for tid, ranges_map in before_hashes.items():
        if tid == seed_track_id:
            continue
        track = project.data.get_track(tid)
        if tid not in edited_set:
            key = f"{start_bar}..{end_bar}"
            if key in ranges_map:
                after_h = audio_sha256(project.assemble_track_audio(track, start_bar, end_bar))
                if after_h != ranges_map[key]:
                    collateral_failures.append(f"Untouched track {tid}[{key}) changed")
        else:
            for r0, r1 in untouched_ranges:
                key = f"{r0}..{r1}"
                if key in ranges_map:
                    after_h = audio_sha256(project.assemble_track_audio(track, r0, r1))
                    if after_h != ranges_map[key]:
                        collateral_failures.append(f"Untouched region {tid}[{key}) changed")
            edit_key = f"{eb0}..{eb1}"
            if edit_key in ranges_map:
                after_edit = audio_sha256(project.assemble_track_audio(track, eb0, eb1))
                if after_edit == ranges_map[edit_key]:
                    collateral_failures.append(f"Edited region {tid}[{edit_key}) did not change")

    # 2. Grid lock (exact sample counts on every track & edit boundary)
    expected_total = project.beat_grid.bar_range_duration_samples(start_bar, end_bar)
    grid_failures: list[str] = []
    for t in project.data.tracks:
        if t.mix.mute:
            continue
        assembled = project.assemble_track_audio(t, start_bar, end_bar)
        if len(assembled) != expected_total:
            grid_failures.append(f"Track {t.id} length {len(assembled)} != {expected_total}")

    # 3. Clean seams at bar eb0 and eb1 on edited tracks
    s_total0, _ = project.beat_grid.bar_range_to_samples(start_bar, end_bar)
    s_eb0, s_eb1 = project.beat_grid.bar_range_to_samples(eb0, eb1)
    seams: dict[str, dict[str, Any]] = {}
    seams_clean = True
    for tid in edited_track_ids:
        track = project.data.get_track(tid)
        full = project.assemble_track_audio(track, start_bar, end_bar)
        seam_in = measure_seam_click(full, s_eb0 - s_total0)
        seam_out = measure_seam_click(full, s_eb1 - s_total0)
        seams[tid] = {"in": seam_in, "out": seam_out}
        if not (seam_in["clean"] and seam_out["clean"]):
            seams_clean = False

    # 4. Identity continuity on timbre-locked edited track
    timbre_report: dict[str, Any] | None = None
    timbre_ok = True
    if timbre_track_id is not None:
        t_track = project.data.get_track(timbre_track_id)
        if t_track.identity.artifact_sha256:
            ext = "flac" if project.store.path_for(t_track.identity.artifact_sha256, "flac").is_file() else "wav"
            anchor_audio, _ = project.store.get_audio(t_track.identity.artifact_sha256, ext)
            edited_seg = project.assemble_track_audio(t_track, eb0, eb1)
            timbre_report = measure_timbre_continuity(edited_seg, anchor_audio, project.data.sample_rate)
            timbre_ok = bool(timbre_report["continuous"])
        else:
            timbre_ok = False
            timbre_report = {"error": f"Track {timbre_track_id!r} missing identity.artifact_sha256"}

    all_passed = (len(collateral_failures) == 0) and (len(grid_failures) == 0) and seams_clean and timbre_ok
    return {
        "all_passed": all_passed,
        "checks": {
            "zero_collateral_damage": {"passed": len(collateral_failures) == 0, "failures": collateral_failures},
            "grid_lock": {"passed": len(grid_failures) == 0, "expected_samples": expected_total, "failures": grid_failures},
            "clean_seams": {"passed": seams_clean, "details": seams},
            "identity_continuity": {"passed": timbre_ok, "details": timbre_report},
        },
    }
