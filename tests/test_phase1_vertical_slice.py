"""Automated Phase 1 '4-Bar Lick' 16-bar vertical slice acceptance tests (CPU)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

from daw_core.audit import measure_seam_click
from daw_core.store import ArtifactStore


def test_store_pcm24_flac_roundtrip_bit_identical_at_full_scale(tmp_path):
    """Ensure multi-generation FLAC/WAV store round-trips never drift by 1 LSB at |x| > 0.5."""
    store = ArtifactStore(tmp_path / "store", sample_rate=48000)
    rng = np.random.default_rng(7)
    raw = rng.uniform(-0.999, 0.999, size=(4096, 2)).astype(np.float32)
    d1, ext1 = store.put_audio(raw, 48000)
    gen1, _ = store.get_audio(d1, ext1)
    d2, ext2 = store.put_audio(gen1, 48000)
    gen2, _ = store.get_audio(d2, ext2)
    assert d1 == d2
    assert np.array_equal(gen1, gen2)


def _load_runner():
    runner_path = Path(__file__).resolve().parents[1] / "scripts" / "run_phase1_vertical_slice.py"
    spec = importlib.util.spec_from_file_location("run_phase1_vertical_slice", runner_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measure_seam_click_detects_step_discontinuity():
    sr = 48000
    a = np.zeros((sr, 2), dtype=np.float32)
    b = np.full((sr, 2), 0.75, dtype=np.float32)
    hard = np.concatenate([a, b], axis=0)
    rep_hard = measure_seam_click(hard, sr)
    assert rep_hard["clean"] is False
    assert rep_hard["seam_jump"] >= 0.7

    # Smooth ramp across boundary is clean
    ramp = np.linspace(0.0, 0.75, 960, dtype=np.float32)[:, None]
    smooth = np.concatenate([a[:-480], np.repeat(ramp, 2, axis=1), b[480:]], axis=0)
    rep_smooth = measure_seam_click(smooth, sr)
    assert rep_smooth["clean"] is True


def test_phase1_four_bar_lick_16_bar_vertical_slice_cpu(tmp_path):
    runner = _load_runner()
    summary = runner.run_phase1_vertical_slice(
        tmp_path / "phase1-cpu.daw",
        bpm=96.0,
        key="G",
        extrapolate_adapter="builtin_synth",
        separator_backend="dsp",
        transcriber_backend="dsp",
        inpainter_backend="dsp",
        timbre_backend="dsp",
        sfizz_backend="builtin_fallback",
    )

    assert summary["bass_marked_stale_before_rerender"] is True
    assert summary["bass_take"]["adapter"] == "sfizz"
    assert summary["vocal_take"]["adapter"] == "inpainter"
    assert summary["vocal_take"]["timbre_locked"]["timbre_adapter"] == "timbre_locker"

    audit = summary["audit"]
    assert audit["checks"]["zero_collateral_damage"]["passed"] is True, audit
    assert audit["checks"]["grid_lock"]["passed"] is True, audit
    assert audit["checks"]["clean_seams"]["passed"] is True, audit
    assert audit["checks"]["identity_continuity"]["passed"] is True, audit
    assert audit["all_passed"] is True

    # 16 bars at 96 BPM = 64 beats = 40.0 seconds exact (1,920,000 samples @ 48 kHz)
    assert summary["bounce"]["metrics"]["samples"] == 1_920_000
    assert summary["bounce"]["metrics"]["duration_sec"] == 40.0
    assert summary["bounce"]["metrics"]["clipped"] is False
    assert Path(summary["bounce"]["output"]).is_file()
    assert (tmp_path / "phase1-cpu.daw" / "phase1-audit.json").is_file()
