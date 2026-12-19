"""Unit tests for Stage 5 dual-LoRA helpers, high-bandwidth Finnish pair discovery, and CER evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from daw_instrument.adapter import resolve_default_lora
from daw_instrument.dataset import (
    build_stage5_vocal_epoch_indices,
    discover_stage5_finnish_vocal_pairs,
    instrument_family,
)
from daw_instrument.eval import compute_finnish_cer, normalize_finnish_text
from daw_instrument.lora_utils import (
    LYRIC_ENCODER_LORA_SUBDIR,
    get_lyric_encoder_lora_dir,
    has_lyric_encoder_lora,
    set_lyric_encoder_lora_scale,
    unload_lyric_encoder_lora,
)


def test_compute_finnish_cer_preserves_umlauts() -> None:
    exact = compute_finnish_cer("[Chorus]\nMustaa joulua! Pelkkää räntää.", "Mustaa joulua! Pelkkää räntää.")
    assert exact["cer"] == 0.0
    assert normalize_finnish_text("[Verse]\nSähköpalon vaara!") == "sähköpalon vaara"

    # ä -> a substitution must count as errors (critical for Finnish vowel accuracy)
    bad_vowels = compute_finnish_cer("pelkkää räntää", "pelkkaa rantaa")
    assert bad_vowels["edits"] == 5
    assert bad_vowels["cer"] > 0.30


def test_discover_stage5_finnish_vocal_pairs_and_epoch_ratio(tmp_path: Path) -> None:
    fi_root = tmp_path / "finnish_vocal_hq"
    fi_root.mkdir()
    lines = []
    idx = 0
    for src, sr, n_spks in (("common_voice", 48000, 6), ("yodalingua", 24000, 6), ("css10", 22050, 1)):
        for spk_i in range(n_spks):
            n_utts = 10 if n_spks == 1 else 6
            for u_i in range(n_utts):
                idx += 1
                wav_p = fi_root / f"{src}_{spk_i}_{u_i}.wav"
                wav_p.write_bytes(b"RIFF")  # existence check only in discovery
                lines.append(
                    json.dumps(
                        {
                            "id": f"{src}_{idx}",
                            "wav_path": str(wav_p),
                            "text": f"Tähti kuusen latvassa sähköpalon vaara testi {idx}",
                            "duration_sec": 5.5,
                            "sample_rate": sr,
                            "rolloff95_hz": 7200.0,
                            "speaker_id": f"{src}_spk_{spk_i}",
                            "gender": "male" if (spk_i % 2 == 0) else "female",
                            "source": src,
                        },
                        ensure_ascii=False,
                    )
                )
    (fi_root / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    tr, va = discover_stage5_finnish_vocal_pairs(fi_root, max_train_pairs=50, seed=42)
    assert len(tr) > 30
    assert len(va) >= 1
    assert all(p.vocal_language == "fi" for p in tr + va)
    assert all(instrument_family(p.instrument_code) == "finnish_vocal" for p in tr + va)
    tags = {p.lyrics.splitlines()[0] for p in tr}
    assert "[Verse]" in tags and "[Spoken Word]" in tags

    # Verify explicit Finnish vs GTSinger singing ratio in Stage 5 epoch sampler
    codes = [p.instrument_code for p in tr] + ["voc_en"] * 12 + ["voc_de"] * 12 + ["voc_it"] * 12 + ["voc_es"] * 12
    ep = build_stage5_vocal_epoch_indices(codes, epoch_size=200, fi_ratio=0.68, seed=7)
    assert len(ep) == 200
    n_fi = sum(1 for i in ep if instrument_family(codes[i]) == "finnish_vocal")
    assert n_fi == 136  # exact 68% of 200


def test_lora_utils_detection_and_scaling(tmp_path: Path) -> None:
    lora_dir = tmp_path / "stage5_fi_vocal_xl"
    lora_dir.mkdir()
    assert not has_lyric_encoder_lora(lora_dir)
    assert get_lyric_encoder_lora_dir(lora_dir) is None

    sub = lora_dir / LYRIC_ENCODER_LORA_SUBDIR
    sub.mkdir()
    (sub / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    assert has_lyric_encoder_lora(lora_dir)
    assert get_lyric_encoder_lora_dir(lora_dir) == sub

    # Mock PEFT-wrapped lyric encoder module for scale + unload verification
    class FakeLayer:
        def __init__(self) -> None:
            self.scaling = {"default": 2.0}

    class FakeBaseEnc:
        def to(self, **_kw: object) -> "FakeBaseEnc":
            return self

        def eval(self) -> "FakeBaseEnc":
            return self

    class FakePeftEnc:
        def __init__(self) -> None:
            self.peft_config = {"default": {}}
            self.layer = FakeLayer()
            self._base = FakeBaseEnc()

        def modules(self) -> list[object]:
            return [self, self.layer]

        def unload(self) -> FakeBaseEnc:
            return self._base

    fake_peft = FakePeftEnc()
    dit = SimpleNamespace(
        device="cpu",
        dtype="float32",
        model=SimpleNamespace(encoder=SimpleNamespace(lyric_encoder=fake_peft)),
    )
    updated = set_lyric_encoder_lora_scale(dit, 0.5)
    assert updated == 1
    assert np.isclose(fake_peft.layer.scaling["default"], 1.0)
    # Scaling again scales relative to original base scaling (2.0), not compounded!
    set_lyric_encoder_lora_scale(dit, 0.75)
    assert np.isclose(fake_peft.layer.scaling["default"], 1.5)

    assert unload_lyric_encoder_lora(dit) is True
    assert isinstance(dit.model.encoder.lyric_encoder, FakeBaseEnc)
    assert unload_lyric_encoder_lora(dit) is False


def test_resolve_default_lora_still_returns_existing() -> None:
    # Ensure both prefer_vocal=False and prefer_vocal=True run without error
    p_inst = resolve_default_lora(prefer_vocal=False)
    p_voc = resolve_default_lora(prefer_vocal=True)
    if p_inst is not None:
        assert Path(p_inst).is_dir()
    if p_voc is not None:
        assert Path(p_voc).is_dir()
