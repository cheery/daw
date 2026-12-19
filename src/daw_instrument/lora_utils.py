"""Dual-LoRA lifecycle helpers for ACE-Step 1.5 (`decoder` + optional `encoder.lyric_encoder`).

Stage 5 vocal LoRAs save the standard DiT `decoder` PEFT adapter at the root of the LoRA
directory (100% compatible with upstream `AceStepHandler.load_lora`) plus a companion
`lyric_encoder_lora/` PEFT adapter trained jointly on `model.encoder.lyric_encoder` so
Finnish grapheme-to-phoneme mapping (`ä/ö/y`, diphthongs, geminates) is learned directly
inside the lyric encoder.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

LYRIC_ENCODER_LORA_SUBDIR = "lyric_encoder_lora"


def get_lyric_encoder_lora_dir(lora_path: Path | str | None) -> Path | None:
    """Return `<lora_path>/lyric_encoder_lora` when a valid companion PEFT adapter exists."""
    if not lora_path:
        return None
    sub = Path(lora_path) / LYRIC_ENCODER_LORA_SUBDIR
    if (sub / "adapter_config.json").is_file():
        return sub
    return None


def has_lyric_encoder_lora(lora_path: Path | str | None) -> bool:
    return get_lyric_encoder_lora_dir(lora_path) is not None


def _set_peft_module_scale(peft_module: Any, scale: float) -> int:
    """Scale all LoRA layers inside a PEFT module cleanly relative to their base scaling."""
    updated = 0
    s = float(scale)
    for mod in peft_module.modules():
        scaling = getattr(mod, "scaling", None)
        if not isinstance(scaling, dict) or not scaling:
            continue
        base_scaling = getattr(mod, "_daw_base_scaling", None)
        if base_scaling is None:
            base_scaling = {k: float(v) for k, v in scaling.items()}
            setattr(mod, "_daw_base_scaling", base_scaling)
        for k, base_val in base_scaling.items():
            if k in scaling:
                scaling[k] = base_val * s
                updated += 1
    return updated


def unload_lyric_encoder_lora(dit: Any) -> bool:
    """Restore base `dit.model.encoder.lyric_encoder` if a PEFT wrapper is active."""
    model = getattr(dit, "model", None)
    encoder = getattr(model, "encoder", None) if model is not None else None
    lyric_enc = getattr(encoder, "lyric_encoder", None) if encoder is not None else None
    if lyric_enc is None:
        return False
    # Only unwrap when it is actually a PEFT wrapper (exposes `unload` + `peft_config`).
    if hasattr(lyric_enc, "peft_config") and hasattr(lyric_enc, "unload"):
        base_enc = lyric_enc.unload()
        encoder.lyric_encoder = base_enc.to(device=dit.device, dtype=dit.dtype)
        encoder.lyric_encoder.eval()
        setattr(dit, "_daw_lyric_lora_path", None)
        setattr(dit, "_daw_lyric_lora_scale", None)
        return True
    return False


def load_lyric_encoder_lora(dit: Any, lora_path: Path | str, *, scale: float = 1.0) -> str | None:
    """Load companion `lyric_encoder_lora` if present under `lora_path`, unloading any previous one."""
    unload_lyric_encoder_lora(dit)
    sub = get_lyric_encoder_lora_dir(lora_path)
    if sub is None:
        return None
    from peft import PeftModel

    encoder = dit.model.encoder
    wrapped = PeftModel.from_pretrained(encoder.lyric_encoder, str(sub.resolve()), is_trainable=False)
    wrapped = wrapped.to(device=dit.device, dtype=dit.dtype)
    wrapped.eval()
    if abs(float(scale) - 1.0) > 1e-4:
        _set_peft_module_scale(wrapped, float(scale))
    encoder.lyric_encoder = wrapped
    setattr(dit, "_daw_lyric_lora_path", str(sub.resolve()))
    setattr(dit, "_daw_lyric_lora_scale", float(scale))
    return str(sub.resolve())


def set_lyric_encoder_lora_scale(dit: Any, scale: float) -> int:
    """Adjust active `lyric_encoder` LoRA scale without reloading weights."""
    model = getattr(dit, "model", None)
    encoder = getattr(model, "encoder", None) if model is not None else None
    lyric_enc = getattr(encoder, "lyric_encoder", None) if encoder is not None else None
    if lyric_enc is None or not hasattr(lyric_enc, "peft_config"):
        return 0
    count = _set_peft_module_scale(lyric_enc, float(scale))
    setattr(dit, "_daw_lyric_lora_scale", float(scale))
    return count


def load_super_lora(
    dit: Any,
    lora_path: Path | str,
    *,
    decoder_scale: float = 1.0,
    lyric_scale: float = 1.0,
) -> dict[str, Any]:
    """Load decoder LoRA (+ companion `lyric_encoder_lora` if present) onto an `AceStepHandler`."""
    norm = str(Path(lora_path).resolve())
    msg = dit.load_lora(norm)
    if str(msg).startswith("❌"):
        raise RuntimeError(f"Failed to load LoRA {norm!r}: {msg}")
    if hasattr(dit, "set_lora_scale"):
        dit.set_lora_scale(float(decoder_scale))
    lyric_loaded = load_lyric_encoder_lora(dit, norm, scale=float(lyric_scale))
    return {
        "decoder_lora": norm,
        "decoder_message": str(msg),
        "decoder_scale": float(decoder_scale),
        "lyric_encoder_lora": lyric_loaded,
        "lyric_scale": float(lyric_scale) if lyric_loaded else None,
    }


def unload_super_lora(dit: Any) -> None:
    """Unload both companion `lyric_encoder_lora` and decoder LoRA cleanly."""
    unload_lyric_encoder_lora(dit)
    if hasattr(dit, "unload_lora"):
        try:
            dit.unload_lora()
        except Exception:  # noqa: BLE001
            pass
