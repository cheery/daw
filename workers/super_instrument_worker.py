#!/usr/bin/env python3
"""Persistent or one-shot subprocess worker for local ACE-Step 1.5 + PEFT LoRA Super-Instrument inference.

Supports:
  - `--serve`: keeps ACE-Step DiT + LoRA warm in VRAM across requests (eliminating ~75s cold reloads),
    hot-swapping LoRA adapters or re-initializing cleanly only when the base checkpoint changes.
  - Intel Arc XPU VAE fix: patches ACE-Step's free-VRAM check for `device == "xpu"` so VAE decode stays
    on XPU instead of falsely falling back to slow CPU decode.
  - 2B Turbo (`acestep-v15-turbo`): native 8-step shift=3.0 CFG-free inference.
"""
from __future__ import annotations

import contextlib
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_cache")

_REPO_ROOT = Path(__file__).resolve().parents[1] / ".venvs" / "repos" / "ACE-Step-1.5"
_DAW_SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(_DAW_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_DAW_SRC_ROOT))


def _cleanup_gpu() -> None:
    if "torch" in sys.modules:
        torch = sys.modules["torch"]
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(torch, "xpu") and torch.xpu.is_available():
                torch.xpu.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    gc.collect()


def _infer_config_path(job: dict[str, Any]) -> str:
    config_path = job.get("config_path")
    if config_path:
        return str(config_path)
    config_path = "acestep-v15-base"
    lora_path = job.get("lora_path")
    if lora_path:
        cfg_p = Path(str(lora_path)) / "adapter_config.json"
        if cfg_p.is_file():
            try:
                base_name = str(json.loads(cfg_p.read_text(encoding="utf-8")).get("base_model_name_or_path") or "").lower()
                for var in (
                    "acestep-v15-xl-base",
                    "acestep-v15-xl-sft",
                    "acestep-v15-xl-turbo",
                    "acestep-v15-turbo",
                    "acestep-v15-sft",
                    "acestep-v15-base",
                ):
                    if var in base_name:
                        return var
            except Exception:  # noqa: BLE001
                pass
    return config_path


def _install_xpu_vram_patch() -> None:
    """Fix ACE-Step's `get_effective_free_vram_gb()` returning 0.00 GB on Intel Arc XPU.

    Without this patch, ACE-Step sees `effective_free < 0.5 GB` and offloads VAE decode to CPU
    (taking 20-95s instead of 2-4s on Intel Arc 28GB XPU). Respects explicit `ACESTEP_VAE_ON_CPU=1`.
    """
    if os.environ.get("ACESTEP_VAE_ON_CPU", "0").lower() in ("1", "true", "yes"):
        return
    try:
        import torch  # type: ignore

        if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return
        import acestep.core.generation.handler.generate_music_decode as dec_mod  # type: ignore

        orig_fn = getattr(dec_mod, "get_effective_free_vram_gb", None)
        if orig_fn is None or getattr(orig_fn, "_daw_xpu_patched", False):
            return

        def _xpu_aware_free_vram_gb() -> float:
            try:
                props = torch.xpu.get_device_properties(0)
                total = float(getattr(props, "total_memory", 0))
                alloc = float(torch.xpu.memory_allocated(0)) if hasattr(torch.xpu, "memory_allocated") else 0.0
                if total > 0:
                    return max(2.0, (total - alloc) / (1024.0**3))
            except Exception:  # noqa: BLE001
                pass
            return 8.0

        _xpu_aware_free_vram_gb._daw_xpu_patched = True  # type: ignore[attr-defined]
        dec_mod.get_effective_free_vram_gb = _xpu_aware_free_vram_gb
    except Exception:  # noqa: BLE001
        pass


class _WarmSuperInstrumentState:
    """Holds the loaded ACE-Step handler and active LoRA across warm persistent requests."""

    def __init__(self) -> None:
        self.dit: Any = None
        self.config_path: str | None = None
        self.device: str | None = None
        self.lora_path: str | None = None
        self.lora_scale: float | None = None
        self.lyric_lora_scale: float | None = None

    def ensure_loaded(
        self,
        config_path: str,
        device: str,
        lora_path: str | None,
        lora_scale: float,
        lyric_lora_scale: float = 1.0,
    ) -> tuple[Any, bool, float]:
        import torch  # type: ignore
        from acestep.handler import AceStepHandler  # type: ignore
        from daw_instrument.lora_utils import (
            load_lyric_encoder_lora,
            set_lyric_encoder_lora_scale,
            unload_lyric_encoder_lora,
        )

        t0 = time.perf_counter()
        if device == "auto":
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                device = "xpu"
            else:
                device = "cpu"

        if device == "xpu":
            _install_xpu_vram_patch()

        warm_hit = False
        need_reinit = self.dit is None or self.config_path != config_path or self.device != device
        if need_reinit:
            if self.dit is not None:
                del self.dit
                self.dit = None
                self.lora_path = None
                self.lora_scale = None
                self.lyric_lora_scale = None
                _cleanup_gpu()
            dit = AceStepHandler()
            msg, ok = dit.initialize_service(
                project_root=str(_REPO_ROOT),
                config_path=config_path,
                device=device,
                use_flash_attention=False,
                compile_model=False,
            )
            if not ok:
                raise RuntimeError(f"ACE-Step init failed: {msg}")
            self.dit = dit
            self.config_path = config_path
            self.device = device
            self.lora_path = None
            self.lora_scale = None
            self.lyric_lora_scale = None
        else:
            warm_hit = True

        norm_lora = str(Path(lora_path).resolve()) if lora_path else None
        if norm_lora != self.lora_path:
            if self.lora_path:
                unload_lyric_encoder_lora(self.dit)
                if hasattr(self.dit, "unload_lora"):
                    try:
                        self.dit.unload_lora()
                    except Exception:  # noqa: BLE001
                        pass
                self.lora_path = None
                self.lora_scale = None
                self.lyric_lora_scale = None
            if norm_lora:
                load_msg = self.dit.load_lora(norm_lora)
                if str(load_msg).startswith("❌"):
                    raise RuntimeError(f"Failed to load LoRA {norm_lora!r}: {load_msg}")
                load_lyric_encoder_lora(self.dit, norm_lora, scale=lyric_lora_scale)
                self.lora_path = norm_lora
                self.lora_scale = 1.0
                self.lyric_lora_scale = lyric_lora_scale
            warm_hit = False if need_reinit else warm_hit

        if self.lora_path and hasattr(self.dit, "set_lora_scale"):
            if self.lora_scale is None or abs(self.lora_scale - lora_scale) > 1e-4:
                self.dit.set_lora_scale(lora_scale)
                self.lora_scale = lora_scale
        if self.lora_path and (self.lyric_lora_scale is None or abs(self.lyric_lora_scale - lyric_lora_scale) > 1e-4):
            set_lyric_encoder_lora_scale(self.dit, lyric_lora_scale)
            self.lyric_lora_scale = lyric_lora_scale

        return self.dit, warm_hit, round(time.perf_counter() - t0, 2)

    def run_job(self, job: dict[str, Any]) -> dict[str, Any]:
        t_total0 = time.perf_counter()
        guide_path = Path(job["guide_audio_path"])
        out_path = Path(job["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with contextlib.redirect_stdout(sys.stderr):
            import soundfile as sf  # type: ignore
            from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

            config_path = _infer_config_path(job)
            device = str(job.get("device", "auto"))
            lora_path = job.get("lora_path")
            lora_scale = float(job.get("lora_scale", 1.0))
            lyric_lora_scale = float(job.get("lyric_lora_scale", 1.0))

            dit, warm_hit, load_sec = self.ensure_loaded(
                config_path, device, lora_path, lora_scale, lyric_lora_scale=lyric_lora_scale
            )

            t_gen0 = time.perf_counter()
            info = sf.info(guide_path)
            dur = float(info.duration)
            sr = int(info.samplerate)
            rep_start = float(job.get("repainting_start", 0.0))
            rep_end = float(job.get("repainting_end", dur))
            prefix_samples = int(job.get("prefix_samples", 0))
            target_samples = int(job.get("target_samples", 0))
            lyrics = str(job.get("lyrics", "[Instrumental]"))
            lang = str(job.get("vocal_language", "unknown"))
            instrumental = lang == "unknown" or lyrics.strip() in ("", "[Instrumental]")

            is_turbo = "turbo" in config_path.lower()
            is_xl = "xl" in config_path.lower()
            default_steps = 8 if is_turbo else 24
            default_cfg = 1.0 if is_turbo else 2.0
            default_shift = 3.0 if (is_turbo or is_xl) else 1.0

            gen_kwargs: dict[str, Any] = dict(
                task_type="lego",
                instruction=str(job["instruction"]),
                src_audio=str(guide_path),
                reference_audio=job.get("reference_audio_path"),
                repainting_start=rep_start,
                repainting_end=min(rep_end, dur),
                caption=str(job.get("caption", "solo musical instrument")),
                lyrics=lyrics,
                instrumental=instrumental,
                vocal_language=lang,
                duration=dur,
                inference_steps=int(job.get("steps", default_steps)),
                guidance_scale=float(job.get("guidance_scale", default_cfg)),
                use_adg=(False if is_turbo else True),
                shift=float(job.get("shift", default_shift)),
                seed=int(job.get("seed", 42)),
                thinking=False,
            )
            if job.get("bpm"):
                gen_kwargs["bpm"] = int(job["bpm"])
            if job.get("keyscale"):
                gen_kwargs["keyscale"] = str(job["keyscale"])

            params = GenerationParams(**gen_kwargs)
            cfg = GenerationConfig(
                batch_size=1,
                use_random_seed=False,
                seeds=[int(job.get("seed", 42))],
                audio_format="wav",
            )
            res = generate_music(dit, llm_handler=None, params=params, config=cfg, save_dir=str(out_path.parent))
            if not res.success or not res.audios:
                raise RuntimeError(f"Super-instrument generation failed: {res.error or res.status_message}")
            produced = Path(res.audios[0]["path"])
            if prefix_samples > 0:
                import numpy as np  # type: ignore

                arr, out_sr = sf.read(produced, dtype="float32", always_2d=True)
                eff_prefix = int(round(prefix_samples * (out_sr / max(1, sr))))
                trimmed = arr[eff_prefix:]
                if target_samples > 0:
                    eff_target = int(round(target_samples * (out_sr / max(1, sr))))
                    if len(trimmed) < eff_target:
                        trimmed = np.pad(trimmed, ((0, eff_target - len(trimmed)), (0, 0)))
                    else:
                        trimmed = trimmed[:eff_target]
                sf.write(out_path, trimmed, out_sr, subtype="PCM_24")
            elif produced.resolve() != out_path.resolve():
                shutil.copyfile(produced, out_path)
            gen_sec = round(time.perf_counter() - t_gen0, 2)

        _cleanup_gpu()
        return {
            "ok": True,
            "audio_path": str(out_path),
            "metadata": {
                "config_path": config_path,
                "device": self.device,
                "lora_path": lora_path,
                "steps": gen_kwargs["inference_steps"],
                "warm_hit": warm_hit,
                "load_sec": load_sec,
                "gen_sec": gen_sec,
                "total_sec": round(time.perf_counter() - t_total0, 2),
            },
        }


def main() -> int:
    serve_mode = "--serve" in sys.argv[1:]
    state = _WarmSuperInstrumentState()

    if serve_mode:
        for raw in sys.stdin:
            if not raw.strip():
                continue
            try:
                job = json.loads(raw)
                if job.get("cmd") == "shutdown":
                    print(json.dumps({"ok": True, "shutdown": True}), flush=True)
                    return 0
                resp = state.run_job(job)
                print(json.dumps(resp, ensure_ascii=False), flush=True)
            except Exception as exc:  # noqa: BLE001
                _cleanup_gpu()
                print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}), flush=True)
        return 0

    raw = sys.stdin.readline()
    if not raw.strip():
        print(json.dumps({"ok": False, "error": "Empty request on stdin"}), flush=True)
        return 1
    try:
        job = json.loads(raw)
        resp = state.run_job(job)
        print(json.dumps(resp, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
