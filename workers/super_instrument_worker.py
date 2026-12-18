#!/usr/bin/env python3
"""Isolated subprocess worker for local ACE-Step 1.5 + PEFT LoRA Super-Instrument inference."""
from __future__ import annotations

import contextlib
import gc
import json
import shutil
import sys
from pathlib import Path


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


def main() -> int:
    raw = sys.stdin.readline()
    if not raw.strip():
        print(json.dumps({"ok": False, "error": "Empty request on stdin"}))
        return 1
    try:
        job = json.loads(raw)
        guide_path = Path(job["guide_audio_path"])
        out_path = Path(job["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with contextlib.redirect_stdout(sys.stderr):
            import soundfile as sf  # type: ignore
            import torch  # type: ignore
            from acestep.handler import AceStepHandler  # type: ignore
            from acestep.inference import GenerationConfig, GenerationParams, generate_music  # type: ignore

            repo_root = str(Path(__file__).resolve().parents[1] / ".venvs" / "repos" / "ACE-Step-1.5")
            lora_path = job.get("lora_path")
            config_path = job.get("config_path")
            if not config_path:
                config_path = "acestep-v15-base"
                if lora_path:
                    cfg_p = Path(str(lora_path)) / "adapter_config.json"
                    if cfg_p.is_file():
                        try:
                            base_name = str(json.loads(cfg_p.read_text(encoding="utf-8")).get("base_model_name_or_path") or "").lower()
                            for var in ("acestep-v15-xl-base", "acestep-v15-xl-sft", "acestep-v15-xl-turbo"):
                                if var in base_name:
                                    config_path = var
                                    break
                        except Exception:
                            pass
            config_path = str(config_path)
            device = str(job.get("device", "auto"))
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif hasattr(torch, "xpu") and torch.xpu.is_available():
                    device = "xpu"
                else:
                    device = "cpu"

            dit = AceStepHandler()
            msg, ok = dit.initialize_service(
                project_root=repo_root,
                config_path=config_path,
                device=device,
                use_flash_attention=False,
                compile_model=False,
            )
            if not ok:
                raise RuntimeError(f"ACE-Step init failed: {msg}")

            lora_path = job.get("lora_path")
            if lora_path:
                load_msg = dit.load_lora(str(lora_path))
                if str(load_msg).startswith("❌"):
                    raise RuntimeError(f"Failed to load LoRA {lora_path!r}: {load_msg}")
                scale = float(job.get("lora_scale", 1.0))
                if hasattr(dit, "set_lora_scale") and abs(scale - 1.0) > 1e-4:
                    dit.set_lora_scale(scale)

            info = sf.info(guide_path)
            dur = float(info.duration)
            lyrics = str(job.get("lyrics", "[Instrumental]"))
            lang = str(job.get("vocal_language", "unknown"))
            instrumental = lang == "unknown" or lyrics.strip() in ("", "[Instrumental]")

            params = GenerationParams(
                task_type="lego",
                instruction=str(job["instruction"]),
                src_audio=str(guide_path),
                reference_audio=job.get("reference_audio_path"),
                repainting_start=0.0,
                repainting_end=dur,
                caption=str(job.get("caption", "solo musical instrument")),
                lyrics=lyrics,
                instrumental=instrumental,
                vocal_language=lang,
                duration=dur,
                inference_steps=int(job.get("steps", 40)),
                guidance_scale=float(job.get("guidance_scale", 2.0)),
                use_adg=True,
                shift=1.0,
                seed=int(job.get("seed", 42)),
                thinking=False,
            )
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
            if produced.resolve() != out_path.resolve():
                shutil.copyfile(produced, out_path)

        _cleanup_gpu()
        print(
            json.dumps(
                {
                    "ok": True,
                    "audio_path": str(out_path),
                    "metadata": {"config_path": config_path, "device": device, "lora_path": lora_path},
                },
                ensure_ascii=False,
            )
        )
        return 0
    except Exception as exc:  # noqa: BLE001
        _cleanup_gpu()
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
