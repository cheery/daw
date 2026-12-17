#!/usr/bin/env python3
"""Isolated subprocess worker for YuE2 (invoked with YuE2's own Python venv).

Protocol: reads one JSON line from stdin, writes one JSON line to stdout.
Logs/progress remain on stderr.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path


def main() -> int:
    raw = sys.stdin.readline()
    if not raw.strip():
        print(json.dumps({"ok": False, "error": "Empty request on stdin"}))
        return 1
    try:
        job = json.loads(raw)
        action = str(job.get("action", "generate"))
        if action not in {"plan", "generate"}:
            raise ValueError(f"Unsupported YuE2 worker action: {action!r}")
        output_dir = Path(job["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        request = dict(job["request"])
        abc_sampling = job.get("abc_sampling")
        semantic_sampling = job.get("semantic_sampling")

        from yue2 import YuE2Pipeline  # Imported inside YuE2's isolated environment

        from_pretrained_kwargs = {
            "vae": job.get("vae", "m-a-p/YuE2-Vae"),
            "device": job.get("device", "auto"),
            "low_vram": bool(job.get("low_vram", False)),
            "progress": bool(job.get("progress", True)),
        }
        if "local_files_only" in job:
            from_pretrained_kwargs["local_files_only"] = bool(job["local_files_only"])

        response: dict[str, object]
        with YuE2Pipeline.from_pretrained(job.get("model", "m-a-p/YuE2-3B"), **from_pretrained_kwargs) as pipe:
            if action == "plan":
                plan_kwargs = dict(request)
                if abc_sampling is not None:
                    plan_kwargs["abc_sampling"] = abc_sampling
                plan = pipe.plan(**plan_kwargs)
                plan.save(output_dir)
                score_path = output_dir / "score.abc"
                response = {
                    "ok": True,
                    "action": "plan",
                    "output_dir": str(output_dir),
                    "score_path": str(score_path) if score_path.is_file() else None,
                    "abc": plan.abc,
                    "truncated": bool(plan.truncated),
                    "timing": plan.timing,
                }
            else:
                gen_kwargs = dict(request)
                if abc_sampling is not None:
                    gen_kwargs["abc_sampling"] = abc_sampling
                if semantic_sampling is not None:
                    gen_kwargs["semantic_sampling"] = semantic_sampling
                song = pipe(**gen_kwargs)
                song.save_artifacts(output_dir)
                score_path = output_dir / "score.abc"
                response = {
                    "ok": True,
                    "action": "generate",
                    "output_dir": str(output_dir),
                    "audio_path": str(output_dir / "audio.flac"),
                    "score_path": str(score_path) if score_path.is_file() else None,
                    "abc": song.abc,
                    "truncated": song.truncated,
                    "sample_rate": song.sample_rate,
                    "timing": song.timing,
                }

        gc.collect()
        print(json.dumps(response, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
