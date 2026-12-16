#!/usr/bin/env python3
"""Isolated subprocess worker for YuE2 (invoked with YuE2's own Python venv).

Protocol: reads one JSON line from stdin, writes one JSON line to stdout.
Logs/progress remain on stderr.
"""
from __future__ import annotations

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
        action = job.get("action", "generate")
        output_dir = Path(job["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        request = dict(job["request"])

        from yue2 import YuE2Pipeline  # Imported inside YuE2's isolated environment

        with YuE2Pipeline.from_pretrained(
            job.get("model", "m-a-p/YuE2-3B"),
            vae=job.get("vae", "m-a-p/YuE2-Vae"),
            device=job.get("device", "auto"),
            low_vram=bool(job.get("low_vram", False)),
            progress=True,
        ) as pipe:
            if action == "plan":
                plan = pipe.plan(**request)
                plan.save(output_dir)
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "action": "plan",
                            "output_dir": str(output_dir),
                            "abc": plan.abc,
                            "truncated": plan.truncated,
                        }
                    )
                )
            else:
                song = pipe(**request)
                song.save_artifacts(output_dir)
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "action": "generate",
                            "output_dir": str(output_dir),
                            "audio_path": str(output_dir / "audio.flac"),
                            "abc": song.abc,
                            "truncated": song.truncated,
                            "sample_rate": song.sample_rate,
                        }
                    )
                )
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc), "type": type(exc).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
