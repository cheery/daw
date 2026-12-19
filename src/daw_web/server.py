"""Zero-dependency HTTP + SSE daemon exposing daw-core to the browser multitrack UI."""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import tempfile
import threading
import time
import urllib.parse
import wave
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from daw_adapters import default_registry
from daw_core import (
    AdapterRegistry,
    AnalyzeRequest,
    ChordEvent,
    DawError,
    LyricEvent,
    NoteEvent,
    PinnedRegionError,
    Project,
    Section,
    WorkerError,
)
from daw_core.graph import load_abc_score, load_symbolic_lane

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
    "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
}


def _encode_wav_pcm16_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """Encode stereo float32 audio into an in-memory 16-bit PCM WAV for WebAudio decodeAudioData."""
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _compute_peaks(audio: np.ndarray, bins: int) -> list[list[float]]:
    n = len(audio)
    bins = max(16, min(4000, int(bins)))
    if n == 0:
        return [[0.0, 0.0] for _ in range(bins)]
    mono = np.mean(audio, axis=1, dtype=np.float32)
    edges = np.linspace(0, n, num=bins + 1, dtype=int)
    peaks: list[list[float]] = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            v = float(mono[min(a, n - 1)])
            peaks.append([round(v, 4), round(v, 4)])
        else:
            seg = mono[a:b]
            peaks.append([round(float(np.min(seg)), 4), round(float(np.max(seg)), 4)])
    return peaks


class DawWebApp:
    """Thread-safe controller wrapping a single `<song>.daw` directory with external-edit reload."""

    def __init__(
        self,
        project_path: Path | str,
        *,
        registry: AdapterRegistry | None = None,
        init_if_missing: bool = False,
        name: str = "Untitled",
        bpm: float = 120.0,
        key: str = "C",
        bars: int | None = None,
    ) -> None:
        self.project_root = Path(project_path)
        self.registry = registry or default_registry()
        self._lock = threading.RLock()
        manifest = self.project_root / "project.json"
        if init_if_missing and not manifest.is_file():
            self._project = Project.init(
                self.project_root, name=name, bpm=bpm, key=key, registry=self.registry
            )
            if bars and bars >= 1:
                self._project.set_sections([Section(name="Main", start_bar=1, end_bar=int(bars) + 1)])
                self._project.save()
        else:
            self._project = Project.open(self.project_root, registry=self.registry)
        self._manifest_mtime_ns = self._read_mtime_ns()

    def _read_mtime_ns(self) -> int:
        manifest = self.project_root / "project.json"
        return manifest.stat().st_mtime_ns if manifest.is_file() else 0

    def _sync_from_disk(self) -> Project:
        mtime = self._read_mtime_ns()
        if mtime != self._manifest_mtime_ns:
            self._project = Project.open(self.project_root, registry=self.registry)
            self._manifest_mtime_ns = mtime
        return self._project

    def _save_project(self, proj: Project) -> int:
        rev = proj.save()
        self._manifest_mtime_ns = self._read_mtime_ns()
        return rev

    def current_revision(self) -> int:
        with self._lock:
            return self._sync_from_disk().data.revision

    def get_project_payload(self) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            status = p.status()
            end_bar = p.total_bars()
            total_sec = p.beat_grid.tick_to_seconds(p.beat_grid.bar_to_tick(end_bar))
            chords = []
            for c in p.data.grid.chords:
                bar, beat = p.beat_grid.tick_to_bar_beat(c.tick)
                chords.append({"bar": bar, "beat": round(beat, 4), "tick": c.tick, "symbol": c.symbol})

            tracks_out = []
            for t_stat, t in zip(status["tracks"], p.data.tracks):
                lane = load_symbolic_lane(t, p.store)
                clips_enriched = []
                for c_stat, clip in zip(t_stat["clips"], t.clips):
                    takes_meta = []
                    for tid in clip.takes:
                        tk = p.data.takes.get(tid)
                        if tk is not None:
                            takes_meta.append(
                                {
                                    "id": tk.id,
                                    "adapter": tk.adapter,
                                    "seed": tk.seed,
                                    "created_at": tk.created_at,
                                    "parent_take_id": tk.parent_take_id,
                                    "metrics": tk.metrics,
                                    "provenance": p._effective_take_provenance(tk),
                                }
                            )
                    clips_enriched.append({**c_stat, "takes_meta": takes_meta})
                tracks_out.append(
                    {
                        **t_stat,
                        "mix": t.mix.to_dict(),
                        "identity": t.identity.to_dict(),
                        "symbolic_provenance": t.symbolic.provenance.to_dict() if t.symbolic.provenance else None,
                        "notes_count": len(lane.notes),
                        "lyrics_count": len(lane.lyrics),
                        "clips": clips_enriched,
                    }
                )

            return {
                **status,
                "end_bar": end_bar,
                "duration_sec": round(total_sec, 4),
                "time_signatures": [ts.to_dict() for ts in p.data.grid.time_signatures],
                "chords": chords,
                "tracks": tracks_out,
                "project_provenance": p.data.provenance.to_dict() if p.data.provenance else None,
                "bounces": list(p.data.bounces),
            }

    def get_track_audio_wav(self, track_id: str, start_bar: int = 1, end_bar: int | None = None) -> tuple[bytes, str]:
        with self._lock:
            p = self._sync_from_disk()
            track = p.data.get_track(track_id)
            eb = end_bar or p.total_bars()
            audio = p.assemble_track_audio(track, start_bar, eb)
            wav_bytes = _encode_wav_pcm16_bytes(audio, p.data.sample_rate)
            etag = f'"{p.data.revision}-{track.id}-{start_bar}-{eb}-{".".join(c.active_take_id for c in track.clips)}"'
            return wav_bytes, etag

    def get_track_peaks(self, track_id: str, *, bins: int = 600, start_bar: int = 1, end_bar: int | None = None) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            track = p.data.get_track(track_id)
            eb = end_bar or p.total_bars()
            audio = p.assemble_track_audio(track, start_bar, eb)
            return {
                "track_id": track.id,
                "bars": [start_bar, eb],
                "bins": bins,
                "peaks": _compute_peaks(audio, bins),
            }

    def get_track_symbolic(self, track_id: str) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            track = p.data.get_track(track_id)
            lane = load_symbolic_lane(track, p.store)
            notes = []
            for n in lane.notes:
                bar, beat = p.beat_grid.tick_to_bar_beat(n.start_tick)
                notes.append(
                    {
                        "id": n.id,
                        "bar": bar,
                        "beat": round(beat, 4),
                        "start_tick": n.start_tick,
                        "duration_ticks": n.duration_ticks,
                        "duration_beats": round(n.duration_ticks / float(p.data.ppq), 4),
                        "pitch": n.pitch,
                        "velocity": n.velocity,
                    }
                )
            lyrics = []
            for l in lane.lyrics:
                bar, beat = p.beat_grid.tick_to_bar_beat(l.start_tick)
                lyrics.append({"bar": bar, "beat": round(beat, 4), "start_tick": l.start_tick, "text": l.text})
            return {
                "track_id": track.id,
                "ppq": p.data.ppq,
                "notes": notes,
                "lyrics": lyrics,
                "abc": load_abc_score(track, p.store) or "",
            }

    def render_guide_preview_wav(self, track_id: str, body: dict[str, Any]) -> bytes:
        """Synthesize the exact Super-Instrument control guide melody (optionally over the mix) in <50ms on CPU."""
        from daw_core.audio import bounce_tracks
        from daw_instrument.guide_synth import notes_from_daw_events, render_notes_to_guide

        with self._lock:
            p = self._sync_from_disk()
            track = p.data.get_track(track_id)
            sb = int(body.get("start_bar", 1))
            eb = int(body.get("end_bar") or p.total_bars())
            if eb <= sb:
                eb = sb + 1
            s0_tick, s1_tick = p.beat_grid.bar_range_to_ticks(sb, eb)
            n_samples = p.beat_grid.bar_range_duration_samples(sb, eb)
            dur_sec = float(n_samples) / float(max(1, p.data.sample_rate))

            if isinstance(body.get("notes"), list):
                raw_notes = [NoteEvent.from_dict(n) for n in body["notes"]]
            else:
                lane = load_symbolic_lane(track, p.store)
                raw_notes = [n for n in lane.notes if (n.start_tick + n.duration_ticks) > s0_tick and n.start_tick < s1_tick]

            g_notes = notes_from_daw_events(raw_notes, p.beat_grid, offset_tick=s0_tick)
            guide = render_notes_to_guide(g_notes, dur_sec, sample_rate=p.data.sample_rate)
            if len(guide) < n_samples:
                guide = np.pad(guide, ((0, n_samples - len(guide)), (0, 0)))
            else:
                guide = guide[:n_samples]

            if bool(body.get("with_mix", False)):
                backing_tracks = [
                    (p.assemble_track_audio(t, sb, eb), t.mix)
                    for t in p.data.tracks
                    if t.id != track.id and not t.mix.mute
                ]
                if backing_tracks:
                    backing = bounce_tracks(backing_tracks, n_samples)
                    audio = np.clip(0.65 * backing + 1.15 * guide, -0.98, 0.98).astype(np.float32)
                else:
                    audio = guide
            else:
                audio = guide
            return _encode_wav_pcm16_bytes(audio, p.data.sample_rate)

    def add_track(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            t = p.add_track(
                str(body["track_id"]),
                str(body.get("name") or body["track_id"]),
                role=str(body.get("role", "other")),
                adapter=str(body.get("adapter", "builtin_synth")),
            )
            self._save_project(p)
            return {"track": t.to_dict(), "project": self.get_project_payload()}

    def update_mix(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            mix = p.set_track_mix(
                track_id,
                gain_db=body.get("gain_db"),
                pan=body.get("pan"),
                mute=body.get("mute"),
                solo=body.get("solo"),
            )
            self._save_project(p)
            return {"track_id": track_id, "mix": mix.to_dict(), "revision": p.data.revision}

    def update_pin(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            sb = int(body["start_bar"])
            eb = int(body["end_bar"])
            if bool(body.get("unlock", False)):
                removed = p.unpin(track_id, sb, eb)
                self._save_project(p)
                return {"unpinned": removed, "project": self.get_project_payload()}
            pin = p.set_pin(
                track_id,
                sb,
                eb,
                lock_audio=bool(body.get("lock_audio", True)),
                lock_symbolic=bool(body.get("lock_symbolic", True)),
            )
            self._save_project(p)
            return {"pin": pin.to_dict(), "project": self.get_project_payload()}

    def update_symbolic(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            sb = int(body["start_bar"])
            eb = int(body["end_bar"])
            notes = None
            if "notes" in body and body["notes"] is not None:
                notes = [
                    NoteEvent(
                        id=str(n.get("id") or f"n-{idx + 1}"),
                        start_tick=int(n["start_tick"])
                        if "start_tick" in n
                        else p.beat_grid.bar_beat_to_tick(int(n["bar"]), float(n.get("beat", 1.0))),
                        duration_ticks=int(n["duration_ticks"])
                        if "duration_ticks" in n
                        else max(1, int(round(float(n["duration_beats"]) * p.data.ppq))),
                        pitch=int(n["pitch"]),
                        velocity=int(n.get("velocity", 96)),
                    )
                    for idx, n in enumerate(body["notes"])
                ]
            lyrics = None
            if "lyrics" in body and body["lyrics"] is not None:
                lyrics = [
                    LyricEvent(
                        start_tick=int(l["start_tick"])
                        if "start_tick" in l
                        else p.beat_grid.bar_beat_to_tick(int(l["bar"]), float(l.get("beat", 1.0))),
                        text=str(l["text"]),
                    )
                    for l in body["lyrics"]
                ]
            digest = p.edit_symbolic(track_id, sb, eb, notes=notes, lyrics=lyrics)
            self._save_project(p)
            return {"notes_artifact": digest, "project": self.get_project_payload()}

    def update_abc(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            raw = body.get("abc")
            abc_text = None if raw is None or not str(raw).strip() else str(raw)
            digest = p.edit_abc(track_id, abc_text)
            self._save_project(p)
            return {"abc_artifact": digest, "project": self.get_project_payload()}

    def update_chords(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            sb = int(body["start_bar"])
            eb = int(body["end_bar"])
            events = [
                ChordEvent(
                    tick=p.beat_grid.bar_beat_to_tick(int(c["bar"]), float(c.get("beat", 1.0))),
                    symbol=str(c["symbol"]),
                )
                for c in body.get("chords", [])
            ]
            conflicts = p.edit_chords(sb, eb, events)
            self._save_project(p)
            return {"chords_set": len(events), "pinned_conflicts": conflicts, "project": self.get_project_payload()}

    def update_sections(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            secs = [Section(str(s["name"]), int(s["start_bar"]), int(s["end_bar"])) for s in body.get("sections", [])]
            p.set_sections(secs)
            self._save_project(p)
            return {"project": self.get_project_payload()}

    def select_take(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            clip = p.select_take(track_id, str(body["clip_id"]), str(body["take_id"]))
            self._save_project(p)
            return {"clip": clip.to_dict(), "project": self.get_project_payload()}

    def split_clip(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            left, right = p.split_clip(track_id, int(body["bar"]))
            self._save_project(p)
            return {"left": left.to_dict(), "right": right.to_dict(), "project": self.get_project_payload()}

    def comp_region(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            take = p.comp_region(
                track_id,
                str(body["source_track_id"]),
                int(body["start_bar"]),
                int(body["end_bar"]),
                start_beat=float(body.get("start_beat", 1.0)),
                end_beat=float(body.get("end_beat", 1.0)),
                crossfade_ms=float(body.get("crossfade_ms", 25.0)),
                gain_db=float(body.get("gain_db", 0.0)),
                pin=bool(body.get("pin", False)),
            )
            self._save_project(p)
            return {"take": take.to_dict(), "project": self.get_project_payload()}

    def copy_region(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            take = p.copy_region(
                str(body.get("source_track_id") or track_id),
                int(body["src_start_bar"]),
                int(body["src_end_bar"]),
                int(body["dest_bar"]),
                target_track_id=track_id,
                crossfade_ms=float(body.get("crossfade_ms", 20.0)),
                gain_db=float(body.get("gain_db", 0.0)),
                pin=bool(body.get("pin", False)),
            )
            self._save_project(p)
            return {"take": take.to_dict(), "project": self.get_project_payload()}

    def generate_ai_layer(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Run ACE-Step 1.5 (repaint in-place, or cover/lego onto a new take track)."""
        with self._lock:
            p = self._sync_from_disk()
            sb = int(body["start_bar"])
            eb = int(body["end_bar"])
            params = dict(body.get("params") or {})
            task_type = str(params.get("task_type", "repaint")).strip().lower()
            prompt = str(body.get("prompt", ""))
            lyrics = str(body.get("lyrics", ""))
            seed = int(body["seed"]) if body.get("seed") is not None else int(time.time() * 1000) % 100000
            crossfade_ms = float(body.get("crossfade_ms", 25.0))
            context_bars = int(body.get("context_bars", 2 if task_type == "repaint" else 0))

            target_tid = track_id
            if bool(body.get("new_track", False)) or task_type in ("cover", "lego"):
                new_tid = str(body.get("new_track_id") or f"{task_type}_{seed}")
                base_tid = new_tid
                n = 2
                while any(t.id == new_tid for t in p.data.tracks):
                    new_tid = f"{base_tid}_{n}"
                    n += 1
                track_name = str(params.get("track_name", "")).strip()
                label = str(body.get("new_track_name") or (
                    f"AI {task_type.title()} {track_name} ({seed})" if track_name else f"AI {task_type.title()} ({seed})"
                ))
                role = track_name.lower() if track_name.lower() in {"drums", "bass", "guitar", "keyboard", "keys", "vocals", "lead_vocal"} else "other"
                if role == "vocals":
                    role = "lead_vocal"
                elif role == "keyboard":
                    role = "keys"
                new_t = p.add_track(new_tid, label, role=role, adapter="inpainter")
                new_t.mix.mute = bool(body.get("mute_new_track", task_type == "cover"))
                if "source_track_id" not in params:
                    params["source_track_id"] = "__active_mix__" if task_type == "lego" else track_id
                target_tid = new_tid

            take = p.inpaint_region(
                target_tid,
                sb,
                eb,
                adapter=str(body.get("adapter", "inpainter")),
                prompt=prompt,
                lyrics=lyrics,
                params=params,
                seed=seed,
                context_bars=context_bars,
                crossfade_ms=crossfade_ms,
            )
            self._save_project(p)
            return {"track_id": target_tid, "take": take.to_dict(), "project": self.get_project_payload()}

    def render_region(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            take = p.render_region(
                track_id,
                int(body["start_bar"]),
                int(body["end_bar"]),
                adapter=body.get("adapter"),
                params=body.get("params"),
                seed=body.get("seed"),
                crossfade_ms=float(body.get("crossfade_ms", 20.0)),
                context_bars=int(body.get("context_bars", 2)),
                lock_timbre=bool(body.get("lock_timbre", False)),
                timbre_params=body.get("timbre_params"),
            )
            self._save_project(p)
            return {"take": take.to_dict(), "project": self.get_project_payload()}

    def inpaint_region(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            take = p.inpaint_region(
                track_id,
                int(body["start_bar"]),
                int(body["end_bar"]),
                adapter=str(body.get("adapter", "inpainter")),
                prompt=str(body.get("prompt", "")),
                lyrics=str(body.get("lyrics", "")),
                params=body.get("params"),
                seed=body.get("seed"),
                context_bars=int(body.get("context_bars", 2)),
                crossfade_ms=float(body.get("crossfade_ms", 20.0)),
                lock_timbre=bool(body.get("lock_timbre", False)),
                timbre_params=body.get("timbre_params"),
            )
            self._save_project(p)
            return {"take": take.to_dict(), "project": self.get_project_payload()}

    def bounce(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            rep = p.bounce(
                start_bar=int(body.get("start_bar", 1)),
                end_bar=int(body["end_bar"]) if body.get("end_bar") is not None else None,
                export_stems=bool(body.get("export_stems", False)),
            )
            out_name = Path(rep["output"]).name
            rep["filename"] = out_name
            rep["download_url"] = f"/api/bounces/{urllib.parse.quote(out_name)}"
            return rep

    def read_bounce_file(self, filename: str) -> tuple[bytes, str]:
        safe_name = Path(filename).name
        if not safe_name or safe_name != filename or "/" in filename or "\\" in filename or ".." in filename:
            raise FileNotFoundError(f"Invalid bounce filename: {filename!r}")
        with self._lock:
            p = self._sync_from_disk()
            target = (p.bounces_dir / safe_name).resolve()
            if not target.is_file() or not target.is_relative_to(p.bounces_dir.resolve()):
                raise FileNotFoundError(f"Bounce file not found: {safe_name!r}")
            ctype = "audio/flac" if target.suffix.lower() == ".flac" else "audio/wav"
            return target.read_bytes(), ctype

    def ingest_audio_bytes(
        self,
        raw_bytes: bytes,
        *,
        filename: str = "upload.wav",
        track_id: str | None = None,
        name: str | None = None,
        role: str = "guitar",
        start_bar: int = 1,
        end_bar: int | None = None,
        pin: bool = True,
        transcribe: bool = False,
        transcriber_backend: str = "dsp",
    ) -> dict[str, Any]:
        if not raw_bytes:
            raise ValueError("Uploaded audio body is empty")
        suffix = Path(filename).suffix.lower() or ".wav"
        if suffix not in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
            raise ValueError(f"Unsupported audio file extension: {suffix!r}")

        stem_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_").lower() or "seed"
        tid = track_id or stem_slug
        display_name = name or Path(filename).stem or tid

        with self._lock:
            p = self._sync_from_disk()
            # Avoid colliding with an existing pinned track ID if auto-generated
            if track_id is None:
                base_tid = tid
                n = 2
                while any(t.id == tid for t in p.data.tracks):
                    tid = f"{base_tid}_{n}"
                    n += 1

            with tempfile.TemporaryDirectory(prefix="daw-web-ingest-") as tmpdir:
                tmp_audio = Path(tmpdir) / f"upload{suffix}"
                tmp_audio.write_bytes(raw_bytes)
                clip = p.ingest_audio_seed(
                    tmp_audio,
                    track_id=tid,
                    name=display_name,
                    role=role,
                    start_bar=start_bar,
                    end_bar=end_bar,
                    pin=pin,
                )
                notes_count = 0
                if transcribe:
                    trans = p.registry.get_analyzer("transcriber")
                    t_res = trans.analyze(
                        AnalyzeRequest(
                            audio_path=tmp_audio,
                            tasks=["beats", "notes"],
                            params={
                                "backend": transcriber_backend,
                                "beat_grid": p.beat_grid,
                                "role": role,
                                "tick_offset": p.beat_grid.bar_to_tick(clip.start_bar),
                            },
                        )
                    )
                    t0, t1 = p.beat_grid.bar_range_to_ticks(clip.start_bar, clip.end_bar)
                    sub_notes = [n for n in t_res.notes if t0 <= n.start_tick < t1]
                    p.edit_symbolic(tid, clip.start_bar, clip.end_bar, notes=sub_notes)
                    notes_count = len(sub_notes)
            self._save_project(p)
            return {"track_id": tid, "clip": clip.to_dict(), "notes_transcribed": notes_count, "project": self.get_project_payload()}

    def plan_region(self, track_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            plan_out = p.plan_region(
                track_id,
                int(body["start_bar"]),
                int(body["end_bar"]),
                adapter=body.get("adapter"),
                params=body.get("params"),
                seed=body.get("seed"),
            )
            self._save_project(p)
            return {"plan": plan_out, "project": self.get_project_payload()}

    def explode_mix(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            rep = p.explode_mix(
                audio_path=body.get("audio_path"),
                source_track_id=body.get("source_track_id"),
                start_bar=int(body.get("start_bar", 1)),
                end_bar=int(body["end_bar"]) if body.get("end_bar") is not None else None,
                separator_params=body.get("separator_params"),
                transcriber_params=body.get("transcriber_params"),
                warp_to_grid_enabled=bool(body.get("warp_to_grid", True)),
                transcribe=bool(body.get("transcribe", True)),
                update_chords=bool(body.get("update_chords", False)),
                mute_source_track=bool(body.get("mute_source_track", True)),
            )
            self._save_project(p)
            return {"report": rep, "project": self.get_project_payload()}

    def list_loras(self) -> dict[str, Any]:
        from daw_instrument.adapter import infer_config_path_from_lora, resolve_default_lora
        from daw_instrument.lora_utils import LYRIC_ENCODER_LORA_SUBDIR, has_lyric_encoder_lora

        repo_root = Path(__file__).resolve().parents[2]
        loras_root = repo_root / "loras"
        loras: list[dict[str, str]] = []
        refs: list[dict[str, str]] = []
        default_path = resolve_default_lora()
        default_name = ""
        priority = {
            "stage5_fi_vocal_xl": 0,
            "stage4_fi_xl": 1,
            "stage4_fi_xl_blend50": 2,
            "stage3_fi_turbo": 3,
            "stage3_fi_xl": 4,
            "stage3_fi_xl_blend50": 5,
            "stage2_xl_super": 6,
            "stage2_turbo_super": 7,
            "stage2_super": 8,
            "stage1_super": 9,
            "stage0_urmp": 10,
        }
        if loras_root.is_dir():
            for cfg in sorted(loras_root.rglob("adapter_config.json")):
                d = cfg.parent
                if d.name == LYRIC_ENCODER_LORA_SUBDIR:
                    continue
                rel = str(d.relative_to(loras_root))
                resolved = str(d.resolve())
                cfg_name = infer_config_path_from_lora(d)
                kind = "2B Turbo" if "turbo" in cfg_name else ("4B XL" if "-xl-" in cfg_name else "2B")
                if has_lyric_encoder_lora(d):
                    kind = f"{kind} • Vocal+LyricEnc"
                if default_path and str(Path(default_path).resolve()) == resolved:
                    default_name = rel
                loras.append({
                    "name": rel,
                    "label": f"{rel} ({kind})",
                    "kind": kind,
                    "config_path": cfg_name,
                    "path": resolved,
                })
            loras.sort(key=lambda item: (priority.get(item["name"], 50), item["name"]))
            for ref in sorted(loras_root.rglob("ref_*.wav")):
                refs.append({"name": ref.stem, "path": str(ref.resolve())})
        return {"loras": loras, "refs": refs, "default_lora": default_name}

    def list_revisions(self) -> dict[str, Any]:
        with self._lock:
            return self._sync_from_disk().list_revisions()

    def get_provenance(
        self,
        *,
        take_id: str | None = None,
        clip_id: str | None = None,
        track_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            return self._sync_from_disk().get_provenance(
                take_id=take_id,
                clip_id=clip_id,
                track_id=track_id,
            )

    def diff_revisions(self, rev_a: int, rev_b: int) -> dict[str, Any]:
        with self._lock:
            return self._sync_from_disk().diff_revisions(rev_a, rev_b)

    def undo(self, steps: int = 1) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            res = p.undo(steps=steps)
            self._manifest_mtime_ns = self._read_mtime_ns()
            return {**res, "project": self.get_project_payload()}

    def redo(self, steps: int = 1) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            res = p.redo(steps=steps)
            self._manifest_mtime_ns = self._read_mtime_ns()
            return {**res, "project": self.get_project_payload()}

    def checkout_revision(self, revision: int) -> dict[str, Any]:
        with self._lock:
            p = self._sync_from_disk()
            res = p.checkout_revision(revision)
            self._manifest_mtime_ns = self._read_mtime_ns()
            return {**res, "project": self.get_project_payload()}


def _make_handler(app: DawWebApp, shutdown_event: threading.Event) -> type[BaseHTTPRequestHandler]:
    class DawRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Keep server stdout/stderr quiet unless DAW_WEB_VERBOSE=1
            if os.environ.get("DAW_WEB_VERBOSE") == "1":
                super().log_message(format, *args)

        def _send_bytes(
            self,
            data: bytes,
            content_type: str,
            status: int = HTTPStatus.OK,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
            self._send_bytes(raw, "application/json; charset=utf-8", status=status)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Request body must be a JSON object")
            return data

        def _handle_error(self, exc: Exception) -> None:
            if isinstance(exc, PinnedRegionError):
                self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.CONFLICT)
            elif isinstance(exc, (KeyError, FileNotFoundError)):
                self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.NOT_FOUND)
            elif isinstance(exc, (ValueError, TypeError, json.JSONDecodeError)):
                self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.BAD_REQUEST)
            elif isinstance(exc, (DawError, WorkerError, RuntimeError)):
                self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            else:
                self._send_json({"error": str(exc), "type": type(exc).__name__}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        def _stream_sse(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                last_rev = app.current_revision()
                self.wfile.write(f"event: revision\ndata: {json.dumps({'revision': last_rev})}\n\n".encode("utf-8"))
                self.wfile.flush()
                while not shutdown_event.is_set():
                    time.sleep(0.75)
                    rev = app.current_revision()
                    if rev != last_rev:
                        last_rev = rev
                        self.wfile.write(f"event: revision\ndata: {json.dumps({'revision': rev})}\n\n".encode("utf-8"))
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            try:
                if path in _STATIC_FILES:
                    fname, ctype = _STATIC_FILES[path]
                    data = (_STATIC_DIR / fname).read_bytes()
                    self._send_bytes(data, ctype)
                    return

                if path == "/api/project":
                    self._send_json(app.get_project_payload())
                    return

                if path == "/api/loras":
                    self._send_json(app.list_loras())
                    return

                if path == "/api/history":
                    self._send_json(app.list_revisions())
                    return

                if path == "/api/provenance":
                    self._send_json(
                        app.get_provenance(
                            take_id=query["take_id"][0] if "take_id" in query else None,
                            clip_id=query["clip_id"][0] if "clip_id" in query else None,
                            track_id=query["track_id"][0] if "track_id" in query else None,
                        )
                    )
                    return

                if path == "/api/diff":
                    rev_a = int(query["from"][0])
                    rev_b = int(query["to"][0])
                    self._send_json(app.diff_revisions(rev_a, rev_b))
                    return

                if path == "/api/events":
                    self._stream_sse()
                    return

                parts = [urllib.parse.unquote(p) for p in path.strip("/").split("/") if p]
                if len(parts) == 3 and parts[0] == "api" and parts[1] == "bounces":
                    data, ctype = app.read_bounce_file(parts[2])
                    self._send_bytes(
                        data,
                        ctype,
                        extra_headers={"Content-Disposition": f'attachment; filename="{Path(parts[2]).name}"'},
                    )
                    return

                if len(parts) == 4 and parts[0] == "api" and parts[1] == "tracks":
                    track_id, sub = parts[2], parts[3]
                    sb = int(query["start_bar"][0]) if "start_bar" in query else 1
                    eb = int(query["end_bar"][0]) if "end_bar" in query else None
                    if sub == "audio":
                        wav_bytes, etag = app.get_track_audio_wav(track_id, start_bar=sb, end_bar=eb)
                        self._send_bytes(wav_bytes, "audio/wav", extra_headers={"ETag": etag})
                        return
                    if sub == "peaks":
                        bins = int(query["bins"][0]) if "bins" in query else 600
                        self._send_json(app.get_track_peaks(track_id, bins=bins, start_bar=sb, end_bar=eb))
                        return
                    if sub == "symbolic":
                        self._send_json(app.get_track_symbolic(track_id))
                        return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            query = urllib.parse.parse_qs(parsed.query)
            try:
                if path == "/api/ingest":
                    length = int(self.headers.get("Content-Length", "0"))
                    raw_audio = self.rfile.read(length) if length > 0 else b""
                    out = app.ingest_audio_bytes(
                        raw_audio,
                        filename=query.get("filename", ["upload.wav"])[0],
                        track_id=query["track_id"][0] if "track_id" in query and query["track_id"][0] else None,
                        name=query["name"][0] if "name" in query and query["name"][0] else None,
                        role=query.get("role", ["guitar"])[0],
                        start_bar=int(query.get("start_bar", ["1"])[0]),
                        end_bar=int(query["end_bar"][0]) if "end_bar" in query and query["end_bar"][0] else None,
                        pin=query.get("pin", ["1"])[0] not in {"0", "false", "False"},
                        transcribe=query.get("transcribe", ["0"])[0] in {"1", "true", "True"},
                        transcriber_backend=query.get("transcriber_backend", ["dsp"])[0],
                    )
                    self._send_json(out, status=HTTPStatus.CREATED)
                    return

                body = self._read_json_body()
                if path == "/api/tracks":
                    self._send_json(app.add_track(body), status=HTTPStatus.CREATED)
                    return
                if path == "/api/explode":
                    self._send_json(app.explode_mix(body))
                    return
                if path == "/api/chords":
                    self._send_json(app.update_chords(body))
                    return
                if path == "/api/sections":
                    self._send_json(app.update_sections(body))
                    return
                if path == "/api/bounce":
                    self._send_json(app.bounce(body))
                    return
                if path == "/api/undo":
                    self._send_json(app.undo(steps=int(body.get("steps", 1))))
                    return
                if path == "/api/redo":
                    self._send_json(app.redo(steps=int(body.get("steps", 1))))
                    return
                if path == "/api/checkout":
                    self._send_json(app.checkout_revision(int(body["revision"])))
                    return

                parts = [urllib.parse.unquote(p) for p in path.strip("/").split("/") if p]
                if len(parts) == 3 and parts[0] == "api" and parts[1] == "bounces":
                    data, ctype = app.read_bounce_file(parts[2])
                    self._send_bytes(
                        data,
                        ctype,
                        extra_headers={"Content-Disposition": f'attachment; filename="{Path(parts[2]).name}"'},
                    )
                    return

                if len(parts) == 4 and parts[0] == "api" and parts[1] == "tracks":
                    track_id, action = parts[2], parts[3]
                    if action == "mix":
                        self._send_json(app.update_mix(track_id, body))
                        return
                    if action == "pin":
                        self._send_json(app.update_pin(track_id, body))
                        return
                    if action == "symbolic":
                        self._send_json(app.update_symbolic(track_id, body))
                        return
                    if action == "guide-preview":
                        wav_bytes = app.render_guide_preview_wav(track_id, body)
                        self._send_bytes(wav_bytes, "audio/wav")
                        return
                    if action == "abc":
                        self._send_json(app.update_abc(track_id, body))
                        return
                    if action == "select-take":
                        self._send_json(app.select_take(track_id, body))
                        return
                    if action == "split":
                        self._send_json(app.split_clip(track_id, body))
                        return
                    if action == "comp":
                        self._send_json(app.comp_region(track_id, body))
                        return
                    if action == "copy-region":
                        self._send_json(app.copy_region(track_id, body))
                        return
                    if action == "ai-layer":
                        self._send_json(app.generate_ai_layer(track_id, body))
                        return
                    if action == "render":
                        self._send_json(app.render_region(track_id, body))
                        return
                    if action == "plan":
                        self._send_json(app.plan_region(track_id, body))
                        return
                    if action == "inpaint":
                        self._send_json(app.inpaint_region(track_id, body))
                        return

                self._send_json({"error": f"Not found: {path}"}, status=HTTPStatus.NOT_FOUND)
            except Exception as exc:  # noqa: BLE001
                self._handle_error(exc)

    return DawRequestHandler


class DawHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        app: DawWebApp,
    ) -> None:
        self.app = app
        self.shutdown_event = threading.Event()
        super().__init__(server_address, _make_handler(app, self.shutdown_event))

    def shutdown(self) -> None:
        self.shutdown_event.set()
        super().shutdown()


def create_server(
    project_path: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    registry: AdapterRegistry | None = None,
    init_if_missing: bool = False,
    name: str = "Untitled",
    bpm: float = 120.0,
    key: str = "C",
    bars: int | None = None,
) -> DawHTTPServer:
    app = DawWebApp(
        project_path,
        registry=registry,
        init_if_missing=init_if_missing,
        name=name,
        bpm=bpm,
        key=key,
        bars=bars,
    )
    return DawHTTPServer((host, port), app)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daw-web", description="Lightweight browser multitrack DAW UI over daw-core")
    parser.add_argument("--project", type=Path, default=Path(os.environ.get("DAW_PROJECT", ".")))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--init-if-missing", action="store_true")
    parser.add_argument("--name", default="Untitled")
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--key", default="C")
    parser.add_argument("--bars", type=int, default=16, help="Initial timeline length in bars when creating a new project")
    args = parser.parse_args(argv)

    server = create_server(
        args.project,
        host=args.host,
        port=args.port,
        init_if_missing=args.init_if_missing,
        name=args.name,
        bpm=args.bpm,
        key=args.key,
        bars=args.bars,
    )
    actual_host, actual_port = server.server_address
    print(f"daw-web serving {args.project} at http://{actual_host}:{actual_port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
