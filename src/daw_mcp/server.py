"""MCP JSON-RPC 2.0 stdio server exposing daw-core to LLM collaborators."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from daw_adapters import default_registry
from daw_core import AnalyzeRequest, ChordEvent, LyricEvent, NoteEvent, Project, Section, WorkerError
from daw_core.graph import load_abc_score, load_symbolic_lane
from daw_core.schema import DawError

PROTOCOL_VERSION = "2024-11-05"


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "project_status",
        "description": "Inspect project grid, tracks, pins, clips, staleness, and available adapters.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "add_track",
        "description": "Create a new track in the project.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "name"],
            "properties": {
                "track_id": {"type": "string"},
                "name": {"type": "string"},
                "role": {"type": "string", "default": "other"},
                "adapter": {"type": "string", "default": "builtin_synth"},
            },
        },
    },
    {
        "name": "set_sections",
        "description": "Define song sections on the master grid (e.g., Intro, Verse, Chorus).",
        "inputSchema": {
            "type": "object",
            "required": ["sections"],
            "properties": {
                "sections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["name", "start_bar", "end_bar"],
                        "properties": {
                            "name": {"type": "string"},
                            "start_bar": {"type": "integer", "minimum": 1},
                            "end_bar": {"type": "integer", "minimum": 2},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "set_track_mix",
        "description": "Update non-destructive mix parameters (gain_db, pan, mute, solo) on a track.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id"],
            "properties": {
                "track_id": {"type": "string"},
                "gain_db": {"type": "number"},
                "pan": {"type": "number", "minimum": -1.0, "maximum": 1.0},
                "mute": {"type": "boolean"},
                "solo": {"type": "boolean"},
            },
        },
    },
    {
        "name": "ingest_seed",
        "description": "Ingest a recorded audio lick/sample onto the beat grid, attach as audio_anchor identity, optionally transcribe, and pin.",
        "inputSchema": {
            "type": "object",
            "required": ["audio_path"],
            "properties": {
                "audio_path": {"type": "string"},
                "track_id": {"type": "string", "default": "seed"},
                "name": {"type": "string", "default": "Seed"},
                "role": {"type": "string", "default": "guitar"},
                "start_bar": {"type": "integer", "minimum": 1, "default": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "pin": {"type": "boolean", "default": True},
                "prompt": {"type": "string", "default": ""},
                "transcribe": {"type": "boolean", "default": False},
                "transcriber_params": {"type": "object"},
            },
        },
    },
    {
        "name": "extrapolate",
        "description": "Extrapolate a full draft arrangement across [start_bar, end_bar) (e.g., via YuE2) as either a symbolic plan or rendered audio.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_bar": {"type": "integer", "minimum": 1, "default": 1},
                "end_bar": {"type": "integer", "minimum": 2, "default": 17},
                "track_id": {"type": "string", "default": "draft_mix"},
                "name": {"type": "string", "default": "Draft Mix"},
                "role": {"type": "string", "default": "other"},
                "adapter": {"type": "string", "default": "yue2"},
                "style": {"type": "string"},
                "lyrics": {"type": "string"},
                "seed": {"type": "integer"},
                "plan_only": {"type": "boolean", "default": False},
                "params": {"type": "object"},
            },
        },
    },
    {
        "name": "set_pin",
        "description": "Pin (lock) a half-open bar range [start_bar, end_bar) on a track.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "lock_audio": {"type": "boolean", "default": True},
                "lock_symbolic": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "unpin",
        "description": "Remove or trim pin masks overlapping [start_bar, end_bar) on a track.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
            },
        },
    },
    {
        "name": "edit_chords",
        "description": "Replace master chords in [start_bar, end_bar) and recompute downstream staleness.",
        "inputSchema": {
            "type": "object",
            "required": ["start_bar", "end_bar", "chords"],
            "properties": {
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "chords": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["bar", "symbol"],
                        "properties": {
                            "bar": {"type": "integer", "minimum": 1},
                            "beat": {"type": "number", "default": 1.0},
                            "symbol": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "edit_symbolic",
        "description": "Edit notes and/or lyrics inside [start_bar, end_bar) on a track (respects symbolic pins).",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "notes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["id", "bar", "duration_beats", "pitch"],
                        "properties": {
                            "id": {"type": "string"},
                            "bar": {"type": "integer", "minimum": 1},
                            "beat": {"type": "number", "default": 1.0},
                            "duration_beats": {"type": "number", "exclusiveMinimum": 0},
                            "pitch": {"type": "integer", "minimum": 0, "maximum": 127},
                            "velocity": {"type": "integer", "minimum": 1, "maximum": 127, "default": 96},
                        },
                    },
                },
                "lyrics": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["bar", "text"],
                        "properties": {
                            "bar": {"type": "integer", "minimum": 1},
                            "beat": {"type": "number", "default": 1.0},
                            "text": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "plan_region",
        "description": "Request a symbolic ABC plan (score.abc) for a track without rendering audio yet.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "adapter": {"type": "string"},
                "seed": {"type": "integer"},
                "params": {"type": "object"},
            },
        },
    },
    {
        "name": "edit_abc",
        "description": "Store, replace, or clear (null) a track's ABC score artifact (respects symbolic pins).",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "abc"],
            "properties": {
                "track_id": {"type": "string"},
                "abc": {"type": ["string", "null"]},
                "start_bar": {"type": "integer", "minimum": 1, "default": 1},
                "end_bar": {"type": "integer", "minimum": 2},
            },
        },
    },
    {
        "name": "render_region",
        "description": "Render [start_bar, end_bar) on a track using its adapter (refuses audio-pinned regions).",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "adapter": {"type": "string"},
                "seed": {"type": "integer"},
                "params": {"type": "object"},
                "context_bars": {"type": "integer", "minimum": 0, "default": 2},
                "lock_timbre": {"type": "boolean", "default": False},
                "timbre_params": {"type": "object"},
            },
        },
    },
    {
        "name": "inpaint_region",
        "description": "Locally regenerate [start_bar, end_bar) with pre/post-roll and sibling stem context (optional timbre locking).",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "adapter": {"type": "string", "default": "inpainter"},
                "prompt": {"type": "string", "default": ""},
                "lyrics": {"type": "string", "default": ""},
                "seed": {"type": "integer"},
                "params": {"type": "object"},
                "context_bars": {"type": "integer", "minimum": 0, "default": 2},
                "crossfade_ms": {"type": "number", "default": 20.0},
                "lock_timbre": {"type": "boolean", "default": False},
                "timbre_params": {"type": "object"},
            },
        },
    },
    {
        "name": "lock_timbre",
        "description": "Match timbre/voice identity of [start_bar, end_bar) on a track to its audio_anchor clip.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "start_bar", "end_bar"],
            "properties": {
                "track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "adapter": {"type": "string", "default": "timbre_locker"},
                "anchor_audio_path": {"type": "string"},
                "params": {"type": "object"},
                "crossfade_ms": {"type": "number", "default": 20.0},
            },
        },
    },
    {
        "name": "select_take",
        "description": "Switch the active take of a clip non-destructively.",
        "inputSchema": {
            "type": "object",
            "required": ["track_id", "clip_id", "take_id"],
            "properties": {
                "track_id": {"type": "string"},
                "clip_id": {"type": "string"},
                "take_id": {"type": "string"},
            },
        },
    },
    {
        "name": "explode_mix",
        "description": "Split a draft mix (track or audio file) into beat-aligned stem tracks, symbolic lanes, and timbre anchors while preserving pinned seed bars.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "audio_path": {"type": "string"},
                "source_track_id": {"type": "string"},
                "start_bar": {"type": "integer", "minimum": 1, "default": 1},
                "end_bar": {"type": "integer", "minimum": 2},
                "separator_params": {"type": "object"},
                "transcriber_params": {"type": "object"},
                "warp_to_grid": {"type": "boolean", "default": True},
                "transcribe": {"type": "boolean", "default": True},
                "update_chords": {"type": "boolean", "default": False},
                "mute_source_track": {"type": "boolean", "default": True},
            },
        },
    },
    {
        "name": "bounce_mix",
        "description": "Render a beat-aligned stereo mix (and optional stems) for listening.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "start_bar": {"type": "integer", "default": 1},
                "end_bar": {"type": "integer"},
                "export_stems": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "export_abc",
        "description": "Project master chords and optional Vocal/Ins tracks into YuE2-native ABC notation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "vocal_track_id": {"type": "string"},
                "ins_track_id": {"type": "string"},
                "start_bar": {"type": "integer", "default": 1},
                "end_bar": {"type": "integer"},
            },
        },
    },
    {
        "name": "list_revisions",
        "description": "List all saved immutable project revisions and undo/redo availability.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "diff_revisions",
        "description": "Compute a structured musical diff (grid, chords, tracks, pins, clips, symbolic) between two saved revisions.",
        "inputSchema": {
            "type": "object",
            "required": ["rev_a", "rev_b"],
            "properties": {
                "rev_a": {"type": "integer", "minimum": 1},
                "rev_b": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "name": "undo",
        "description": "Non-destructively undo one or more saved project revisions.",
        "inputSchema": {
            "type": "object",
            "properties": {"steps": {"type": "integer", "minimum": 1, "default": 1}},
        },
    },
    {
        "name": "redo",
        "description": "Non-destructively redo one or more undone project revisions.",
        "inputSchema": {
            "type": "object",
            "properties": {"steps": {"type": "integer", "minimum": 1, "default": 1}},
        },
    },
    {
        "name": "checkout_revision",
        "description": "Restore a specific saved project revision non-destructively.",
        "inputSchema": {
            "type": "object",
            "required": ["revision"],
            "properties": {"revision": {"type": "integer", "minimum": 1}},
        },
    },
    {
        "name": "copy_region",
        "description": "Copy rendered audio horizontally on the same track or across tracks to a new bar position, with crossfade and full provenance lineage.",
        "inputSchema": {
            "type": "object",
            "required": ["source_track_id", "src_start_bar", "src_end_bar", "dest_bar"],
            "properties": {
                "source_track_id": {"type": "string"},
                "src_start_bar": {"type": "integer", "minimum": 1},
                "src_end_bar": {"type": "integer", "minimum": 2},
                "dest_bar": {"type": "integer", "minimum": 1},
                "target_track_id": {"type": "string"},
                "crossfade_ms": {"type": "number", "minimum": 0, "default": 20.0},
                "gain_db": {"type": "number", "default": 0.0},
                "pin": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "get_provenance",
        "description": "Inspect full origin/lineage provenance (producer, model, LoRA, inputs, parameters, ancestors) for a take, clip, track, or the entire project.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "take_id": {"type": "string"},
                "clip_id": {"type": "string"},
                "track_id": {"type": "string"},
            },
        },
    },
]


class DawMCPServer:
    """In-process MCP JSON-RPC 2.0 handler over a single daw Project."""

    def __init__(self, project: Project) -> None:
        self.project = project

    def _list_resources(self) -> list[dict[str, Any]]:
        resources: list[dict[str, Any]] = [
            {
                "uri": "daw://project/overview",
                "name": "Project Overview",
                "mimeType": "application/json",
                "description": "Grid, tracks, pins, clips, and staleness summary.",
            },
            {
                "uri": "daw://project/chords",
                "name": "Master Chords",
                "mimeType": "application/json",
                "description": "Master chord progression by tick and bar/beat.",
            },
            {
                "uri": "daw://project/takes",
                "name": "Project Takes",
                "mimeType": "application/json",
                "description": "All immutable takes with adapters, seeds, parent lineage, provenance, and audio metrics for A/B comparison.",
            },
            {
                "uri": "daw://project/provenance",
                "name": "Project Provenance",
                "mimeType": "application/json",
                "description": "Full project provenance graph covering tracks, identities, symbolic lanes, clips, takes, and bounces.",
            },
        ]
        for track in self.project.data.tracks:
            resources.append(
                {
                    "uri": f"daw://track/{track.id}/symbolic",
                    "name": f"Track {track.name} Symbolic Lane",
                    "mimeType": "application/json",
                    "description": f"Notes and lyrics for track {track.id}.",
                }
            )
            resources.append(
                {
                    "uri": f"daw://track/{track.id}/abc",
                    "name": f"Track {track.name} ABC Score",
                    "mimeType": "text/plain",
                    "description": f"Stored ABC score plan for track {track.id} (empty if unset).",
                }
            )
        return resources

    def _read_resource(self, uri: str) -> dict[str, Any]:
        if uri == "daw://project/overview":
            text = json.dumps(self.project.status(), indent=2)
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": text}]}
        if uri == "daw://project/chords":
            rows = []
            for c in self.project.data.grid.chords:
                bar, beat = self.project.beat_grid.tick_to_bar_beat(c.tick)
                rows.append({"bar": bar, "beat": beat, "tick": c.tick, "symbol": c.symbol})
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(rows, indent=2)}]}
        if uri == "daw://project/takes":
            takes_dict = {tid: t.to_dict() for tid, t in self.project.data.takes.items()}
            return {"contents": [{"uri": uri, "mimeType": "application/json", "text": json.dumps(takes_dict, indent=2)}]}
        if uri == "daw://project/provenance":
            return {
                "contents": [
                    {
                        "uri": uri,
                        "mimeType": "application/json",
                        "text": json.dumps(self.project.get_provenance(), indent=2, ensure_ascii=False),
                    }
                ]
            }
        if uri.startswith("daw://track/") and uri.endswith("/symbolic"):
            track_id = uri[len("daw://track/") : -len("/symbolic")]
            track = self.project.data.get_track(track_id)
            lane = load_symbolic_lane(track, self.project.store)
            return {
                "contents": [
                    {"uri": uri, "mimeType": "application/json", "text": json.dumps(lane.to_dict(), indent=2)}
                ]
            }
        if uri.startswith("daw://track/") and uri.endswith("/abc"):
            track_id = uri[len("daw://track/") : -len("/abc")]
            track = self.project.data.get_track(track_id)
            abc_text = load_abc_score(track, self.project.store) or ""
            return {
                "contents": [
                    {"uri": uri, "mimeType": "text/plain", "text": abc_text}
                ]
            }
        raise KeyError(f"Unknown resource URI: {uri!r}")

    def _call_tool(self, name: str, args: dict[str, Any]) -> Any:
        p = self.project
        if name == "project_status":
            return p.status()
        if name == "add_track":
            t = p.add_track(args["track_id"], args["name"], role=args.get("role", "other"), adapter=args.get("adapter", "builtin_synth"))
            p.save()
            return t.to_dict()
        if name == "set_sections":
            secs = [Section(str(s["name"]), int(s["start_bar"]), int(s["end_bar"])) for s in args["sections"]]
            p.set_sections(secs)
            p.save()
            return {"sections": [s.to_dict() for s in p.data.grid.sections]}
        if name == "set_track_mix":
            mix = p.set_track_mix(
                args["track_id"],
                gain_db=args.get("gain_db"),
                pan=args.get("pan"),
                mute=args.get("mute"),
                solo=args.get("solo"),
            )
            p.save()
            return {"track_id": args["track_id"], "mix": mix.to_dict()}
        if name == "ingest_seed":
            clip = p.ingest_audio_seed(
                args["audio_path"],
                track_id=str(args.get("track_id", "seed")),
                name=str(args.get("name", "Seed")),
                role=str(args.get("role", "guitar")),
                start_bar=int(args.get("start_bar", 1)),
                end_bar=int(args["end_bar"]) if args.get("end_bar") is not None else None,
                pin=bool(args.get("pin", True)),
                prompt=str(args.get("prompt", "")),
            )
            notes_count = 0
            if bool(args.get("transcribe", False)):
                trans = p.registry.get_analyzer("transcriber")
                t_res = trans.analyze(
                    AnalyzeRequest(
                        audio_path=Path(args["audio_path"]),
                        tasks=["beats", "notes"],
                        params={
                            **dict(args.get("transcriber_params") or {}),
                            "beat_grid": p.beat_grid,
                            "role": str(args.get("role", "guitar")),
                            "tick_offset": p.beat_grid.bar_to_tick(clip.start_bar),
                        },
                    )
                )
                t0, t1 = p.beat_grid.bar_range_to_ticks(clip.start_bar, clip.end_bar)
                sub_notes = [n for n in t_res.notes if t0 <= n.start_tick < t1]
                p.edit_symbolic(str(args.get("track_id", "seed")), clip.start_bar, clip.end_bar, notes=sub_notes)
                notes_count = len(sub_notes)
            p.save()
            return {"clip": clip.to_dict(), "notes_transcribed": notes_count}
        if name == "extrapolate":
            out = p.extrapolate(
                start_bar=int(args.get("start_bar", 1)),
                end_bar=int(args.get("end_bar", 17)),
                track_id=str(args.get("track_id", "draft_mix")),
                name=str(args.get("name", "Draft Mix")),
                role=str(args.get("role", "other")),
                adapter=str(args.get("adapter", "yue2")),
                style=args.get("style"),
                lyrics=args.get("lyrics"),
                params=args.get("params"),
                seed=args.get("seed"),
                plan_only=bool(args.get("plan_only", False)),
            )
            p.save()
            return out
        if name == "set_pin":
            pin = p.set_pin(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                lock_audio=bool(args.get("lock_audio", True)),
                lock_symbolic=bool(args.get("lock_symbolic", True)),
            )
            p.save()
            return pin.to_dict()
        if name == "unpin":
            removed = p.unpin(args["track_id"], int(args["start_bar"]), int(args["end_bar"]))
            p.save()
            return {"unpinned": removed}
        if name == "edit_chords":
            events = [
                ChordEvent(
                    tick=p.beat_grid.bar_beat_to_tick(int(c["bar"]), float(c.get("beat", 1.0))),
                    symbol=str(c["symbol"]),
                )
                for c in args["chords"]
            ]
            conflicts = p.edit_chords(int(args["start_bar"]), int(args["end_bar"]), events)
            p.save()
            return {"chords_set": len(events), "pinned_conflicts": conflicts, "status": p.status()}
        if name == "edit_symbolic":
            notes = None
            if "notes" in args and args["notes"] is not None:
                notes = [
                    NoteEvent(
                        id=str(n["id"]),
                        start_tick=p.beat_grid.bar_beat_to_tick(int(n["bar"]), float(n.get("beat", 1.0))),
                        duration_ticks=int(round(float(n["duration_beats"]) * p.data.ppq)),
                        pitch=int(n["pitch"]),
                        velocity=int(n.get("velocity", 96)),
                    )
                    for n in args["notes"]
                ]
            lyrics = None
            if "lyrics" in args and args["lyrics"] is not None:
                lyrics = [
                    LyricEvent(
                        start_tick=p.beat_grid.bar_beat_to_tick(int(l["bar"]), float(l.get("beat", 1.0))),
                        text=str(l["text"]),
                    )
                    for l in args["lyrics"]
                ]
            digest = p.edit_symbolic(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                notes=notes,
                lyrics=lyrics,
            )
            p.save()
            return {"notes_artifact": digest, "status": p.status()}
        if name == "plan_region":
            plan_out = p.plan_region(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                adapter=args.get("adapter"),
                params=args.get("params"),
                seed=args.get("seed"),
            )
            p.save()
            return plan_out
        if name == "edit_abc":
            digest = p.edit_abc(
                args["track_id"],
                args["abc"],
                start_bar=int(args.get("start_bar", 1)),
                end_bar=int(args["end_bar"]) if args.get("end_bar") is not None else None,
            )
            p.save()
            return {"track_id": args["track_id"], "abc_artifact": digest, "status": p.status()}
        if name == "render_region":
            take = p.render_region(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                adapter=args.get("adapter"),
                params=args.get("params"),
                seed=args.get("seed"),
                context_bars=int(args.get("context_bars", 2)),
                lock_timbre=bool(args.get("lock_timbre", False)),
                timbre_params=args.get("timbre_params"),
            )
            p.save()
            return take.to_dict()
        if name == "inpaint_region":
            take = p.inpaint_region(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                adapter=str(args.get("adapter", "inpainter")),
                prompt=str(args.get("prompt", "")),
                lyrics=str(args.get("lyrics", "")),
                params=args.get("params"),
                seed=args.get("seed"),
                context_bars=int(args.get("context_bars", 2)),
                crossfade_ms=float(args.get("crossfade_ms", 20.0)),
                lock_timbre=bool(args.get("lock_timbre", False)),
                timbre_params=args.get("timbre_params"),
            )
            p.save()
            return take.to_dict()
        if name == "lock_timbre":
            take = p.lock_timbre(
                args["track_id"],
                int(args["start_bar"]),
                int(args["end_bar"]),
                adapter=str(args.get("adapter", "timbre_locker")),
                anchor_audio_path=args.get("anchor_audio_path"),
                params=args.get("params"),
                crossfade_ms=float(args.get("crossfade_ms", 20.0)),
            )
            p.save()
            return take.to_dict()
        if name == "select_take":
            clip = p.select_take(args["track_id"], args["clip_id"], args["take_id"])
            p.save()
            return clip.to_dict()
        if name == "explode_mix":
            report = p.explode_mix(
                audio_path=args.get("audio_path"),
                source_track_id=args.get("source_track_id"),
                start_bar=int(args.get("start_bar", 1)),
                end_bar=int(args["end_bar"]) if args.get("end_bar") is not None else None,
                separator_params=args.get("separator_params"),
                transcriber_params=args.get("transcriber_params"),
                warp_to_grid_enabled=bool(args.get("warp_to_grid", True)),
                transcribe=bool(args.get("transcribe", True)),
                update_chords=bool(args.get("update_chords", False)),
                mute_source_track=bool(args.get("mute_source_track", True)),
            )
            p.save()
            return report
        if name == "bounce_mix":
            return p.bounce(
                start_bar=int(args.get("start_bar", 1)),
                end_bar=args.get("end_bar"),
                export_stems=bool(args.get("export_stems", False)),
            )
        if name == "export_abc":
            return {
                "abc": p.export_abc(
                    vocal_track_id=args.get("vocal_track_id"),
                    ins_track_id=args.get("ins_track_id"),
                    start_bar=int(args.get("start_bar", 1)),
                    end_bar=args.get("end_bar"),
                )
            }
        if name == "list_revisions":
            return p.list_revisions()
        if name == "diff_revisions":
            return p.diff_revisions(int(args["rev_a"]), int(args["rev_b"]))
        if name == "undo":
            res = p.undo(steps=int(args.get("steps", 1)))
            return {**res, "status": p.status()}
        if name == "redo":
            res = p.redo(steps=int(args.get("steps", 1)))
            return {**res, "status": p.status()}
        if name == "checkout_revision":
            res = p.checkout_revision(int(args["revision"]))
            return {**res, "status": p.status()}
        if name == "copy_region":
            take = p.copy_region(
                str(args["source_track_id"]),
                int(args["src_start_bar"]),
                int(args["src_end_bar"]),
                int(args["dest_bar"]),
                target_track_id=args.get("target_track_id"),
                crossfade_ms=float(args.get("crossfade_ms", 20.0)),
                gain_db=float(args.get("gain_db", 0.0)),
                pin=bool(args.get("pin", False)),
            )
            p.save()
            return take.to_dict()
        if name == "get_provenance":
            return p.get_provenance(
                take_id=args.get("take_id"),
                clip_id=args.get("clip_id"),
                track_id=args.get("track_id"),
            )
        raise KeyError(f"Unknown tool: {name!r}")

    def handle_message(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        # Notifications have no id and expect no reply
        if req_id is None:
            return None

        try:
            if method == "initialize":
                result: Any = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {"name": "daw-mcp", "version": "0.1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_DEFINITIONS}
            elif method == "tools/call":
                tool_name = params["name"]
                tool_args = params.get("arguments") or {}
                try:
                    out = self._call_tool(tool_name, tool_args)
                    result = {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    }
                except (DawError, FileNotFoundError, KeyError, TypeError, ValueError, WorkerError) as exc:
                    result = {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc), "type": type(exc).__name__})}],
                        "isError": True,
                    }
            elif method == "resources/list":
                result = {"resources": self._list_resources()}
            elif method == "resources/read":
                result = self._read_resource(params["uri"])
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:  # noqa: BLE001
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def serve_stdio(
    project_path: Path,
    *,
    init_if_missing: bool = False,
    name: str = "Untitled",
    bpm: float = 120.0,
    key: str = "C",
) -> int:
    reg = default_registry()
    if init_if_missing and not (project_path / "project.json").is_file():
        proj = Project.init(project_path, name=name, bpm=bpm, key=key, registry=reg)
    else:
        proj = Project.open(project_path, registry=reg)
    server = DawMCPServer(proj)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        reply = server.handle_message(msg)
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="daw-mcp", description="MCP stdio server for a daw project")
    parser.add_argument("--project", type=Path, default=Path(os.environ.get("DAW_PROJECT", ".")))
    parser.add_argument("--init-if-missing", action="store_true", help="Initialize a new project if project.json is absent")
    parser.add_argument("--name", default="Untitled")
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--key", default="C")
    args = parser.parse_args(argv)
    return serve_stdio(
        args.project,
        init_if_missing=args.init_if_missing,
        name=args.name,
        bpm=args.bpm,
        key=args.key,
    )


if __name__ == "__main__":
    raise SystemExit(main())
