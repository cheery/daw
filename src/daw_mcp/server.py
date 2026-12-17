"""MCP JSON-RPC 2.0 stdio server exposing daw-core to LLM collaborators."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from daw_adapters import default_registry
from daw_core import ChordEvent, LyricEvent, NoteEvent, Project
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
                except (DawError, KeyError, ValueError) as exc:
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


def serve_stdio(project_path: Path) -> int:
    proj = Project.open(project_path, registry=default_registry())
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
    args = parser.parse_args(argv)
    return serve_stdio(args.project)


if __name__ == "__main__":
    raise SystemExit(main())
