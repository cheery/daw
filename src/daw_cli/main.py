"""CLI client for daw-core projects."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from daw_adapters import default_registry
from daw_core import ChordEvent, Project


def _parse_chord_spec(project: Project, spec: str) -> list[ChordEvent]:
    """Parse space-separated `bar:symbol` or `bar.beat:symbol` pairs (e.g. '1:C 2:Am 3.3:G7')."""
    events: list[ChordEvent] = []
    for item in spec.split():
        pos, sym = item.split(":", 1)
        if "." in pos:
            bar_s, beat_s = pos.split(".", 1)
            tick = project.beat_grid.bar_beat_to_tick(int(bar_s), float(beat_s))
        else:
            tick = project.beat_grid.bar_to_tick(int(pos))
        events.append(ChordEvent(tick=tick, symbol=sym))
    return events


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="daw", description="Modular hybrid generative DAW CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("init", help="Initialize a new .daw project directory")
    c.add_argument("project", type=Path)
    c.add_argument("--name", default="Untitled")
    c.add_argument("--bpm", type=float, default=120.0)
    c.add_argument("--key", default="C")

    c = sub.add_parser("status", help="Show project overview, pins, clips, and staleness")
    c.add_argument("project", type=Path)

    c = sub.add_parser("add-track", help="Add a track to the project")
    c.add_argument("project", type=Path)
    c.add_argument("--id", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--role", default="other")
    c.add_argument("--adapter", default="builtin_synth")

    c = sub.add_parser("ingest", help="Ingest an audio lick/sample onto the beat grid and pin it")
    c.add_argument("project", type=Path)
    c.add_argument("audio", type=Path)
    c.add_argument("--track", default="seed")
    c.add_argument("--name", default="Seed")
    c.add_argument("--role", default="guitar")
    c.add_argument("--start-bar", type=int, default=1)
    c.add_argument("--end-bar", type=int, default=None)
    c.add_argument("--no-pin", action="store_true")

    c = sub.add_parser("pin", help="Pin or unpin a bar range on a track")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--unlock", action="store_true")

    c = sub.add_parser("chords", help="Set master chords for a bar range (e.g. '1:C 2:Am 3:F 4:G')")
    c.add_argument("project", type=Path)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--spec", required=True)

    c = sub.add_parser("render", help="Render a bar range on a track using its adapter")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--adapter", default=None)
    c.add_argument("--seed", type=int, default=None)

    c = sub.add_parser("bounce", help="Mix active takes to a stereo audio file")
    c.add_argument("project", type=Path)
    c.add_argument("--output", type=Path, default=None)
    c.add_argument("--start-bar", type=int, default=1)
    c.add_argument("--end-bar", type=int, default=None)
    c.add_argument("--stems", action="store_true")

    c = sub.add_parser("export-abc", help="Export native YuE2 ABC score from project")
    c.add_argument("project", type=Path)
    c.add_argument("--vocal-track", default=None)
    c.add_argument("--ins-track", default=None)
    c.add_argument("--start-bar", type=int, default=1)
    c.add_argument("--end-bar", type=int, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = default_registry()

    if args.cmd == "init":
        proj = Project.init(args.project, name=args.name, bpm=args.bpm, key=args.key, registry=reg)
        print(json.dumps(proj.status(), indent=2))
        return 0

    proj = Project.open(args.project, registry=reg)

    if args.cmd == "status":
        print(json.dumps(proj.status(), indent=2))
    elif args.cmd == "add-track":
        track = proj.add_track(args.id, args.name, role=args.role, adapter=args.adapter)
        proj.save()
        print(json.dumps(track.to_dict(), indent=2))
    elif args.cmd == "ingest":
        clip = proj.ingest_audio_seed(
            args.audio,
            track_id=args.track,
            name=args.name,
            role=args.role,
            start_bar=args.start_bar,
            end_bar=args.end_bar,
            pin=not args.no_pin,
        )
        proj.save()
        print(json.dumps(clip.to_dict(), indent=2))
    elif args.cmd == "pin":
        if args.unlock:
            removed = proj.unpin(args.track, args.start_bar, args.end_bar)
            proj.save()
            print(json.dumps({"unpinned": removed}))
        else:
            pin = proj.set_pin(args.track, args.start_bar, args.end_bar)
            proj.save()
            print(json.dumps(pin.to_dict(), indent=2))
    elif args.cmd == "chords":
        events = _parse_chord_spec(proj, args.spec)
        conflicts = proj.edit_chords(args.start_bar, args.end_bar, events)
        proj.save()
        print(json.dumps({"chords_set": len(events), "pinned_conflicts": conflicts}, indent=2))
    elif args.cmd == "render":
        take = proj.render_region(
            args.track,
            args.start_bar,
            args.end_bar,
            adapter=args.adapter,
            seed=args.seed,
        )
        proj.save()
        print(json.dumps(take.to_dict(), indent=2))
    elif args.cmd == "bounce":
        report = proj.bounce(
            output_path=args.output,
            start_bar=args.start_bar,
            end_bar=args.end_bar,
            export_stems=args.stems,
        )
        print(json.dumps(report, indent=2))
    elif args.cmd == "export-abc":
        sys.stdout.write(
            proj.export_abc(
                vocal_track_id=args.vocal_track,
                ins_track_id=args.ins_track,
                start_bar=args.start_bar,
                end_bar=args.end_bar,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
