"""CLI client for daw-core projects."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from daw_adapters import default_registry
from daw_core import ChordEvent, Project, Section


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
    c.add_argument("--bars", type=int, default=None, help="Initial timeline length in bars (e.g. 16 or 32)")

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

    c = sub.add_parser("plan", help="Request a symbolic plan (score.abc) for a track without rendering audio")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--adapter", default=None)
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--style", default=None)
    c.add_argument("--lyrics", default=None)
    c.add_argument("--cot", choices=["full", "melody"], default=None)

    c = sub.add_parser("abc", help="Inspect, replace, or clear a track's stored ABC plan")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--set-file", type=Path, default=None)
    c.add_argument("--clear", action="store_true")

    c = sub.add_parser("render", help="Render a bar range on a track using its adapter")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--adapter", default=None)
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--style", default=None)
    c.add_argument("--lyrics", default=None)
    c.add_argument("--cot", choices=["full", "melody", "off"], default=None)
    c.add_argument("--context-bars", type=int, default=2)
    c.add_argument("--lock-timbre", action="store_true")
    c.add_argument("--timbre-backend", default="auto", choices=["auto", "seed_vc", "rvc", "dsp"])

    c = sub.add_parser("inpaint", help="Locally regenerate [start_bar, end_bar) with pre/post-roll and sibling stem context")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--adapter", default="inpainter")
    c.add_argument("--backend", default="auto", choices=["auto", "ace_step", "vampnet", "dsp"])
    c.add_argument("--prompt", default="")
    c.add_argument("--lyrics", default="")
    c.add_argument("--seed", type=int, default=None)
    c.add_argument("--context-bars", type=int, default=2)
    c.add_argument("--crossfade-ms", type=float, default=20.0)
    c.add_argument("--lock-timbre", action="store_true")
    c.add_argument("--timbre-backend", default="auto", choices=["auto", "seed_vc", "rvc", "dsp"])

    c = sub.add_parser("lock-timbre", help="Match timbre of [start_bar, end_bar) to the track's identity anchor")
    c.add_argument("project", type=Path)
    c.add_argument("--track", required=True)
    c.add_argument("--start-bar", type=int, required=True)
    c.add_argument("--end-bar", type=int, required=True)
    c.add_argument("--adapter", default="timbre_locker")
    c.add_argument("--backend", default="auto", choices=["auto", "seed_vc", "rvc", "dsp"])
    c.add_argument("--anchor", type=Path, default=None)
    c.add_argument("--crossfade-ms", type=float, default=20.0)

    c = sub.add_parser("explode", help="Split a mix into beat-aligned stems, symbolic lanes, and timbre anchors")
    c.add_argument("project", type=Path)
    c.add_argument("--audio", type=Path, default=None, help="External stereo mix file to explode")
    c.add_argument("--source-track", default=None, help="Existing project track ID to explode")
    c.add_argument("--start-bar", type=int, default=1)
    c.add_argument("--end-bar", type=int, default=None)
    c.add_argument("--separator-backend", default="auto", choices=["auto", "audio_separator", "demucs", "dsp"])
    c.add_argument("--transcriber-backend", default="auto", choices=["auto", "basic_pitch", "sheetsage", "yourmt3", "dsp"])
    c.add_argument("--no-warp", action="store_true")
    c.add_argument("--no-transcribe", action="store_true")
    c.add_argument("--update-chords", action="store_true")
    c.add_argument("--keep-source-unmuted", action="store_true")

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

    c = sub.add_parser("history", help="List saved immutable project revisions and undo/redo state")
    c.add_argument("project", type=Path)

    c = sub.add_parser("diff", help="Show structured musical diff between two saved revisions")
    c.add_argument("project", type=Path)
    c.add_argument("rev_a", type=int)
    c.add_argument("rev_b", type=int)

    c = sub.add_parser("undo", help="Undo one or more saved project revisions")
    c.add_argument("project", type=Path)
    c.add_argument("--steps", type=int, default=1)

    c = sub.add_parser("redo", help="Redo one or more undone project revisions")
    c.add_argument("project", type=Path)
    c.add_argument("--steps", type=int, default=1)

    c = sub.add_parser("checkout", help="Restore a specific saved revision non-destructively")
    c.add_argument("project", type=Path)
    c.add_argument("revision", type=int)

    c = sub.add_parser("provenance", help="Inspect origin/lineage provenance for a take, clip, track, or entire project")
    c.add_argument("project", type=Path)
    c.add_argument("--take", default=None, help="Trace full lineage of a specific take ID")
    c.add_argument("--clip", default=None, help="Inspect provenance of a specific clip ID")
    c.add_argument("--track", default=None, help="Inspect provenance of a track (identity, symbolic, clips)")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    reg = default_registry()

    if args.cmd == "init":
        proj = Project.init(args.project, name=args.name, bpm=args.bpm, key=args.key, registry=reg)
        if args.bars and args.bars >= 1:
            proj.set_sections([Section(name="Main", start_bar=1, end_bar=int(args.bars) + 1)])
            proj.save()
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
    elif args.cmd == "plan":
        params = {}
        if args.style is not None:
            params["style"] = args.style
        if args.lyrics is not None:
            params["lyrics"] = args.lyrics
        if args.cot is not None:
            params["cot"] = args.cot
        result = proj.plan_region(
            args.track,
            args.start_bar,
            args.end_bar,
            adapter=args.adapter,
            params=params or None,
            seed=args.seed,
        )
        proj.save()
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "abc":
        if args.clear:
            proj.edit_abc(args.track, None)
            proj.save()
            print(json.dumps({"track_id": args.track, "abc_artifact": None}, indent=2))
        elif args.set_file is not None:
            digest = proj.edit_abc(args.track, args.set_file.read_text(encoding="utf-8"))
            proj.save()
            print(json.dumps({"track_id": args.track, "abc_artifact": digest}, indent=2))
        else:
            abc_text = proj.get_abc(args.track)
            if abc_text is not None:
                sys.stdout.write(abc_text)
    elif args.cmd == "render":
        params = {}
        if args.style is not None:
            params["style"] = args.style
        if args.lyrics is not None:
            params["lyrics"] = args.lyrics
        if args.cot is not None:
            params["cot"] = args.cot
        take = proj.render_region(
            args.track,
            args.start_bar,
            args.end_bar,
            adapter=args.adapter,
            params=params or None,
            seed=args.seed,
            context_bars=args.context_bars,
            lock_timbre=args.lock_timbre,
            timbre_params={"backend": args.timbre_backend} if args.lock_timbre else None,
        )
        proj.save()
        print(json.dumps(take.to_dict(), indent=2))
    elif args.cmd == "inpaint":
        take = proj.inpaint_region(
            args.track,
            args.start_bar,
            args.end_bar,
            adapter=args.adapter,
            prompt=args.prompt,
            lyrics=args.lyrics,
            params={"backend": args.backend},
            seed=args.seed,
            context_bars=args.context_bars,
            crossfade_ms=args.crossfade_ms,
            lock_timbre=args.lock_timbre,
            timbre_params={"backend": args.timbre_backend} if args.lock_timbre else None,
        )
        proj.save()
        print(json.dumps(take.to_dict(), indent=2))
    elif args.cmd == "lock-timbre":
        take = proj.lock_timbre(
            args.track,
            args.start_bar,
            args.end_bar,
            adapter=args.adapter,
            anchor_audio_path=args.anchor,
            params={"backend": args.backend},
            crossfade_ms=args.crossfade_ms,
        )
        proj.save()
        print(json.dumps(take.to_dict(), indent=2))
    elif args.cmd == "explode":
        report = proj.explode_mix(
            audio_path=args.audio,
            source_track_id=args.source_track,
            start_bar=args.start_bar,
            end_bar=args.end_bar,
            separator_params={"backend": args.separator_backend},
            transcriber_params={"backend": args.transcriber_backend},
            warp_to_grid_enabled=not args.no_warp,
            transcribe=not args.no_transcribe,
            update_chords=args.update_chords,
            mute_source_track=not args.keep_source_unmuted,
        )
        proj.save()
        print(json.dumps(report, indent=2))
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
    elif args.cmd == "history":
        print(json.dumps(proj.list_revisions(), indent=2))
    elif args.cmd == "diff":
        print(json.dumps(proj.diff_revisions(args.rev_a, args.rev_b), indent=2))
    elif args.cmd == "undo":
        print(json.dumps(proj.undo(steps=args.steps), indent=2))
    elif args.cmd == "redo":
        print(json.dumps(proj.redo(steps=args.steps), indent=2))
    elif args.cmd == "checkout":
        print(json.dumps(proj.checkout_revision(args.revision), indent=2))
    elif args.cmd == "provenance":
        print(
            json.dumps(
                proj.get_provenance(take_id=args.take, clip_id=args.clip, track_id=args.track),
                indent=2,
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
