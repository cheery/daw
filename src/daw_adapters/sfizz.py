"""Deterministic MIDI -> 48 kHz stereo audio generator via sfizz_render (SFZ) or FluidSynth (SF2)."""
from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from daw_core.audio import fit_to_samples
from daw_core.grid import BeatGrid
from daw_core.protocols import GenerateRequest, RenderResult
from daw_core.schema import NoteEvent, TempoEvent
from daw_core.store import read_audio_file

from .builtin_synth import BuiltinSynthAdapter

_DEFAULT_SF2_CANDIDATES = (
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
    Path("/usr/share/sounds/sf2/TimGM6mb.sf2"),
    Path("/usr/share/soundfonts/default.sf2"),
    Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
)

_ROLE_GM_PROGRAMS: dict[str, tuple[int, int]] = {
    # role -> (midi_channel, gm_program_0_indexed)
    "keys": (0, 0),            # Acoustic Grand Piano
    "guitar": (0, 27),         # Electric Guitar (clean)
    "bass": (0, 33),           # Electric Bass (finger)
    "strings": (0, 48),        # String Ensemble 1
    "lead_vocal": (0, 52),     # Choir Aahs
    "backing_vocal": (0, 53),  # Voice Oohs
    "brass": (0, 61),          # Brass Section
    "synth": (0, 81),          # Lead 2 (sawtooth)
    "drums": (9, 0),           # GM Percussion channel 10 (0-indexed 9)
    "other": (0, 0),
}


def _encode_vlq(value: int) -> bytes:
    """Encode a non-negative integer as MIDI Variable-Length Quantity."""
    v = max(0, int(value))
    out = [v & 0x7F]
    v >>= 7
    while v > 0:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.reverse()
    return bytes(out)


def write_midi_file(
    path: Path | str,
    notes: list[NoteEvent],
    *,
    ppq: int = 960,
    tempo_events: list[TempoEvent] | None = None,
    start_tick: int = 0,
    end_tick: int | None = None,
    channel: int = 0,
    program: int = 0,
) -> bytes:
    """Write a deterministic Standard MIDI File (SMF Format 0) for notes in [start_tick, end_tick)."""
    ch = max(0, min(15, int(channel)))
    prog = max(0, min(127, int(program)))
    tempos = sorted(tempo_events or [TempoEvent(0, 120.0)], key=lambda e: e.tick)

    # Events: (rel_tick, sort_priority, raw_bytes)
    # Priority: 0 = meta tempo, 1 = program change, 2 = note off, 3 = note on
    events: list[tuple[int, int, bytes]] = []

    # Active tempo at start_tick + any tempo changes inside [start_tick, end_tick)
    prior_tempos = [t for t in tempos if t.tick <= start_tick]
    active_bpm = prior_tempos[-1].bpm if prior_tempos else tempos[0].bpm
    us_per_quarter = max(1, int(round(60_000_000.0 / active_bpm)))
    events.append((0, 0, b"\xFF\x51\x03" + us_per_quarter.to_bytes(3, "big")))
    for te in tempos:
        if te.tick > start_tick and (end_tick is None or te.tick < end_tick):
            us = max(1, int(round(60_000_000.0 / te.bpm)))
            events.append((te.tick - start_tick, 0, b"\xFF\x51\x03" + us.to_bytes(3, "big")))

    # Program change at tick 0 (skip on GM drum channel 9 unless explicit)
    if ch != 9:
        events.append((0, 1, bytes([0xC0 | ch, prog])))

    for n in notes:
        n_start = max(start_tick, n.start_tick)
        n_end = min(end_tick, n.end_tick) if end_tick is not None else n.end_tick
        if n_end <= n_start:
            continue
        rel_on = n_start - start_tick
        rel_off = n_end - start_tick
        pitch = max(0, min(127, int(n.pitch)))
        vel = max(1, min(127, int(n.velocity)))
        events.append((rel_on, 3, bytes([0x90 | ch, pitch, vel])))
        events.append((rel_off, 2, bytes([0x80 | ch, pitch, 0])))

    events.sort(key=lambda item: (item[0], item[1]))

    track_buf = bytearray()
    last_tick = 0
    for tick, _, payload in events:
        delta = max(0, tick - last_tick)
        track_buf.extend(_encode_vlq(delta))
        track_buf.extend(payload)
        last_tick = tick

    # Pad End-of-Track to end_tick if specified so renderers preserve trailing silence
    if end_tick is not None and end_tick > start_tick:
        tail_delta = max(0, (end_tick - start_tick) - last_tick)
    else:
        tail_delta = 0
    track_buf.extend(_encode_vlq(tail_delta))
    track_buf.extend(b"\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, int(ppq))
    track_chunk = b"MTrk" + struct.pack(">I", len(track_buf)) + bytes(track_buf)
    midi_bytes = header + track_chunk
    Path(path).write_bytes(midi_bytes)
    return midi_bytes


def resolve_default_sf2(explicit: Path | str | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    env_sf2 = os.environ.get("FLUIDSYNTH_SF2")
    if env_sf2:
        return Path(env_sf2)
    for cand in _DEFAULT_SF2_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def resolve_default_sfz(explicit: Path | str | None = None) -> Path | None:
    if explicit is not None:
        return Path(explicit)
    env_sfz = os.environ.get("SFIZZ_SFZ")
    if env_sfz:
        return Path(env_sfz)
    return None


class SfizzAdapter:
    """Deterministic MIDI -> 48 kHz stereo renderer via `sfizz_render` (SFZ) or `fluidsynth` (SF2)."""

    name = "sfizz"
    requires_gpu = False

    def __init__(
        self,
        *,
        sfizz_bin: str | Path | None = None,
        fluidsynth_bin: str | Path | None = None,
        default_sfz: Path | str | None = None,
        default_sf2: Path | str | None = None,
        backend: str = "auto",
        allow_builtin_fallback: bool = False,
    ) -> None:
        self.sfizz_bin = str(sfizz_bin) if sfizz_bin is not None else None
        self.fluidsynth_bin = str(fluidsynth_bin) if fluidsynth_bin is not None else None
        self.default_sfz = resolve_default_sfz(default_sfz)
        self.default_sf2 = resolve_default_sf2(default_sf2)
        self.backend = backend
        self.allow_builtin_fallback = allow_builtin_fallback

    def _find_sfizz(self) -> str | None:
        if self.sfizz_bin:
            return self.sfizz_bin if Path(self.sfizz_bin).exists() or shutil.which(self.sfizz_bin) else None
        return shutil.which("sfizz_render")

    def _find_fluidsynth(self) -> str | None:
        if self.fluidsynth_bin:
            return self.fluidsynth_bin if Path(self.fluidsynth_bin).exists() or shutil.which(self.fluidsynth_bin) else None
        return shutil.which("fluidsynth")

    def generate(self, req: GenerateRequest) -> RenderResult:
        beat_grid = BeatGrid(req.grid, req.ppq, req.sample_rate)
        t0, t1 = beat_grid.bar_range_to_ticks(req.start_bar, req.end_bar)

        default_ch, default_prog = _ROLE_GM_PROGRAMS.get(req.role, (0, 0))
        channel = int(req.params.get("channel", default_ch))
        program = int(req.params.get("program", default_prog))
        gain = float(req.params.get("gain", 0.8))

        raw_patch = req.params.get("patch") or req.identity.patch
        patch_path = Path(raw_patch) if raw_patch else None

        requested_backend = str(req.params.get("backend", self.backend))
        allow_fallback = bool(req.params.get("allow_builtin_fallback", self.allow_builtin_fallback))

        sfizz_exe = self._find_sfizz()
        fluidsynth_exe = self._find_fluidsynth()

        chosen = requested_backend
        chosen_patch: Path | None = patch_path

        if chosen == "auto":
            if patch_path is not None and patch_path.suffix.lower() == ".sfz" and sfizz_exe:
                chosen = "sfizz"
            elif patch_path is not None and patch_path.suffix.lower() in {".sf2", ".sf3"} and fluidsynth_exe:
                chosen = "fluidsynth"
            elif sfizz_exe and (patch_path or self.default_sfz):
                chosen = "sfizz"
                chosen_patch = patch_path or self.default_sfz
            elif fluidsynth_exe and (patch_path or self.default_sf2):
                chosen = "fluidsynth"
                chosen_patch = patch_path or self.default_sf2
            elif allow_fallback:
                chosen = "builtin_fallback"
            else:
                raise RuntimeError(
                    "Neither `sfizz_render` (with an .sfz patch) nor `fluidsynth` (with an .sf2 soundfont) "
                    "is available. Install `sfizz` or `fluidsynth` (system package), configure patch/SFIZZ_SFZ/FLUIDSYNTH_SF2, "
                    "or pass backend='builtin_fallback' / allow_builtin_fallback=True for zero-dependency CPU tests."
                )

        if chosen == "builtin_fallback":
            fb = BuiltinSynthAdapter().generate(req)
            return RenderResult(
                audio=fb.audio,
                sample_rate=fb.sample_rate,
                adapter=self.name,
                params={**fb.params, "backend": "builtin_fallback", "program": program, "channel": channel},
                seed=req.seed,
                extra_artifacts={"backend": "builtin_fallback"},
            )

        if chosen == "sfizz":
            if not sfizz_exe:
                raise RuntimeError("`sfizz_render` binary not found in PATH")
            chosen_patch = chosen_patch or self.default_sfz
            if chosen_patch is None or not chosen_patch.is_file():
                raise FileNotFoundError(f"SFZ instrument file not found: {chosen_patch}")
        elif chosen == "fluidsynth":
            if not fluidsynth_exe:
                raise RuntimeError("`fluidsynth` binary not found in PATH")
            chosen_patch = chosen_patch or self.default_sf2
            if chosen_patch is None or not chosen_patch.is_file():
                raise FileNotFoundError(f"SoundFont (.sf2) file not found: {chosen_patch}")
        else:
            raise ValueError(f"Unsupported sfizz backend: {chosen!r}")

        with tempfile.TemporaryDirectory(prefix="daw-sfizz-") as tmpdir:
            tmp = Path(tmpdir)
            mid_path = tmp / "region.mid"
            wav_path = tmp / "out.wav"
            midi_bytes = write_midi_file(
                mid_path,
                req.notes,
                ppq=req.ppq,
                tempo_events=req.grid.tempo_events,
                start_tick=t0,
                end_tick=t1,
                channel=channel,
                program=program,
            )

            if chosen == "sfizz":
                cmd = [
                    str(sfizz_exe),
                    "--sfz",
                    str(chosen_patch),
                    "--midi",
                    str(mid_path),
                    "--wav",
                    str(wav_path),
                    "--samplerate",
                    str(req.sample_rate),
                ]
            else:
                cmd = [
                    str(fluidsynth_exe),
                    "-ni",
                    "-g",
                    f"{gain:.3f}",
                    "-r",
                    str(req.sample_rate),
                    "-F",
                    str(wav_path),
                    str(chosen_patch),
                    str(mid_path),
                ]

            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"{chosen} failed with exit code {proc.returncode}:\n{proc.stderr.strip() or proc.stdout.strip()}"
                )
            if not wav_path.is_file():
                raise RuntimeError(f"{chosen} completed without producing {wav_path}")

            audio, sr = read_audio_file(wav_path, target_sr=req.sample_rate)
            fitted = fit_to_samples(audio, req.duration_samples)
            return RenderResult(
                audio=fitted,
                sample_rate=sr,
                adapter=self.name,
                params={
                    "backend": chosen,
                    "patch": str(chosen_patch),
                    "channel": channel,
                    "program": program,
                    "notes_count": len(req.notes),
                },
                seed=req.seed,
                extra_artifacts={"midi_bytes_len": len(midi_bytes), "backend": chosen, "patch": str(chosen_patch)},
            )
