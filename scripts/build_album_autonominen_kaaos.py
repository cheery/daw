"""Build the continuous mastered album: Kaikukone — Autonominen Kaaos (9 Stage 5 tracks).

Features:
  - ITU-R BS.1770 integrated LUFS loudness measurement & musical album loudness matching
  - Transparent soft-knee peak protection (-1.0 dBFS ceiling) & click-free edge micro-fades
  - Tailored breathing gaps between tracks
  - Exports: WAV (48kHz/24-bit), FLAC (embedded cover + chapters), MP3 (320kbps + ID3v2 cover + chapters),
    M4A (256kbps AAC + cover + chapters), standard .cue sheet, and human-readable tracklist.txt
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
ALBUM_DIR = REPO_ROOT / "albums" / "autonominen_kaaos"
SR = 48000

ARTIST = "Kaikukone"
ALBUM = "Autonominen Kaaos"
YEAR = "2026"
GENRE = "Finnish Avant-Synth / Indie / Baroque Metal"
BASE_NAME = "Kaikukone_-_Autonominen_Kaaos"

TRACKS: list[dict[str, Any]] = [
    {
        "num": 1,
        "title": "Yöhön lentää (Prologi)",
        "path": REPO_ROOT / "projects/demonstration.daw/bounces/demonstration_stage5_master.wav",
        "target_lufs": -15.5,
        "gap_after_sec": 1.8,
    },
    {
        "num": 2,
        "title": "Sunny Synthwave",
        "path": REPO_ROOT / "projects/sunny_synthwave_starter.daw/bounces/sunny_synthwave_starter_stage5_master.wav",
        "target_lufs": -14.5,
        "gap_after_sec": 2.2,
    },
    {
        "num": 3,
        "title": "Autonominen",
        "path": REPO_ROOT / "projects/autonominen_v4_stage5.daw/bounces/autonominen_v4_stage5_master.wav",
        "target_lufs": -14.5,
        "gap_after_sec": 2.2,
    },
    {
        "num": 4,
        "title": "Paha Kärpänen",
        "path": REPO_ROOT / "projects/karpanen_v2_stage5.daw/bounces/karpanen_v2_stage5_master.wav",
        "target_lufs": -14.2,
        "gap_after_sec": 2.4,
    },
    {
        "num": 5,
        "title": "Auto on punainen",
        "path": REPO_ROOT / "projects/auto_on_punainen_v2_stage5.daw/bounces/auto_on_punainen_v2_stage5_master.wav",
        "target_lufs": -14.5,
        "gap_after_sec": 2.5,
    },
    {
        "num": 6,
        "title": 'Katkarapukonsertto nro 1 ("Mahdoton Pyrstö")',
        "path": REPO_ROOT / "projects/katkarapukonsertto_v1.daw/bounces/katkarapukonsertto_v1_master.wav",
        "target_lufs": -14.3,
        "gap_after_sec": 2.8,
    },
    {
        "num": 7,
        "title": "Musta Joulu",
        "path": REPO_ROOT / "projects/musta_joulu_v7_stage5.daw/bounces/musta_joulu_v7_stage5_master.wav",
        "target_lufs": -14.5,
        "gap_after_sec": 2.4,
    },
    {
        "num": 8,
        "title": "Nightdrive",
        "path": REPO_ROOT / "projects/nightdrive_v5_stage5.daw/bounces/nightdrive_v5_stage5_master.wav",
        "target_lufs": -14.8,
        "gap_after_sec": 2.6,
    },
    {
        "num": 9,
        "title": "Hiljainen huone",
        "path": REPO_ROOT / "projects/hiljainen_huone_v1.daw/bounces/hiljainen_huone_v1_master.wav",
        "target_lufs": -15.2,
        "gap_after_sec": 1.0,
    },
]


def measure_integrated_lufs(wav_path: Path) -> float:
    proc = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(wav_path), "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    matches = re.findall(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", proc.stderr)
    if not matches:
        raise RuntimeError(f"Could not parse LUFS for {wav_path}")
    return float(matches[-1])


def soft_limit(audio: np.ndarray, ceiling: float = 0.8913) -> np.ndarray:
    """Transparent soft-knee peak limiter keeping peaks <= -1.0 dBFS."""
    peak = float(np.max(np.abs(audio)))
    if peak <= ceiling:
        return audio
    knee = 0.78
    out = audio.copy()
    mag = np.abs(out)
    mask = mag > knee
    if np.any(mask):
        sign = np.sign(out[mask])
        over = (mag[mask] - knee) / max(1e-6, ceiling - knee)
        out[mask] = sign * (knee + (ceiling - knee) * np.tanh(over))
    return np.clip(out, -ceiling, ceiling)


def fmt_mmss(sec: float) -> str:
    total = int(round(sec))
    return f"{total // 60:02d}:{total % 60:02d}"


def fmt_cue_time(sec: float) -> str:
    # MM:SS:FF where FF is 75 frames/sec
    frames_total = int(round(sec * 75.0))
    ff = frames_total % 75
    s_total = frames_total // 75
    mm = s_total // 60
    ss = s_total % 60
    return f"{mm:02d}:{ss:02d}:{ff:02d}"


def main() -> int:
    ALBUM_DIR.mkdir(parents=True, exist_ok=True)
    cover_svg = ALBUM_DIR / "cover.svg"
    cover_png = ALBUM_DIR / "cover.png"

    # Re-render cover.svg -> cover.png (2048x2048) to ensure it's up to date
    if cover_svg.exists():
        subprocess.run(
            ["inkscape", str(cover_svg), "--export-type=png", f"--export-filename={cover_png}", "-w", "2048", "-h", "2048"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    chunks: list[np.ndarray] = []
    chapters: list[dict[str, Any]] = []
    cursor_samples = 0

    print(f"=== Mastering Album: {ARTIST} — {ALBUM} ===\n", flush=True)
    for t in TRACKS:
        p: Path = t["path"]
        if not p.exists():
            raise FileNotFoundError(f"Missing track: {p}")
        lufs_in = measure_integrated_lufs(p)
        gain_db = float(t["target_lufs"]) - lufs_in
        # Keep gain adjustment musical & bounded
        gain_db = max(-8.0, min(8.0, gain_db))

        data, sr = sf.read(p, dtype="float32")
        if sr != SR:
            raise ValueError(f"Unexpected SR {sr} in {p} (expected {SR})")
        if data.ndim == 1:
            data = np.stack([data, data], axis=1)

        data = data * float(10.0 ** (gain_db / 20.0))
        data = soft_limit(data, ceiling=0.8913)

        # Clean micro-fades (15ms in, 35ms out) to guarantee zero clicks
        fi = min(int(0.015 * SR), len(data) // 4)
        fo = min(int(0.035 * SR), len(data) // 4)
        if fi > 0:
            data[:fi] *= np.linspace(0.0, 1.0, fi, dtype=np.float32)[:, None]
        if fo > 0:
            data[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

        start_sec = cursor_samples / SR
        dur_sec = len(data) / SR
        end_sec = start_sec + dur_sec

        chapters.append(
            {
                "num": t["num"],
                "title": t["title"],
                "start_sec": start_sec,
                "end_sec": end_sec,
                "dur_sec": dur_sec,
                "in_lufs": round(lufs_in, 2),
                "gain_db": round(gain_db, 2),
                "target_lufs": t["target_lufs"],
            }
        )
        chunks.append(data)
        cursor_samples += len(data)

        gap_n = int(round(float(t["gap_after_sec"]) * SR))
        if gap_n > 0:
            chunks.append(np.zeros((gap_n, 2), dtype=np.float32))
            cursor_samples += gap_n

        print(
            f"  {t['num']:02d}. {fmt_mmss(start_sec)}  {t['title']:46s}  ({fmt_mmss(dur_sec)})  "
            f"in={lufs_in:6.1f} LUFS  gain={gain_db:+5.2f} dB",
            flush=True,
        )

    full_audio = np.concatenate(chunks, axis=0)
    total_sec = len(full_audio) / SR
    peak_dbfs = 20.0 * np.log10(float(np.max(np.abs(full_audio))) + 1e-12)

    out_wav = ALBUM_DIR / f"{BASE_NAME}.wav"
    out_flac = ALBUM_DIR / f"{BASE_NAME}.flac"
    out_mp3 = ALBUM_DIR / f"{BASE_NAME}.mp3"
    out_m4a = ALBUM_DIR / f"{BASE_NAME}.m4a"
    out_cue = ALBUM_DIR / f"{BASE_NAME}.cue"
    out_txt = ALBUM_DIR / "tracklist.txt"
    ffmeta_path = ALBUM_DIR / "ffmetadata.txt"

    sf.write(out_wav, full_audio, SR, subtype="PCM_24")
    album_lufs = measure_integrated_lufs(out_wav)

    # Write FFMETADATA1 with album tags + chapter markers
    meta_lines = [
        ";FFMETADATA1",
        f"title={ALBUM}",
        f"artist={ARTIST}",
        f"album={ALBUM}",
        f"album_artist={ARTIST}",
        f"date={YEAR}",
        f"genre={GENRE}",
        "comment=Produced with ACE-Step 1.5 XL Stage 5 Dual-LoRA Finnish Vocal Pipeline",
        "",
    ]
    for ch in chapters:
        meta_lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(round(ch['start_sec'] * 1000))}",
                f"END={int(round(ch['end_sec'] * 1000))}",
                f"title={ch['num']:02d}. {ch['title']}",
                "",
            ]
        )
    ffmeta_path.write_text("\n".join(meta_lines), encoding="utf-8")

    # 1. MP3 (320 kbps CBR + embedded ID3v2 cover + ID3v2 chapters)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(out_wav),
            "-i", str(cover_png),
            "-i", str(ffmeta_path),
            "-map", "0:a", "-map", "1:v", "-map_metadata", "2", "-map_chapters", "2",
            "-c:a", "libmp3lame", "-b:a", "320k",
            "-c:v", "mjpeg", "-q:v", "2",
            "-id3v2_version", "3",
            "-metadata:s:v", "title=Album cover",
            "-metadata:s:v", "comment=Cover (front)",
            "-disposition:v", "attached_pic",
            str(out_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 2. FLAC (24-bit lossless + embedded PNG cover + chapters)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(out_wav),
            "-i", str(cover_png),
            "-i", str(ffmeta_path),
            "-map", "0:a", "-map", "1:v", "-map_metadata", "2", "-map_chapters", "2",
            "-c:a", "flac", "-compression_level", "8",
            "-c:v", "png",
            "-disposition:v", "attached_pic",
            str(out_flac),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # 3. M4A (256 kbps AAC + embedded PNG cover + native MP4 chapters)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(out_wav),
            "-i", str(cover_png),
            "-i", str(ffmeta_path),
            "-map", "0:a", "-map", "1:v", "-map_metadata", "2", "-map_chapters", "2",
            "-c:a", "aac", "-b:a", "256k",
            "-c:v", "png",
            "-disposition:v", "attached_pic",
            str(out_m4a),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Write standard CUE sheet
    cue_lines = [
        f'REM GENRE "{GENRE}"',
        f"REM DATE {YEAR}",
        f'PERFORMER "{ARTIST}"',
        f'TITLE "{ALBUM}"',
        f'FILE "{out_wav.name}" WAVE',
    ]
    for ch in chapters:
        safe_title = ch["title"].replace('"', "'")
        cue_lines.extend(
            [
                f"  TRACK {ch['num']:02d} AUDIO",
                f'    TITLE "{safe_title}"',
                f'    PERFORMER "{ARTIST}"',
                f"    INDEX 01 {fmt_cue_time(ch['start_sec'])}",
            ]
        )
    out_cue.write_text("\n".join(cue_lines) + "\n", encoding="utf-8")

    # Write human-readable tracklist.txt
    txt_lines = [
        f"{ARTIST} — {ALBUM} ({YEAR})",
        f"Kesto: {fmt_mmss(total_sec)}  |  Integrated Loudness: {album_lufs:.1f} LUFS  |  Peak: {peak_dbfs:.2f} dBFS",
        "=" * 74,
    ]
    for ch in chapters:
        txt_lines.append(f"{ch['num']:02d}. [{fmt_mmss(ch['start_sec'])}]  {ch['title']}  ({fmt_mmss(ch['dur_sec'])})")
    out_txt.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    ffmeta_path.unlink(missing_ok=True)

    summary = {
        "artist": ARTIST,
        "album": ALBUM,
        "total_duration": fmt_mmss(total_sec),
        "total_sec": round(total_sec, 2),
        "integrated_lufs": round(album_lufs, 2),
        "peak_dbfs": round(peak_dbfs, 2),
        "files": {
            "mp3": str(out_mp3),
            "flac": str(out_flac),
            "m4a": str(out_m4a),
            "wav": str(out_wav),
            "cue": str(out_cue),
            "tracklist": str(out_txt),
            "cover_svg": str(cover_svg),
            "cover_png": str(cover_png),
        },
        "chapters": chapters,
    }
    print("\n=== ALBUM BUILD COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
