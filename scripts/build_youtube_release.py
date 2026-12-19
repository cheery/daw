"""Build the complete YouTube Full Album Release for Kaikukone — Autonominen Kaaos!

Produces:
  1. `Kaikukone_-_Autonominen_Kaaos_YouTube_1080p.mp4`
       - 1920x1080 @ 24fps H.264 (YouTube optimal yuv420p + faststart)
       - 48 kHz / 320 kbps AAC stereo audio from the mastered album WAV
       - Framed 840x840 album sleeve on left + dynamic active-track highlight panel (libass)
       - Real-time stereo logarithmic audio spectrum visualizer (cyan & crimson bars)
       - Embedded MP4 chapter markers
  2. `youtube_release.md` — copy-paste YouTube Studio title, description (with 00:00 chapters), tags & checklist
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ALBUM_DIR = REPO_ROOT / "albums" / "autonominen_kaaos"
WAV_PATH = ALBUM_DIR / "Kaikukone_-_Autonominen_Kaaos.wav"
BG_PNG = ALBUM_DIR / "youtube_bg.png"
OUT_MP4 = ALBUM_DIR / "Kaikukone_-_Autonominen_Kaaos_YouTube_1080p.mp4"
ASS_PATH = ALBUM_DIR / "tracklist_overlay.ass"
FFMETA_PATH = ALBUM_DIR / "yt_ffmetadata.txt"
GUIDE_MD = ALBUM_DIR / "youtube_release.md"

ARTIST = "Kaikukone"
ALBUM = "Autonominen Kaaos"

# Exact mastered album timestamps from build_album_autonominen_kaaos.py
CHAPTERS: list[dict[str, Any]] = [
    {"num": 1, "title": "Yöhön lentää (Prologi)",                         "start": 0.0,     "end": 21.0,    "dur": "0:19"},
    {"num": 2, "title": "Sunny Synthwave",                                "start": 21.0,    "end": 112.69,  "dur": "1:29"},
    {"num": 3, "title": "Autonominen",                                    "start": 112.69,  "end": 243.46,  "dur": "2:09"},
    {"num": 4, "title": "Paha Kärpänen",                                  "start": 243.46,  "end": 361.06,  "dur": "1:55"},
    {"num": 5, "title": "Auto on punainen",                               "start": 361.06,  "end": 483.56,  "dur": "2:00"},
    {"num": 6, "title": 'Katkarapukonsertto nro 1 ("Mahdoton Pyrstö")',   "start": 483.56,  "end": 594.36,  "dur": "1:48"},
    {"num": 7, "title": "Musta Joulu",                                    "start": 594.36,  "end": 705.15,  "dur": "1:48"},
    {"num": 8, "title": "Nightdrive",                                     "start": 705.15,  "end": 855.44,  "dur": "2:28"},
    {"num": 9, "title": "Hiljainen huone",                                "start": 855.44,  "end": 984.44,  "dur": "2:08"},
]


def fmt_ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60.0
    return f"{h}:{m:02d}:{s:05.2f}"


def fmt_mmss(sec: float) -> str:
    t = int(round(sec))
    return f"{t // 60:02d}:{t % 60:02d}"


def write_ass_overlay(path: Path) -> None:
    """Create crisp dynamic tracklist panel (x=1008..1824, y=302..726) with active-track highlight."""
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        # ASS colors are &HAABBGGRR (reversed RGB!)
        # Dim inactive track: soft cool slate-white (&H00C6B8A8)
        "Style: TrackDim,Lato,25,&H00C8B8A8,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0.6,0,1,0,0,7,0,0,0,1",
        # Active playing track: vivid warm amber-gold (&H0066D4FF) bold!
        "Style: TrackAct,Lato,26,&H0066D4FF,&H00FFFFFF,&H00120B26,&H00000000,1,0,0,0,100,100,0.8,0,1,1.2,0,7,0,0,0,1",
        # Timestamps right-aligned inside panel (Alignment=9 -> top-right)
        "Style: TimeDim,DejaVu Sans Mono,20,&H00A08A78,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,9,0,0,0,1",
        "Style: TimeAct,DejaVu Sans Mono,21,&H00E6F022,&H00FFFFFF,&H00000000,&H00000000,1,0,0,0,100,100,0,0,1,0,0,9,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    y_start = 326
    y_step = 43
    x_left = 1036
    x_right = 1796

    for active_idx, active_ch in enumerate(CHAPTERS):
        t0 = fmt_ass_time(active_ch["start"])
        t1 = fmt_ass_time(active_ch["end"])
        for idx, ch in enumerate(CHAPTERS):
            y = y_start + idx * y_step
            is_act = (idx == active_idx)
            prefix = "▶ " if is_act else "   "
            # Shorten ultra-long track 6 title slightly if needed so it never touches timestamp
            title = ch["title"]
            if len(title) > 42:
                title = 'Katkarapukonsertto ("Mahdoton Pyrstö")'
            txt = f"{prefix}{ch['num']:02d}.  {title}"
            ts = f"{fmt_mmss(ch['start'])}  ({ch['dur']})"

            st_txt = "TrackAct" if is_act else "TrackDim"
            st_ts = "TimeAct" if is_act else "TimeDim"
            lines.append(f"Dialogue: 1,{t0},{t1},{st_txt},,0,0,0,,{{\\pos({x_left},{y})}}{txt}")
            lines.append(f"Dialogue: 1,{t0},{t1},{st_ts},,0,0,0,,{{\\pos({x_right},{y + 3})}}{ts}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ffmetadata(path: Path) -> None:
    lines = [
        ";FFMETADATA1",
        f"title={ARTIST} — {ALBUM} (Full Album)",
        f"artist={ARTIST}",
        f"album={ALBUM}",
        "date=2026",
        "",
    ]
    for ch in CHAPTERS:
        lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={int(round(ch['start'] * 1000))}",
                f"END={int(round(ch['end'] * 1000))}",
                f"title={ch['num']:02d}. {ch['title']}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_youtube_guide(path: Path) -> None:
    chapter_block = "\n".join(f"{fmt_mmss(c['start'])} {c['num']:02d}. {c['title']}" for c in CHAPTERS)
    content = f"""# YouTube-julkaisupaketti: {ARTIST} — {ALBUM}

Valmiit tiedostot ja kopioitavat tekstit YouTube Studioon!

## 1. Ladattavat tiedostot
- **Video (1080p Full HD, 24 fps, 320 kbps AAC, kappalemerkit + live-spektri):**
  `/home/henri/daw/albums/autonominen_kaaos/Kaikukone_-_Autonominen_Kaaos_YouTube_1080p.mp4`
- **Pikkukuva / Custom Thumbnail (1280×720 PNG):**
  `/home/henri/daw/albums/autonominen_kaaos/youtube_thumbnail.png`

---

## 2. Otsikko (Title — kopioi suoraan)
```text
Kaikukone – Autonominen Kaaos (Koko albumi / Full Album 2026)
```

---

## 3. Kuvaus (Description — kopioi suoraan, sisältää YouTube-kappalemerkit!)
```text
Kaikukone – Autonominen Kaaos (2026)
Koko albumi suomeksi (9 raitaa, 16:24) — matka herkästä kamarimusiikkiprologista ja neonsyntikoista täyteen avantgarde-kaaokseen, neljän oktaavin barokkimetalli-katkarapukonserttoon ja lopulta hiljaiseen ilta-indieen.

Kappaleet / Tracklist:
{chapter_block}

Albumin kaikki suomenkieliset vokaalit ja soitinraidat on sävelletty, sovitettu ja tuotettu omalla DAW-työnkululla ja suomen kielen lauluun hienosäädetyllä Stage 5 Dual-LoRA -mallilla (ACE-Step 1.5 XL).

#Kaikukone #AutonominenKaaos #Suomimusiikki #Synthwave #Indie #Barokkimetalli #FullAlbum #AIMusic
```

---

## 4. Tagit (Tags — kopioi YouTube Studion Tagit-kenttään)
```text
Kaikukone, Autonominen Kaaos, koko albumi, full album, suomimusiikki, suomalainen indie, synthwave, suomi synthwave, barokkimetalli, avantgarde, katkarapukonsertto, musta joulu, hiljainen huone, nightdrive, AI music, Finnish music
```

---

## 5. YouTube Studio -asetuslista
- **Luokka (Category):** Musiikki (Music)
- **Kieli (Video language):** Suomi (Finnish)
- **Pikkukuva:** Lataa `youtube_thumbnail.png`
- **Muokattu tai synteettinen sisältö (Altered content):** Suositeltava valita "Kyllä", koska laulut on tuotettu tekoälymallilla (YouTube suosittelee läpinäkyvyyttä synteettisessä musiikissa)
- **Kappalemerkit (Automatic chapters):** Toimivat automaattisesti yllä olevasta kuvauksesta, koska lista alkaa `00:00`:sta ja sisältää 9 aikaleimaa!
"""
    path.write_text(content, encoding="utf-8")


def make_cutout_bg(src_png: Path, dst_png: Path) -> None:
    """Create a 1920x1080 RGBA overlay PNG with a transparent window over the spectrum bay (1028,806,776,144)."""
    from PIL import Image

    img = Image.open(src_png).convert("RGBA")
    px = img.load()
    # Make spectrum bay fully transparent so [spec] shines through from underneath with ZERO -loop 1 buffering!
    for y in range(806, 806 + 144):
        for x in range(1028, 1028 + 776):
            px[x, y] = (0, 0, 0, 0)
    img.save(dst_png)


def main() -> int:
    t0 = time.perf_counter()
    write_ass_overlay(ASS_PATH)
    write_ffmetadata(FFMETA_PATH)
    write_youtube_guide(GUIDE_MD)

    cutout_png = ALBUM_DIR / "youtube_bg_cutout.png"
    make_cutout_bg(BG_PNG, cutout_png)

    # Escape ASS path for ffmpeg filtergraph
    ass_esc = str(ASS_PATH).replace("\\", "\\\\").replace(":", "\\:")

    # ZERO-BUFFER filtergraph (~180 MB peak RAM, NO -loop 1!):
    # [0:a] -> showfreqs (drives exact timestamps/duration) -> pad to 1920x1080 with bay color #070917
    # [1:v] -> single static cutout PNG (1 frame cached once, eof_action=repeat!)
    # overlay -> ass dynamic tracklist -> yuv420p
    vf = (
        f"[0:a]showfreqs=s=776x144:mode=bar:cmode=separate:ascale=cbrt:fscale=log:win_size=2048:averaging=3:"
        f"colors=0x22f0e6|0xff3352,fps=24,"
        f"pad=1920:1080:1028:806:color=0x070917[base];"
        f"[base][1:v]overlay=0:0:eof_action=repeat:format=auto[comp];"
        f"[comp]ass='{ass_esc}',format=yuv420p[vout]"
    )

    import soundfile as sf
    wav_dur = float(sf.info(WAV_PATH).duration)

    cmd = [
        "ffmpeg", "-y",
        "-i", str(WAV_PATH),
        "-i", str(cutout_png),
        "-i", str(FFMETA_PATH),
        "-filter_complex", vf,
        "-map", "[vout]",
        "-map", "0:a",
        "-map_metadata", "2",
        "-map_chapters", "2",
        "-t", f"{wav_dur:.3f}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-tune", "animation",
        "-threads", "4", "-x264-params", "rc-lookahead=12",
        "-g", "48", "-bf", "2",
        "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
        "-movflags", "+faststart",
        str(OUT_MP4),
    ]
    print("=== Rendering YouTube 1080p Full Album Video (Low-RAM Zero-Buffer Mode) ===", flush=True)
    subprocess.run(cmd, check=True)

    FFMETA_PATH.unlink(missing_ok=True)
    cutout_png.unlink(missing_ok=True)
    elapsed = round(time.perf_counter() - t0, 1)
    size_mb = round(OUT_MP4.stat().st_size / (1024 * 1024), 1)
    print(json.dumps({"mp4": str(OUT_MP4), "size_mb": size_mb, "elapsed_sec": elapsed}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
