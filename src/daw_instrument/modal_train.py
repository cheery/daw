#!/usr/bin/env python3
"""Modal.com GPU training pipeline for `daw-instrument` Stage 0 (ACE-Step 1.5 LoRA Super-Instrument).

Usage (from `/home/henri/daw` with `modal` installed and authenticated via `modal setup`):
  1. Download ACE-Step 1.5 base weights + URMP solo stems (skipping .mp4 videos) onto persistent Volume:
       modal run src/daw_instrument/modal_train.py --stage setup
  2. Precompute 25 Hz VAE + condition encoder tensors (once, cached on Volume):
       modal run src/daw_instrument/modal_train.py --stage preprocess
  3. Train LoRA on A100-40GB + render Stage 0 ear-test audio at epochs 0, 10, 25, 50:
       modal run src/daw_instrument/modal_train.py --stage train --epochs 50
  4. Download trained LoRA + ear-test renders locally for Intel Arc XPU testing:
       modal volume get daw-instrument-vol runs/stage0/final/adapter ./loras/stage0_urmp
       modal volume get daw-instrument-vol runs/stage0/eval_audio ./loras/stage0_eval_audio

All 3 stages can also be chained with `--stage all`.
"""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "daw-instrument-stage0"
VOLUME_NAME = "daw-instrument-vol"
VOL_MOUNT = "/vol"
ACESTEP_ROOT = "/opt/ACE-Step-1.5"
DRYAD_DOI_API = "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.ng3r749"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libsndfile1", "curl", "pigz")
    .pip_install(
        "torch==2.6.0",
        "torchaudio==2.6.0",
        "numpy>=1.26,<2.3",
        "soundfile",
        "scipy",
        "peft>=0.14.0",
        "transformers>=4.51.0,<5.0.0",
        "diffusers>=0.32.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.27.0",
        "einops",
        "loguru",
        "PyWavelets",
        "vector-quantize-pytorch",
        "pydantic",
        "pyyaml",
        "pyarrow",
        "tqdm",
    )
    .run_commands(
        f"git clone --depth 1 https://github.com/ace-step/ACE-Step-1.5.git {ACESTEP_ROOT}",
        f"pip install --no-deps -e {ACESTEP_ROOT}",
    )
    .env({"PYTHONPATH": f"/app/src:{ACESTEP_ROOT}", "HF_HOME": f"{VOL_MOUNT}/hf_cache"})
    .add_local_dir("src/daw_core", remote_path="/app/src/daw_core")
    .add_local_dir("src/daw_instrument", remote_path="/app/src/daw_instrument")
)


def _resolve_dryad_urmp_download_url() -> str:
    """Resolve the direct download URL for URMP `Dataset.tar.gz` via Dryad's public v2 REST API."""
    req = urllib.request.Request(DRYAD_DOI_API, headers={"Accept": "application/json", "User-Agent": "daw-instrument/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        ds = json.loads(resp.read().decode("utf-8"))
    ver_href = ds["_links"]["stash:version"]["href"]
    ver_url = ver_href if ver_href.startswith("http") else f"https://datadryad.org{ver_href}"
    req2 = urllib.request.Request(f"{ver_url}/files", headers={"Accept": "application/json", "User-Agent": "daw-instrument/0.1"})
    with urllib.request.urlopen(req2, timeout=30) as resp2:
        files_data = json.loads(resp2.read().decode("utf-8"))
    for fobj in files_data.get("_embedded", {}).get("stash:files", []):
        if fobj.get("path", "").lower().endswith(".tar.gz"):
            dl_href = fobj["_links"]["stash:download"]["href"]
            return dl_href if dl_href.startswith("http") else f"https://datadryad.org{dl_href}"
    raise RuntimeError("Could not locate Dataset.tar.gz in Dryad API response")


def _extract_urmp_audio_and_notes_from_stream(url: str, dst_dir: Path) -> int:
    """Stream-download URMP tar.gz and extract ONLY solo WAVs, Notes_*.txt, and MIDI (skipping ~10GB .mp4 videos)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "daw-instrument/0.1"})
    extracted = 0
    with urllib.request.urlopen(req, timeout=1800) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                name = member.name
                base = os.path.basename(name)
                keep = (
                    (base.startswith("AuSep_") and base.lower().endswith(".wav"))
                    or (base.startswith("Notes_") and base.lower().endswith(".txt"))
                    or base.lower().endswith((".mid", ".midi"))
                )
                if not keep:
                    continue
                # Preserve piece folder + filename only (prevents path traversal)
                parts = [p for p in Path(name).parts if p not in ("", ".", "..")]
                rel = Path(*parts[-2:]) if len(parts) >= 2 else Path(base)
                out_path = dst_dir / rel
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    with out_path.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    extracted += 1
                    if extracted % 25 == 0:
                        print(f"[URMP] Extracted {extracted} audio/note files...", flush=True)
    return extracted


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def setup_assets(urmp_url: str = "", skip_urmp: bool = False) -> dict[str, Any]:
    """Download ACE-Step 1.5 base checkpoints and URMP solo stems onto the persistent Modal Volume."""
    from acestep.model_downloader import download_main_model, download_submodel

    ckpt_dir = Path(VOL_MOUNT) / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("[setup] Ensuring ACE-Step 1.5 main components (VAE + Qwen3 text encoder)...", flush=True)
    ok_main, msg_main = download_main_model(ckpt_dir)
    print(f"[setup] main: ok={ok_main} {msg_main}", flush=True)
    if not ok_main:
        raise RuntimeError(f"Main model download failed: {msg_main}")

    print("[setup] Ensuring acestep-v15-base...", flush=True)
    ok_base, msg_base = download_submodel("acestep-v15-base", ckpt_dir)
    print(f"[setup] base: ok={ok_base} {msg_base}", flush=True)
    if not ok_base:
        raise RuntimeError(f"acestep-v15-base download failed: {msg_base}")
    vol.commit()

    urmp_dir = Path(VOL_MOUNT) / "urmp"
    extracted = 0
    if not skip_urmp:
        existing_wavs = list(urmp_dir.rglob("AuSep_*.wav")) if urmp_dir.exists() else []
        if len(existing_wavs) >= 20:
            print(f"[setup] URMP already present on Volume ({len(existing_wavs)} AuSep WAVs), skipping download.", flush=True)
            extracted = len(existing_wavs)
        elif urmp_url.strip():
            print(f"[setup] Streaming URMP solo audio + Notes_*.txt from {urmp_url[:100]}...", flush=True)
            extracted = _extract_urmp_audio_and_notes_from_stream(urmp_url.strip(), urmp_dir)
            print(f"[setup] Extracted {extracted} URMP audio/note files.", flush=True)
        else:
            from huggingface_hub import snapshot_download

            urmp_dir.mkdir(parents=True, exist_ok=True)
            print("[setup] Downloading unpacked URMP solo stems + Notes_*.txt from HuggingFace (Eredis02/URMP)...", flush=True)
            snapshot_download(
                repo_id="Eredis02/URMP",
                repo_type="dataset",
                local_dir=str(urmp_dir),
                allow_patterns=["**/AuSep_*.wav", "**/Notes_*.txt", "**/F0s_*.txt", "**/*.mid"],
            )
            extracted = len(list(urmp_dir.rglob("AuSep_*.wav")))
            print(f"[setup] Downloaded {extracted} URMP AuSep_*.wav solo stems.", flush=True)

    vol.commit()
    return {"checkpoints": str(ckpt_dir), "urmp_files": extracted}


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def setup_stage1(max_wavs_per_singer: int = 160, skip_guitarset: bool = False) -> dict[str, Any]:
    """Download Stage 1 datasets (GTSinger EN/DE/IT/ES via direct CDN + GuitarSet from Zenodo) onto Modal Volume."""
    import urllib.parse
    import zipfile
    from concurrent.futures import ThreadPoolExecutor

    # 1. GTSinger: fetch processed/{Lang}/metadata.json (4 files total!) and download balanced WAVs directly from CDN
    gts_dir = Path(VOL_MOUNT) / "gtsinger"
    gts_dir.mkdir(parents=True, exist_ok=True)
    existing_gts = [p for p in gts_dir.rglob("*.wav") if p.with_suffix(".json").is_file()]
    if len(existing_gts) >= 800:
        print(f"[setup_stage1] GTSinger already present ({len(existing_gts)} paired WAV+JSONs), skipping download.", flush=True)
    else:
        base_resolve = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main/"
        selected_items: list[dict[str, Any]] = []

        for lang in ("English", "German", "Italian", "Spanish"):
            meta_url = f"{base_resolve}processed/{lang}/metadata.json"
            print(f"[setup_stage1] Fetching {lang} metadata.json...", flush=True)
            req = urllib.request.Request(meta_url, headers={"User-Agent": "daw-instrument/0.2"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                entries = json.loads(resp.read().decode("utf-8"))

            # Group by singer -> song, preferring natural Control_Group & Vibrato_Group & Breathy_Group
            by_singer_song: dict[str, dict[str, list[dict[str, Any]]]] = {}
            for item in entries:
                wav_fn = str(item.get("wav_fn", ""))
                if not wav_fn.endswith(".wav"):
                    continue
                if not any(g in wav_fn for g in ("Control_Group", "Vibrato_Group", "Breathy_Group")):
                    continue
                ph_durs = item.get("ph_durs") or []
                ep_pitches = item.get("ep_pitches") or []
                if len(ph_durs) != len(ep_pitches) or not ph_durs:
                    continue
                tot_dur = sum(float(x) for x in ph_durs)
                if tot_dur < 3.5 or tot_dur > 22.0:
                    continue
                words = [str(w).strip() for w in (item.get("txt") or []) if str(w).strip() not in {"", "<SP>", "<AP>"}]
                if len(words) < 3:
                    continue
                singer = str(item.get("singer") or "unknown")
                parts = wav_fn.split("/")
                song = parts[3] if len(parts) >= 5 else parts[-2]
                by_singer_song.setdefault(singer, {}).setdefault(song, []).append(item)

            # Round-robin across songs per singer so every singer has maximal song diversity for disjoint refs
            rng = random.Random(42)
            for singer, songs_map in sorted(by_singer_song.items()):
                song_queues = {}
                for song, items in sorted(songs_map.items()):
                    # Prefer Control_Group first inside each song
                    items_sorted = sorted(items, key=lambda it: (0 if "Control_Group" in it["wav_fn"] else 1, it["wav_fn"]))
                    song_queues[song] = items_sorted
                song_names = list(song_queues.keys())
                rng.shuffle(song_names)
                picked: list[dict[str, Any]] = []
                while len(picked) < max_wavs_per_singer and song_names:
                    next_songs = []
                    for sname in song_names:
                        q = song_queues[sname]
                        if q and len(picked) < max_wavs_per_singer:
                            picked.append(q.pop(0))
                        if q:
                            next_songs.append(sname)
                    song_names = next_songs
                selected_items.extend(picked)
                print(f"[setup_stage1] Selected {len(picked)} phrases for {lang}/{singer} ({len(songs_map)} songs).", flush=True)

        print(f"[setup_stage1] Downloading {len(selected_items)} GTSinger WAVs directly from HF CDN...", flush=True)

        def _write_meta_json_from_item(item: dict[str, Any], json_dst: Path) -> None:
            # Convert phoneme durations + ep_pitches into clean merged GuideNote records compatible with parse_gtsinger_json
            ph_durs = item.get("ph_durs") or []
            ep_pitches = item.get("ep_pitches") or []
            merged_pitches: list[int] = []
            merged_starts: list[float] = []
            merged_ends: list[float] = []
            t = 0.0
            for dur_raw, p_raw in zip(ph_durs, ep_pitches):
                dur = float(dur_raw)
                p = int(round(float(p_raw)))
                if p > 0:
                    if merged_pitches and merged_pitches[-1] == p and abs(merged_ends[-1] - t) < 1e-3:
                        merged_ends[-1] = round(t + dur, 4)
                    else:
                        merged_pitches.append(p)
                        merged_starts.append(round(t, 4))
                        merged_ends.append(round(t + dur, 4))
                t += dur
            words = [str(w).strip() for w in (item.get("txt") or []) if str(w).strip() not in {"", "<SP>", "<AP>"}]
            # Store notes on first word entry and remaining words cleanly for parse_gtsinger_json
            out_list: list[dict[str, Any]] = []
            meta_fields = {
                "singing_method": str(item.get("singing_method", "pop")),
                "pace": str(item.get("pace", "moderate")),
                "range": str(item.get("range", "medium")),
                "emotion": str(item.get("emotion", "neutral")),
            }
            for w_idx, w in enumerate(words):
                rec: dict[str, Any] = {"word": w, **meta_fields}
                if w_idx == 0:
                    rec["note"] = merged_pitches
                    rec["note_start"] = merged_starts
                    rec["note_end"] = merged_ends
                else:
                    rec["note"] = []
                    rec["note_start"] = []
                    rec["note_end"] = []
                out_list.append(rec)
            json_dst.parent.mkdir(parents=True, exist_ok=True)
            json_dst.write_text(json.dumps(out_list, ensure_ascii=False), encoding="utf-8")

        def _dl_one(item: dict[str, Any]) -> bool:
            wav_fn = str(item["wav_fn"])
            wav_dst = gts_dir / wav_fn
            json_dst = wav_dst.with_suffix(".json")
            if wav_dst.is_file() and wav_dst.stat().st_size > 10000 and json_dst.is_file():
                return True
            wav_dst.parent.mkdir(parents=True, exist_ok=True)
            url = base_resolve + urllib.parse.quote(wav_fn)
            for attempt in range(4):
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "daw-instrument/0.2"})
                    tmp_p = wav_dst.with_suffix(".wav.tmp")
                    with urllib.request.urlopen(req, timeout=60) as resp, tmp_p.open("wb") as fh:
                        shutil.copyfileobj(resp, fh, length=262144)
                    tmp_p.replace(wav_dst)
                    _write_meta_json_from_item(item, json_dst)
                    return True
                except Exception as exc:
                    if attempt == 3:
                        print(f"[setup_stage1] Failed {wav_fn}: {exc}", flush=True)
                        return False
                    time.sleep(2.0 * (attempt + 1))
            return False

        ok_count = 0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idx, ok in enumerate(pool.map(_dl_one, selected_items), 1):
                if ok:
                    ok_count += 1
                if idx % 100 == 0 or idx == len(selected_items):
                    print(f"[setup_stage1] GTSinger {ok_count}/{idx} downloaded ({time.perf_counter()-t0:.1f}s)", flush=True)
                if idx % 400 == 0:
                    vol.commit()
        existing_gts = [p for p in gts_dir.rglob("*.wav") if p.with_suffix(".json").is_file()]
        print(f"[setup_stage1] GTSinger ready: {len(existing_gts)} paired WAV+JSON phrases.", flush=True)
    vol.commit()

    # 2. Ensure GuitarSet (Zenodo 3371780: mono-mic WAVs + JAMS note_midi annotations)
    gset_dir = Path(VOL_MOUNT) / "guitarset"
    gset_dir.mkdir(parents=True, exist_ok=True)
    existing_gset = list(gset_dir.rglob("*.jams"))
    gset_wavs = list(gset_dir.rglob("*.wav"))
    if skip_guitarset:
        print("[setup_stage1] Skipping GuitarSet as requested.", flush=True)
    elif len(existing_gset) >= 100 and len(gset_wavs) >= 100:
        print(f"[setup_stage1] GuitarSet already present ({len(gset_wavs)} WAVs, {len(existing_gset)} JAMS).", flush=True)
    else:
        zenodo_files = [
            ("annotation.zip", "https://zenodo.org/records/3371780/files/annotation.zip?download=1", gset_dir / "annotation"),
            ("audio_mono-mic.zip", "https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1", gset_dir / "audio_mono-mic"),
        ]
        for fname, url, dst in zenodo_files:
            dst.mkdir(parents=True, exist_ok=True)
            zpath = gset_dir / fname
            try:
                print(f"[setup_stage1] Downloading GuitarSet {fname} from Zenodo...", flush=True)
                req = urllib.request.Request(url, headers={"User-Agent": "daw-instrument/0.2"})
                with urllib.request.urlopen(req, timeout=1200) as resp, zpath.open("wb") as out_f:
                    shutil.copyfileobj(resp, out_f, length=1024 * 1024)
                print(f"[setup_stage1] Extracting {fname} ({zpath.stat().st_size / (1024*1024):.1f} MB)...", flush=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(dst)
                zpath.unlink(missing_ok=True)
            except Exception as exc:
                print(f"[setup_stage1] WARNING: GuitarSet {fname} download failed ({exc}); continuing without it.", flush=True)
                zpath.unlink(missing_ok=True)
        existing_gset = list(gset_dir.rglob("*.jams"))
        gset_wavs = list(gset_dir.rglob("*.wav"))
        print(f"[setup_stage1] GuitarSet ready: {len(gset_wavs)} WAVs, {len(existing_gset)} JAMS.", flush=True)

    vol.commit()
    return {
        "gtsinger_wavs": len(existing_gts),
        "guitarset_wavs": len(gset_wavs),
        "guitarset_jams": len(existing_gset),
    }


SLAKH_HF_URL = "https://huggingface.co/datasets/projectlosangeles/Slakh2100/resolve/main/slakh2100_flac_redux.tar.gz"
SLAKH_ZENODO_URL = "https://zenodo.org/records/4599666/files/slakh2100_flac_redux.tar.gz?download=1"


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=8,
    memory=8192,
    timeout=3600,
)
def setup_stage2(
    max_tracks: int = 240,
    slakh_url: str = SLAKH_HF_URL,
) -> dict[str, Any]:
    """Stream-download a curated, drum-free subset of Slakh2100-redux via fast HF CDN + pigz onto Modal Volume."""
    from daw_instrument.dataset import classify_slakh_program, discover_slakh_stems, parse_slakh_metadata_yaml

    slakh_dir = Path(VOL_MOUNT) / "slakh2100"
    slakh_dir.mkdir(parents=True, exist_ok=True)
    existing_stems = discover_slakh_stems(slakh_dir)
    existing_tracks = {s.piece_id for s in existing_stems}
    if len(existing_tracks) >= int(max_tracks * 0.85):
        by_cls: dict[str, int] = {}
        for s in existing_stems:
            by_cls[s.instrument_code] = by_cls.get(s.instrument_code, 0) + 1
        print(
            f"[setup_stage2] Slakh2100 already present ({len(existing_tracks)} complete tracks, "
            f"{len(existing_stems)} melodic stems), skipping download.",
            flush=True,
        )
        return {"tracks": len(existing_tracks), "melodic_stems": len(existing_stems), "by_class": dict(sorted(by_cls.items()))}

    # Clean out any partial/incomplete tracks from earlier interrupted downloads
    if slakh_dir.exists():
        for child in list(slakh_dir.iterdir()):
            if child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
        vol.commit()

    # Slakh2100 tarball entries are interleaved across tracks; whitelist ~1.25x IDs up front to yield ~max_tracks non-omitted tracks
    n_ids = int(round(max_tracks * 1.25))
    whitelist_tracks = {f"Track{i:05d}" for i in range(1, n_ids + 1)}

    def _prune_track_dir(track_dir: Path) -> int:
        """Delete drum/SFX/unmatched stems so the Volume stores only clean melodic Slakh stems."""
        meta_p = track_dir / "metadata.yaml"
        if not meta_p.is_file():
            shutil.rmtree(track_dir, ignore_errors=True)
            return 0
        stems_meta = parse_slakh_metadata_yaml(meta_p)
        keep_ids: set[str] = set()
        for sid, attrs in stems_meta.items():
            if attrs.get("is_drum") is True:
                continue
            if attrs.get("audio_rendered") is False or attrs.get("midi_saved") is False:
                continue
            prog_raw = attrs.get("program_num")
            prog_num = int(prog_raw) if isinstance(prog_raw, (int, float)) else None
            if (
                classify_slakh_program(
                    prog_num,
                    inst_class=str(attrs.get("inst_class") or ""),
                    midi_program_name=str(attrs.get("midi_program_name") or ""),
                    is_drum=bool(attrs.get("is_drum", False)),
                )
                is not None
            ):
                keep_ids.add(sid)

        kept = 0
        stems_sub = track_dir / "stems"
        midi_sub = track_dir / "MIDI"
        if stems_sub.is_dir():
            for flac_p in list(stems_sub.glob("*.flac")):
                sid = flac_p.stem
                mid_p = midi_sub / f"{sid}.mid"
                if sid not in keep_ids or not mid_p.is_file():
                    flac_p.unlink(missing_ok=True)
                else:
                    kept += 1
        if midi_sub.is_dir():
            for mid_p in list(midi_sub.glob("*.mid")):
                sid = mid_p.stem
                flac_p = stems_sub / f"{sid}.flac"
                if sid not in keep_ids or not flac_p.is_file():
                    mid_p.unlink(missing_ok=True)
        if kept == 0:
            shutil.rmtree(track_dir, ignore_errors=True)
        return kept

    print(
        f"[setup_stage2] Streaming Slakh2100 via curl|pigz for {len(whitelist_tracks)} whitelisted track IDs from {slakh_url}...",
        flush=True,
    )
    t0 = time.perf_counter()
    last_log = t0
    scanned = 0
    extracted_files = 0
    extracted_bytes = 0
    touched_tracks: set[Path] = set()
    tracks_with_meta: set[str] = set()

    curl_proc = subprocess.Popen(
        ["curl", "-sSL", "--retry", "5", "--retry-delay", "3", slakh_url],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    pigz_proc = subprocess.Popen(
        ["pigz", "-dc"],
        stdin=curl_proc.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert curl_proc.stdout is not None and pigz_proc.stdout is not None
    curl_proc.stdout.close()

    try:
        with tarfile.open(fileobj=pigz_proc.stdout, mode="r|") as tf:
            for member in tf:
                scanned += 1
                now = time.perf_counter()
                if now - last_log >= 20.0:
                    print(
                        f"[setup_stage2] scanned={scanned:,} entries, kept={extracted_files:,} files "
                        f"({extracted_bytes / (1024**3):.2f} GB), metas={len(tracks_with_meta)} ({now - t0:.0f}s)",
                        flush=True,
                    )
                    last_log = now
                if not member.isfile():
                    continue
                parts = [p for p in Path(member.name).parts if p not in ("", ".", "..")]
                if any(p.lower() == "omitted" for p in parts):
                    continue
                track_idx = next((i for i, p in enumerate(parts) if p.startswith("Track")), -1)
                if track_idx < 0 or track_idx + 1 >= len(parts):
                    continue
                track_name = parts[track_idx]
                if track_name not in whitelist_tracks:
                    continue
                rel_in_track = parts[track_idx + 1 :]
                base = rel_in_track[-1]
                if base in ("mix.flac", "all_src.mid") or base.startswith("."):
                    continue
                keep = (
                    (len(rel_in_track) == 1 and base == "metadata.yaml")
                    or (len(rel_in_track) == 2 and rel_in_track[0] == "stems" and base.endswith(".flac"))
                    or (len(rel_in_track) == 2 and rel_in_track[0] == "MIDI" and base.endswith(".mid"))
                )
                if not keep:
                    continue

                split_folder = (
                    parts[track_idx - 1]
                    if track_idx >= 1 and parts[track_idx - 1] in ("train", "validation", "test")
                    else "train"
                )
                track_dir = slakh_dir / split_folder / track_name
                out_path = track_dir.joinpath(*rel_in_track)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(member)
                if src_f is not None:
                    with out_path.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f, length=262144)
                    extracted_files += 1
                    extracted_bytes += member.size
                    touched_tracks.add(track_dir)
                    if base == "metadata.yaml":
                        tracks_with_meta.add(track_name)
    finally:
        pigz_proc.wait()
        curl_proc.wait()

    print(
        f"[setup_stage2] Stream complete in {time.perf_counter()-t0:.1f}s "
        f"(scanned={scanned:,}, raw_kept={extracted_files:,} files / {extracted_bytes/(1024**3):.2f} GB). "
        f"Pruning drums/SFX across {len(touched_tracks)} tracks...",
        flush=True,
    )
    kept_tracks = 0
    for td in sorted(touched_tracks):
        if _prune_track_dir(td) > 0:
            kept_tracks += 1

    vol.commit()
    stems = discover_slakh_stems(slakh_dir)
    by_cls: dict[str, int] = {}
    for s in stems:
        by_cls[s.instrument_code] = by_cls.get(s.instrument_code, 0) + 1
    print(
        f"[setup_stage2] DONE in {time.perf_counter()-t0:.1f}s! "
        f"{kept_tracks} clean tracks, {len(stems)} melodic stems: {dict(sorted(by_cls.items()))}",
        flush=True,
    )
    return {"tracks": kept_tracks, "melodic_stems": len(stems), "by_class": dict(sorted(by_cls.items()))}


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=7200,
)
def preprocess_stage2(
    run_name: str = "stage2_super",
    max_pairs_per_class: int = 320,
    poly_prefer_ratio: float = 0.55,
    seed: int = 42,
) -> dict[str, Any]:
    """Precompute Stage 2 Slakh2100 tensors and link them via cache_manifest.json with cached Stage 1 tensors."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from daw_instrument.dataset import (
        build_slakh_balanced_pairs,
        discover_slakh_stems,
        load_pairs_jsonl,
        render_pair_audio,
        save_pairs_jsonl,
        summarize_family_distribution,
    )

    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover & pair Slakh2100 stems (band/electronic instruments + rich polyphonic chords)
    t_disc0 = time.perf_counter()
    slakh_dir = Path(VOL_MOUNT) / "slakh2100"
    print(f"[preprocess_stage2] Scanning Slakh2100 stems in {slakh_dir}...", flush=True)
    stems = discover_slakh_stems(slakh_dir) if slakh_dir.is_dir() else []
    if not stems:
        raise RuntimeError(f"No Slakh2100 stems found in {slakh_dir}. Run --stage setup_stage2 first.")
    print(
        f"[preprocess_stage2] Discovered {len(stems)} Slakh2100 melodic stems in {time.perf_counter()-t_disc0:.1f}s. "
        "Selecting balanced polyphonic windows...",
        flush=True,
    )

    slakh_tr, slakh_va = build_slakh_balanced_pairs(
        stems,
        window_sec=16.0,
        hop_sec=12.0,
        ref_sec=8.0,
        max_pairs_per_class=max_pairs_per_class,
        val_fraction=0.12,
        poly_prefer_ratio=poly_prefer_ratio,
        seed=seed,
    )
    poly_tr = sum(1 for p in slakh_tr if p.max_voices >= 2 and p.poly_fraction >= 0.25)
    print(
        f"[preprocess_stage2] Selected Slakh2100: {len(slakh_tr)} train ({poly_tr} polyphonic, "
        f"{100.0 * poly_tr / max(1, len(slakh_tr)):.1f}%) + {len(slakh_va)} val pairs.",
        flush=True,
    )
    print(
        f"[preprocess_stage2] Slakh train distribution: {summarize_family_distribution([p.instrument_code for p in slakh_tr])}",
        flush=True,
    )

    # Combine JSONL metadata with Stage 1 (for eval reference extraction & full auditability)
    s1_root = Path(VOL_MOUNT) / "tensors" / "stage1_super"
    s1_tr_pairs = load_pairs_jsonl(s1_root / "pairs_train.jsonl") if (s1_root / "pairs_train.jsonl").is_file() else []
    s1_va_pairs = load_pairs_jsonl(s1_root / "pairs_val.jsonl") if (s1_root / "pairs_val.jsonl").is_file() else []
    save_pairs_jsonl(s1_tr_pairs + slakh_tr, out_root / "pairs_train.jsonl")
    save_pairs_jsonl(s1_va_pairs + slakh_va, out_root / "pairs_val.jsonl")

    # Symlink /vol/checkpoints into ACESTEP_ROOT/checkpoints
    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path="acestep-v15-base",
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer
    silence_latent = dit.silence_latent.to(device=device, dtype=dtype)

    def _vae_encode_stereo(arr_f32: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    def _format_prompt(instruction: str, caption: str, dur_sec: float) -> str:
        return (
            f"# Instruction\n{instruction}\n\n"
            f"# Caption\n{caption}\n\n"
            f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
        )

    def _encode_split(pairs: list[Any], split_dir: Path, label: str) -> list[dict[str, Any]]:
        tensors: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        def _prep_audio(pair: Any) -> tuple[Any, Path, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            out_pt = split_dir / f"{pair.pair_id}.pt"
            if out_pt.is_file():
                return pair, out_pt, None, None, None
            t_arr, g_arr, r_arr = render_pair_audio(pair, sample_rate=48000)
            return pair, out_pt, t_arr, g_arr, r_arr

        chunk_size = 32
        done_count = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for c0 in range(0, len(pairs), chunk_size):
                chunk = pairs[c0 : c0 + chunk_size]
                for pair, out_pt, target_arr, guide_arr, ref_arr in pool.map(_prep_audio, chunk):
                    done_count += 1
                    if target_arr is None:
                        tensors.append(torch.load(out_pt, map_location="cpu", weights_only=False))
                        continue

                    dur_sec = len(target_arr) / 48000.0
                    if dur_sec < 2.0 or float(np.sqrt(np.mean(target_arr * target_arr))) < 0.004:
                        continue

                    target_lat = _vae_encode_stereo(target_arr)
                    guide_lat = _vae_encode_stereo(guide_arr)
                    T = min(target_lat.shape[1], guide_lat.shape[1])
                    target_lat = target_lat[:, :T, :]
                    guide_lat = guide_lat[:, :T, :]

                    ref_lat = None
                    ref_order = None
                    if ref_arr is not None and len(ref_arr) >= 48000:
                        ref_lat = _vae_encode_stereo(ref_arr)
                        ref_order = torch.zeros(1, device=device, dtype=torch.long)

                    text_prompt = _format_prompt(pair.instruction, pair.caption, dur_sec)
                    lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"
                    with torch.no_grad():
                        text_hs, text_mask = encode_text(text_encoder, text_tokenizer, text_prompt, device, dtype)
                        lyr_hs, lyr_mask = encode_lyrics(text_encoder, text_tokenizer, lyrics_text, device, dtype)
                        enc_hs, enc_mask = run_encoder(
                            model,
                            text_hidden_states=text_hs,
                            text_attention_mask=text_mask,
                            lyric_hidden_states=lyr_hs,
                            lyric_attention_mask=lyr_mask,
                            device=device,
                            dtype=dtype,
                            refer_audio_hidden_states_packed=ref_lat,
                            refer_audio_order_mask=ref_order,
                        )
                        ctx_lat = build_context_latents(
                            silence_latent,
                            T,
                            device,
                            dtype,
                            src_latents=guide_lat,
                        )

                    item = {
                        "pair_id": pair.pair_id,
                        "instrument_code": pair.instrument_code,
                        "modality": pair.modality,
                        "guide_mode": getattr(pair, "guide_mode", "midi"),
                        "poly_fraction": float(getattr(pair, "poly_fraction", 0.0)),
                        "max_voices": int(getattr(pair, "max_voices", 1)),
                        "target_latents": target_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "context_latents": ctx_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "attention_mask": torch.ones(T, dtype=torch.bool),
                        "encoder_hidden_states": enc_hs.squeeze(0).to(torch.bfloat16).cpu(),
                        "encoder_attention_mask": enc_mask.squeeze(0).cpu(),
                    }
                    torch.save(item, out_pt)
                    tensors.append(item)
                    if done_count % 50 == 0 or done_count == len(pairs):
                        dt = time.perf_counter() - t_start
                        print(f"[preprocess_stage2:{label}] {done_count}/{len(pairs)} ({dt:.1f}s)", flush=True)
                    if done_count % 400 == 0:
                        vol.commit()
        return tensors

    slakh_tr_tensors = _encode_split(slakh_tr, train_dir, "train")
    slakh_va_tensors = _encode_split(slakh_va, val_dir, "val")

    slakh_shard = out_root / "slakh_packed_cache.pt"
    print(
        f"[preprocess_stage2] Saving Slakh shard -> {slakh_shard} (train={len(slakh_tr_tensors)}, val={len(slakh_va_tensors)})...",
        flush=True,
    )
    torch.save({"train": slakh_tr_tensors, "val": slakh_va_tensors}, slakh_shard)

    # Link Stage 1 shard + new Slakh shard in cache_manifest.json (avoids duplicating 10.9 GB Stage 1 cache!)
    shards: list[str] = []
    s1_packed = s1_root / "packed_cache.pt"
    if s1_packed.is_file():
        shards.append(str(s1_packed))
    else:
        print("[preprocess_stage2] WARNING: Stage 1 packed_cache.pt not found; Stage 2 will train on Slakh only.", flush=True)
    shards.append(str(slakh_shard))

    manifest_path = out_root / "cache_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "shards": shards,
                "slakh_train": len(slakh_tr_tensors),
                "slakh_val": len(slakh_va_tensors),
                "slakh_poly_train": poly_tr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    vol.commit()
    return {
        "run_name": run_name,
        "shards": shards,
        "slakh_train": len(slakh_tr_tensors),
        "slakh_val": len(slakh_va_tensors),
        "slakh_poly_train": poly_tr,
        "cache_manifest": str(manifest_path),
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def setup_xl() -> dict[str, Any]:
    """Download ACE-Step 1.5 XL 4B (`acestep-v15-xl-base`) onto the persistent Modal Volume."""
    from acestep.model_downloader import download_submodel

    ckpt_dir = Path(VOL_MOUNT) / "checkpoints"
    xl_dir = ckpt_dir / "acestep-v15-xl-base"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if (xl_dir / "config.json").is_file() and (xl_dir / "model.safetensors.index.json").is_file():
        shards = sorted(xl_dir.glob("model-*.safetensors"))
        if len(shards) >= 4:
            print(f"[setup_xl] acestep-v15-xl-base already present ({len(shards)} shards), skipping download.", flush=True)
            return {"xl_dir": str(xl_dir), "shards": len(shards), "skipped": True}

    print("[setup_xl] Downloading acestep-v15-xl-base (4B DiT) onto Modal Volume...", flush=True)
    ok_xl, msg_xl = download_submodel("acestep-v15-xl-base", ckpt_dir)
    print(f"[setup_xl] ok={ok_xl} {msg_xl}", flush=True)
    if not ok_xl:
        raise RuntimeError(f"acestep-v15-xl-base download failed: {msg_xl}")
    vol.commit()
    return {"xl_dir": str(xl_dir), "shards": len(list(xl_dir.glob("model-*.safetensors"))), "skipped": False}


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=8192,
    timeout=3600,
)
def setup_turbo() -> dict[str, Any]:
    """Ensure ACE-Step 1.5 Turbo 2B (`acestep-v15-turbo`) is cached on the persistent Modal Volume."""
    from acestep.model_downloader import download_main_model, download_submodel

    ckpt_dir = Path(VOL_MOUNT) / "checkpoints"
    turbo_dir = ckpt_dir / "acestep-v15-turbo"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if (turbo_dir / "config.json").is_file() and (
        (turbo_dir / "model.safetensors").is_file() or list(turbo_dir.glob("model-*.safetensors"))
    ):
        print(f"[setup_turbo] acestep-v15-turbo already present at {turbo_dir}, skipping download.", flush=True)
        return {"turbo_dir": str(turbo_dir), "skipped": True}

    print("[setup_turbo] Downloading acestep-v15-turbo (2B 8-step distilled DiT) onto Modal Volume...", flush=True)
    ok_t, msg_t = download_submodel("acestep-v15-turbo", ckpt_dir)
    if not ok_t:
        # Some ACE-Step versions bundle turbo inside download_main_model
        ok_t, msg_t = download_main_model(ckpt_dir)
    print(f"[setup_turbo] ok={ok_t} {msg_t}", flush=True)
    if not (turbo_dir / "config.json").is_file():
        raise RuntimeError(f"acestep-v15-turbo download failed: {msg_t}")
    vol.commit()
    return {"turbo_dir": str(turbo_dir), "skipped": False}


def _preprocess_stage2_encoder_override(
    *,
    run_name: str,
    config_path: str,
    cache_filename: str,
    source_run: str = "stage2_super",
) -> dict[str, Any]:
    """Refresh ONLY model-specific `encoder_hidden_states` for all Stage 1+2 pairs (reusing identical VAE latents)."""
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from daw_instrument.dataset import _read_audio_slice, load_pairs_jsonl

    tag = f"preprocess:{config_path}"
    src_root = Path(VOL_MOUNT) / "tensors" / source_run
    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    out_root.mkdir(parents=True, exist_ok=True)

    src_manifest_p = src_root / "cache_manifest.json"
    if not src_manifest_p.is_file():
        raise RuntimeError(f"Missing {src_manifest_p}. Run preprocess_stage2 first.")
    src_manifest = json.loads(src_manifest_p.read_text(encoding="utf-8"))
    shards = list(src_manifest.get("shards", []))

    tr_jsonl = src_root / "pairs_train.jsonl"
    va_jsonl = src_root / "pairs_val.jsonl"
    shutil.copyfile(tr_jsonl, out_root / "pairs_train.jsonl")
    shutil.copyfile(va_jsonl, out_root / "pairs_val.jsonl")
    all_pairs = load_pairs_jsonl(tr_jsonl) + load_pairs_jsonl(va_jsonl)

    unique_pairs = list({p.pair_id: p for p in all_pairs}.values())
    print(f"[{tag}] Refreshing encoder states for {len(unique_pairs)} pairs...", flush=True)

    enc_cache_path = out_root / cache_filename
    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    if enc_cache_path.is_file():
        enc_cache = torch.load(enc_cache_path, map_location="cpu", weights_only=False)
        print(f"[{tag}] Resuming from existing cache ({len(enc_cache)} already encoded).", flush=True)

    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer

    def _vae_encode_ref(arr_f32: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    def _prep_ref(pair: Any) -> tuple[Any, np.ndarray | None]:
        if pair.pair_id in enc_cache:
            return pair, None
        if pair.ref_audio_path and pair.ref_end_sec > pair.ref_start_sec and Path(pair.ref_audio_path).is_file():
            try:
                ref_arr = _read_audio_slice(pair.ref_audio_path, pair.ref_start_sec, pair.ref_end_sec, target_sr=48000)
                return pair, ref_arr
            except Exception:
                return pair, None
        return pair, None

    t0 = time.perf_counter()
    todo = [p for p in unique_pairs if p.pair_id not in enc_cache]
    print(f"[{tag}] Remaining to encode: {len(todo)}/{len(unique_pairs)}", flush=True)

    done = 0
    chunk_size = 64
    with ThreadPoolExecutor(max_workers=4) as pool:
        for c0 in range(0, len(todo), chunk_size):
            chunk = todo[c0 : c0 + chunk_size]
            for pair, ref_arr in pool.map(_prep_ref, chunk):
                done += 1
                dur_sec = max(1.0, float(pair.target_end_sec - pair.target_start_sec))
                ref_lat = None
                ref_order = None
                if ref_arr is not None and len(ref_arr) >= 48000:
                    ref_lat = _vae_encode_ref(ref_arr)
                    ref_order = torch.zeros(1, device=device, dtype=torch.long)

                text_prompt = (
                    f"# Instruction\n{pair.instruction}\n\n"
                    f"# Caption\n{pair.caption}\n\n"
                    f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
                )
                lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"
                with torch.no_grad():
                    text_hs, text_mask = encode_text(text_encoder, text_tokenizer, text_prompt, device, dtype)
                    lyr_hs, lyr_mask = encode_lyrics(text_encoder, text_tokenizer, lyrics_text, device, dtype)
                    enc_hs, enc_mask = run_encoder(
                        model,
                        text_hidden_states=text_hs,
                        text_attention_mask=text_mask,
                        lyric_hidden_states=lyr_hs,
                        lyric_attention_mask=lyr_mask,
                        device=device,
                        dtype=dtype,
                        refer_audio_hidden_states_packed=ref_lat,
                        refer_audio_order_mask=ref_order,
                    )
                enc_cache[pair.pair_id] = (
                    enc_hs.squeeze(0).to(torch.bfloat16).cpu(),
                    enc_mask.squeeze(0).cpu(),
                )
                if done % 200 == 0 or done == len(todo):
                    dt = time.perf_counter() - t0
                    print(f"[{tag}] {done}/{len(todo)} ({dt:.1f}s, {done/max(dt,0.1):.1f}/s)", flush=True)
                if done % 1500 == 0:
                    torch.save(enc_cache, enc_cache_path)
                    vol.commit()

    print(f"[{tag}] Saving {len(enc_cache)} encoder entries -> {enc_cache_path}...", flush=True)
    torch.save(enc_cache, enc_cache_path)
    manifest_p = out_root / "cache_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "run_name": run_name,
                "config_path": config_path,
                "shards": shards,
                "encoder_override": str(enc_cache_path),
                "encoded_pairs": len(enc_cache),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    vol.commit()
    return {
        "run_name": run_name,
        "config_path": config_path,
        "encoded_pairs": len(enc_cache),
        "shards": shards,
        "encoder_override": str(enc_cache_path),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=16384,
    timeout=3600,
)
def setup_stage3_fi(max_css10_shards: int = 2) -> dict[str, Any]:
    """Download open Finnish multi-speaker speech (FLEURS fi_fi + CSS10 Finnish) onto Modal Volume."""
    import io
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    fi_root = Path(VOL_MOUNT) / "finnish_speech"
    manifest_p = fi_root / "manifest.jsonl"
    if manifest_p.is_file():
        n_lines = sum(1 for ln in manifest_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n_lines >= 1200:
            print(f"[setup_stage3_fi] Finnish speech already prepared ({n_lines} items), skipping.", flush=True)
            return {"finnish_root": str(fi_root), "items": n_lines, "skipped": True}

    fi_root.mkdir(parents=True, exist_ok=True)
    fleurs_dir = fi_root / "fleurs"
    css_dir = fi_root / "css10"
    fleurs_dir.mkdir(parents=True, exist_ok=True)
    css_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []

    # 1. Google FLEURS `fi_fi` (multi-speaker native male & female Finnish!)
    for split in ("train", "dev"):
        print(f"[setup_stage3_fi] Downloading google/fleurs fi_fi ({split})...", flush=True)
        tsv_p = hf_hub_download("google/fleurs", f"data/fi_fi/{split}.tsv", repo_type="dataset")
        tar_p = hf_hub_download("google/fleurs", f"data/fi_fi/audio/{split}.tar.gz", repo_type="dataset")
        split_audio_dir = fleurs_dir / split
        split_audio_dir.mkdir(parents=True, exist_ok=True)
        if not list(split_audio_dir.rglob("*.wav")):
            with tarfile.open(tar_p, "r:gz") as tf:
                tf.extractall(split_audio_dir)

        wav_index = {p.name: p for p in split_audio_dir.rglob("*.wav")}
        added = 0
        for row_idx, line in enumerate(Path(tsv_p).read_text(encoding="utf-8", errors="ignore").splitlines()):
            cols = line.split("\t")
            if len(cols) < 4:
                continue
            utt_id, fname, raw_txt = cols[0].strip(), cols[1].strip(), cols[2].strip()
            gender_raw = cols[6].strip().lower() if len(cols) >= 7 else "unknown"
            gender = "male" if "male" in gender_raw and "female" not in gender_raw else ("female" if "female" in gender_raw else "unknown")
            wp = wav_index.get(fname)
            if wp is None or not wp.is_file() or not raw_txt:
                continue
            try:
                info = sf.info(wp)
                dur = float(info.duration)
            except Exception:
                continue
            if dur < 3.2 or dur > 17.0 or len(raw_txt.split()) < 3:
                continue
            records.append(
                {
                    "id": f"fleurs_{split}_{utt_id}_{row_idx}",
                    "wav_path": str(wp.resolve()),
                    "text": raw_txt,
                    "duration_sec": round(dur, 3),
                    "speaker_id": f"fleurs_{gender}_{utt_id}",
                    "gender": gender,
                    "source": "fleurs",
                }
            )
            added += 1
        print(f"[setup_stage3_fi] FLEURS {split}: {added} clean Finnish utterances.", flush=True)

    # 2. CSS10 Finnish (`davidguzmanr/CSS10-Multilingual-LJSpeech`, crisp 22.05 kHz studio audiobook Finnish)
    css_added = 0
    for shard_i in range(max(1, min(7, max_css10_shards))):
        fname = f"Finnish/train-{shard_i:05d}-of-00007.parquet"
        print(f"[setup_stage3_fi] Downloading CSS10 Finnish shard {fname}...", flush=True)
        pq_p = hf_hub_download("davidguzmanr/CSS10-Multilingual-LJSpeech", fname, repo_type="dataset")
        table = pq.read_table(pq_p)
        cols_dict = table.to_pydict()
        n_rows = len(cols_dict.get("text", []))
        for r_i in range(n_rows):
            txt = str(cols_dict.get("normalized_text", cols_dict["text"])[r_i] or "").strip()
            dur = float(cols_dict.get("duration", [0.0] * n_rows)[r_i] or 0.0)
            aud_obj = cols_dict["audio"][r_i]
            if dur < 3.2 or dur > 16.5 or len(txt.split()) < 4 or not isinstance(aud_obj, dict):
                continue
            raw_bytes = aud_obj.get("bytes")
            if not raw_bytes:
                continue
            out_wav = css_dir / f"css10_s{shard_i}_{r_i:05d}.wav"
            if not out_wav.is_file():
                try:
                    arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                    sf.write(out_wav, arr, sr, subtype="PCM_16")
                    dur = float(len(arr)) / float(max(1, sr))
                except Exception:
                    continue
            records.append(
                {
                    "id": f"css10_s{shard_i}_{r_i:05d}",
                    "wav_path": str(out_wav.resolve()),
                    "text": txt,
                    "duration_sec": round(dur, 3),
                    "speaker_id": "css10_fi_main",
                    "gender": "male",
                    "source": "css10",
                }
            )
            css_added += 1
    print(f"[setup_stage3_fi] CSS10 Finnish: {css_added} clean studio utterances.", flush=True)

    with manifest_p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    vol.commit()
    print(f"[setup_stage3_fi] DONE: {len(records)} total Finnish speech utterances -> {manifest_p}", flush=True)
    return {"finnish_root": str(fi_root), "items": len(records), "css10": css_added, "fleurs": len(records) - css_added}


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=5400,
)
def preprocess_stage3_fi(
    run_name: str = "stage3_fi_xl",
    config_path: str = "acestep-v15-xl-base",
    source_run: str = "stage2_xl_super",
    max_fi_train_pairs: int = 1200,
    shared_subdir: str = "stage3_fi_shared",
    f0_notes_fraction: float = 0.5,
    legato_notes_fraction: float = 0.0,
    legato_f0_fraction: float = 0.0,
    neutral_vocal_tag_fraction: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Encode ONLY the new Finnish speech pairs and merge them with Stage 2 shards + encoder cache."""
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from daw_instrument.dataset import (
        discover_finnish_speech_pairs,
        load_pairs_jsonl,
        render_pair_audio,
        save_pairs_jsonl,
    )

    fi_root = Path(VOL_MOUNT) / "finnish_speech"
    src_root = Path(VOL_MOUNT) / "tensors" / source_run
    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    fi_shared_root = Path(VOL_MOUNT) / "tensors" / shared_subdir
    out_root.mkdir(parents=True, exist_ok=True)
    fi_shared_root.mkdir(parents=True, exist_ok=True)

    src_manifest_p = src_root / "cache_manifest.json"
    if not src_manifest_p.is_file():
        raise RuntimeError(f"Missing {src_manifest_p}. Run Stage 2 preprocess for {source_run} first.")
    src_manifest = json.loads(src_manifest_p.read_text(encoding="utf-8"))

    # Discover deterministic Finnish pairs (shared across runs using the same shared_subdir!)
    fi_tr_jsonl = fi_shared_root / "fi_pairs_train.jsonl"
    fi_va_jsonl = fi_shared_root / "fi_pairs_val.jsonl"
    if fi_tr_jsonl.is_file() and fi_va_jsonl.is_file():
        fi_train = load_pairs_jsonl(fi_tr_jsonl)
        fi_val = load_pairs_jsonl(fi_va_jsonl)
    else:
        fi_train, fi_val = discover_finnish_speech_pairs(
            fi_root,
            max_train_pairs=max_fi_train_pairs,
            f0_notes_fraction=f0_notes_fraction,
            legato_notes_fraction=legato_notes_fraction,
            legato_f0_fraction=legato_f0_fraction,
            neutral_vocal_tag_fraction=neutral_vocal_tag_fraction,
            seed=seed,
        )
        if not fi_train:
            raise RuntimeError(f"No Finnish speech pairs found in {fi_root}. Run setup_stage3_fi first.")
        save_pairs_jsonl(fi_train, fi_tr_jsonl)
        save_pairs_jsonl(fi_val, fi_va_jsonl)

    # Save combined pairs_train/val JSONL for eval ref lookup
    tr_all = load_pairs_jsonl(src_root / "pairs_train.jsonl") + fi_train
    va_all = load_pairs_jsonl(src_root / "pairs_val.jsonl") + fi_val
    save_pairs_jsonl(tr_all, out_root / "pairs_train.jsonl")
    save_pairs_jsonl(va_all, out_root / "pairs_val.jsonl")

    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer
    silence_latent = dit.silence_latent.to(device=device, dtype=dtype)

    def _vae_enc(arr_f32: Any) -> torch.Tensor:
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    fi_shard_p = fi_shared_root / "fi_vae_shard.pt"
    fi_enc_p = out_root / f"fi_enc_{config_path}.pt"
    need_vae = not fi_shard_p.is_file()

    t0 = time.perf_counter()
    fi_train_tensors: list[dict[str, Any]] = []
    fi_val_tensors: list[dict[str, Any]] = []
    fi_enc_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _encode_list(pairs: list[Any], dst_list: list[dict[str, Any]], label: str) -> None:
        for idx, pair in enumerate(pairs, start=1):
            target_arr, guide_arr, ref_arr = render_pair_audio(pair, sample_rate=48000)
            dur_sec = max(1.0, len(target_arr) / 48000.0)
            ref_lat = None
            ref_order = None
            if ref_arr is not None and len(ref_arr) >= 48000:
                ref_lat = _vae_enc(ref_arr)
                ref_order = torch.zeros(1, device=device, dtype=torch.long)

            text_prompt = (
                f"# Instruction\n{pair.instruction}\n\n"
                f"# Caption\n{pair.caption}\n\n"
                f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
            )
            lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"
            with torch.no_grad():
                text_hs, text_mask = encode_text(text_encoder, text_tokenizer, text_prompt, device, dtype)
                lyr_hs, lyr_mask = encode_lyrics(text_encoder, text_tokenizer, lyrics_text, device, dtype)
                enc_hs, enc_mask = run_encoder(
                    model,
                    text_hidden_states=text_hs,
                    text_attention_mask=text_mask,
                    lyric_hidden_states=lyr_hs,
                    lyric_attention_mask=lyr_mask,
                    device=device,
                    dtype=dtype,
                    refer_audio_hidden_states_packed=ref_lat,
                    refer_audio_order_mask=ref_order,
                )
            enc_pair = (enc_hs.squeeze(0).to(torch.bfloat16).cpu(), enc_mask.squeeze(0).cpu())
            fi_enc_map[pair.pair_id] = enc_pair

            if need_vae:
                t_lat = _vae_enc(target_arr)
                g_lat = _vae_enc(guide_arr)
                T = min(t_lat.shape[1], g_lat.shape[1])
                t_lat, g_lat = t_lat[:, :T, :], g_lat[:, :T, :]
                with torch.no_grad():
                    ctx_lat = build_context_latents(silence_latent, T, device, dtype, src_latents=g_lat)
                dst_list.append(
                    {
                        "pair_id": pair.pair_id,
                        "instrument_code": pair.instrument_code,
                        "modality": pair.modality,
                        "target_latents": t_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "context_latents": ctx_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "attention_mask": torch.ones(T, dtype=torch.bool),
                        "encoder_hidden_states": enc_pair[0],
                        "encoder_attention_mask": enc_pair[1],
                    }
                )
            if idx % 100 == 0 or idx == len(pairs):
                dt = time.perf_counter() - t0
                print(f"[preprocess_stage3_fi:{config_path}:{label}] {idx}/{len(pairs)} ({dt:.1f}s)", flush=True)

    _encode_list(fi_train, fi_train_tensors, "train")
    _encode_list(fi_val, fi_val_tensors, "val")

    if need_vae:
        torch.save({"train": fi_train_tensors, "val": fi_val_tensors}, fi_shard_p)
    torch.save(fi_enc_map, fi_enc_p)

    # Merge manifest: all existing Stage 2 shards + new Finnish VAE shard + list of encoder overrides!
    shards = list(src_manifest.get("shards", []))
    if str(fi_shard_p) not in shards:
        shards.append(str(fi_shard_p))
    enc_overrides: list[str] = []
    if src_manifest.get("encoder_override"):
        enc_overrides.append(str(src_manifest["encoder_override"]))
    for extra in src_manifest.get("encoder_overrides", []):
        if str(extra) not in enc_overrides:
            enc_overrides.append(str(extra))
    enc_overrides.append(str(fi_enc_p))

    (out_root / "cache_manifest.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "config_path": config_path,
                "shards": shards,
                "encoder_overrides": enc_overrides,
                "fi_train_pairs": len(fi_train),
                "fi_val_pairs": len(fi_val),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    vol.commit()
    return {
        "run_name": run_name,
        "config_path": config_path,
        "fi_train_pairs": len(fi_train),
        "fi_val_pairs": len(fi_val),
        "shards": len(shards),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=5400,
)
def preprocess_stage2_xl(
    run_name: str = "stage2_xl_super",
    source_run: str = "stage2_super",
) -> dict[str, Any]:
    """Refresh ONLY 4B XL `encoder_hidden_states` for all Stage 1+2 pairs (reusing 100% identical VAE latents)."""
    return _preprocess_stage2_encoder_override(
        run_name=run_name,
        config_path="acestep-v15-xl-base",
        cache_filename="xl_enc_cache.pt",
        source_run=source_run,
    )


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=5400,
)
def preprocess_stage2_turbo(
    run_name: str = "stage2_turbo_super",
    source_run: str = "stage2_super",
) -> dict[str, Any]:
    """Refresh ONLY 2B Turbo `encoder_hidden_states` for all Stage 1+2 pairs (reusing 100% identical VAE latents)."""
    return _preprocess_stage2_encoder_override(
        run_name=run_name,
        config_path="acestep-v15-turbo",
        cache_filename="turbo_enc_cache.pt",
        source_run=source_run,
    )


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=5400,
)
def preprocess_stage1(
    run_name: str = "stage1_super",
    max_pairs_per_singer: int = 200,
    max_guitar_train: int = 900,
    f0_guide_fraction: float = 0.45,
    seed: int = 42,
) -> dict[str, Any]:
    """Precompute Stage 1 (GTSinger vocals + GuitarSet guitar) tensors and merge with cached Stage 0 URMP tensors."""
    import numpy as np
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from daw_instrument.dataset import (
        build_disjoint_pairs,
        discover_gtsinger_pairs,
        discover_guitarset_stems,
        load_pairs_jsonl,
        render_pair_audio,
        save_pairs_jsonl,
    )

    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cached Stage 0 URMP tensors (instant reuse — 1,682 train + 177 val!)
    urmp_cache_path = Path(VOL_MOUNT) / "tensors" / "stage0" / "packed_cache.pt"
    urmp_train_tensors: list[dict[str, Any]] = []
    urmp_val_tensors: list[dict[str, Any]] = []
    urmp_train_pairs: list[Any] = []
    urmp_val_pairs: list[Any] = []
    if urmp_cache_path.is_file():
        print(f"[preprocess_stage1] Loading reusable Stage 0 URMP cache from {urmp_cache_path}...", flush=True)
        u_cached = torch.load(urmp_cache_path, map_location="cpu", weights_only=False)
        urmp_train_tensors = list(u_cached["train"])
        urmp_val_tensors = list(u_cached["val"])
        if (Path(VOL_MOUNT) / "tensors" / "stage0" / "pairs_train.jsonl").is_file():
            urmp_train_pairs = load_pairs_jsonl(Path(VOL_MOUNT) / "tensors" / "stage0" / "pairs_train.jsonl")
        if (Path(VOL_MOUNT) / "tensors" / "stage0" / "pairs_val.jsonl").is_file():
            urmp_val_pairs = load_pairs_jsonl(Path(VOL_MOUNT) / "tensors" / "stage0" / "pairs_val.jsonl")
        print(f"[preprocess_stage1] Reusing {len(urmp_train_tensors)} URMP train + {len(urmp_val_tensors)} val tensors!", flush=True)
    else:
        print("[preprocess_stage1] WARNING: Stage 0 packed_cache.pt not found; proceeding without URMP.", flush=True)

    # 2. Discover GTSinger vocal pairs (real studio singing + real lyrics + MIDI & F0 guides)
    gts_dir = Path(VOL_MOUNT) / "gtsinger"
    gts_tr, gts_va = discover_gtsinger_pairs(
        gts_dir,
        languages=("English", "German", "Italian", "Spanish"),
        max_pairs_per_singer=max_pairs_per_singer,
        f0_guide_fraction=f0_guide_fraction,
        seed=seed,
    )
    print(f"[preprocess_stage1] Discovered GTSinger: {len(gts_tr)} train + {len(gts_va)} val vocal pairs.", flush=True)

    # 3. Discover GuitarSet acoustic guitar pairs
    gset_dir = Path(VOL_MOUNT) / "guitarset"
    gset_stems = discover_guitarset_stems(gset_dir) if gset_dir.is_dir() else []
    gset_tr, gset_va = ([], [])
    if gset_stems:
        gset_tr, gset_va = build_disjoint_pairs(
            gset_stems,
            window_sec=16.0,
            hop_sec=10.0,
            ref_sec=8.0,
            val_fraction=0.12,
            seed=seed,
        )
        rng = random.Random(seed)
        if len(gset_tr) > max_guitar_train:
            rng.shuffle(gset_tr)
            gset_tr = gset_tr[:max_guitar_train]
        max_g_val = max(32, int(round(max_guitar_train * 0.12)))
        if len(gset_va) > max_g_val:
            rng.shuffle(gset_va)
            gset_va = gset_va[:max_g_val]
    print(f"[preprocess_stage1] Discovered GuitarSet: {len(gset_tr)} train + {len(gset_va)} val guitar pairs.", flush=True)

    new_train_pairs = gts_tr + gset_tr
    new_val_pairs = gts_va + gset_va
    if not new_train_pairs:
        raise RuntimeError("No Stage 1 pairs found in /vol/gtsinger or /vol/guitarset. Run --stage setup_stage1 first.")

    save_pairs_jsonl(urmp_train_pairs + new_train_pairs, out_root / "pairs_train.jsonl")
    save_pairs_jsonl(urmp_val_pairs + new_val_pairs, out_root / "pairs_val.jsonl")

    # Symlink /vol/checkpoints into ACESTEP_ROOT/checkpoints
    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path="acestep-v15-base",
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer
    silence_latent = dit.silence_latent.to(device=device, dtype=dtype)

    def _vae_encode_stereo(arr_f32: np.ndarray) -> torch.Tensor:
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    def _format_prompt(instruction: str, caption: str, dur_sec: float) -> str:
        return (
            f"# Instruction\n{instruction}\n\n"
            f"# Caption\n{caption}\n\n"
            f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
        )

    def _encode_split(pairs: list[Any], split_dir: Path, label: str) -> list[dict[str, Any]]:
        from concurrent.futures import ThreadPoolExecutor

        tensors: list[dict[str, Any]] = []
        t_start = time.perf_counter()

        def _prep_audio(pair: Any) -> tuple[Any, Path, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
            out_pt = split_dir / f"{pair.pair_id}.pt"
            if out_pt.is_file():
                return pair, out_pt, None, None, None
            t_arr, g_arr, r_arr = render_pair_audio(pair, sample_rate=48000)
            return pair, out_pt, t_arr, g_arr, r_arr

        # Prefetch audio decoding + guide synth (incl. F0+RMS) in parallel across 8 CPU threads while GPU encodes
        chunk_size = 32
        done_count = 0
        with ThreadPoolExecutor(max_workers=4) as pool:
            for c0 in range(0, len(pairs), chunk_size):
                chunk = pairs[c0 : c0 + chunk_size]
                for pair, out_pt, target_arr, guide_arr, ref_arr in pool.map(_prep_audio, chunk):
                    done_count += 1
                    if target_arr is None:
                        tensors.append(torch.load(out_pt, map_location="cpu", weights_only=False))
                        continue

                    dur_sec = len(target_arr) / 48000.0
                    if dur_sec < 1.5 or float(np.sqrt(np.mean(target_arr * target_arr))) < 0.004:
                        continue

                    target_lat = _vae_encode_stereo(target_arr)
                    guide_lat = _vae_encode_stereo(guide_arr)
                    T = min(target_lat.shape[1], guide_lat.shape[1])
                    target_lat = target_lat[:, :T, :]
                    guide_lat = guide_lat[:, :T, :]

                    ref_lat = None
                    ref_order = None
                    if ref_arr is not None and len(ref_arr) >= 48000:
                        ref_lat = _vae_encode_stereo(ref_arr)
                        ref_order = torch.zeros(1, device=device, dtype=torch.long)

                    text_prompt = _format_prompt(pair.instruction, pair.caption, dur_sec)
                    lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"
                    with torch.no_grad():
                        text_hs, text_mask = encode_text(text_encoder, text_tokenizer, text_prompt, device, dtype)
                        lyr_hs, lyr_mask = encode_lyrics(text_encoder, text_tokenizer, lyrics_text, device, dtype)
                        enc_hs, enc_mask = run_encoder(
                            model,
                            text_hidden_states=text_hs,
                            text_attention_mask=text_mask,
                            lyric_hidden_states=lyr_hs,
                            lyric_attention_mask=lyr_mask,
                            device=device,
                            dtype=dtype,
                            refer_audio_hidden_states_packed=ref_lat,
                            refer_audio_order_mask=ref_order,
                        )
                        ctx_lat = build_context_latents(
                            silence_latent,
                            T,
                            device,
                            dtype,
                            src_latents=guide_lat,
                        )

                    item = {
                        "pair_id": pair.pair_id,
                        "instrument_code": pair.instrument_code,
                        "modality": pair.modality,
                        "guide_mode": getattr(pair, "guide_mode", "midi"),
                        "target_latents": target_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "context_latents": ctx_lat.squeeze(0).to(torch.bfloat16).cpu(),
                        "attention_mask": torch.ones(T, dtype=torch.bool),
                        "encoder_hidden_states": enc_hs.squeeze(0).to(torch.bfloat16).cpu(),
                        "encoder_attention_mask": enc_mask.squeeze(0).cpu(),
                    }
                    torch.save(item, out_pt)
                    tensors.append(item)
                    if done_count % 50 == 0 or done_count == len(pairs):
                        dt = time.perf_counter() - t_start
                        print(f"[preprocess_stage1:{label}] {done_count}/{len(pairs)} ({dt:.1f}s)", flush=True)
                    if done_count % 400 == 0:
                        vol.commit()
        return tensors

    new_tr_tensors = _encode_split(new_train_pairs, train_dir, "train")
    new_va_tensors = _encode_split(new_val_pairs, val_dir, "val")

    all_train = urmp_train_tensors + new_tr_tensors
    all_val = urmp_val_tensors + new_va_tensors
    packed_path = out_root / "packed_cache.pt"
    print(
        f"[preprocess_stage1] Packing combined cache -> {packed_path} "
        f"(train={len(all_train)}: urmp={len(urmp_train_tensors)}, new={len(new_tr_tensors)}; "
        f"val={len(all_val)})...",
        flush=True,
    )
    torch.save({"train": all_train, "val": all_val}, packed_path)
    vol.commit()
    return {
        "run_name": run_name,
        "urmp_train": len(urmp_train_tensors),
        "gtsinger_train": len(gts_tr),
        "guitarset_train": len(gset_tr),
        "total_train": len(all_train),
        "total_val": len(all_val),
        "packed_cache": str(packed_path),
    }


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=32768,
    timeout=3600,
)
def preprocess_urmp(
    run_name: str = "stage0",
    window_sec: float = 16.0,
    hop_sec: float = 8.0,
    max_pairs: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Build strictly disjoint URMP pairs and precompute ACE-Step 1.5 `.pt` training tensors on GPU."""
    import numpy as np
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from daw_instrument.dataset import (
        build_disjoint_pairs,
        discover_urmp_stems,
        render_pair_audio,
        save_pairs_jsonl,
    )

    urmp_dir = Path(VOL_MOUNT) / "urmp"
    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    stems = discover_urmp_stems(urmp_dir)
    if not stems:
        raise RuntimeError(f"No URMP AuSep_*.wav stems found in {urmp_dir}. Run --stage setup first.")
    print(f"[preprocess] Discovered {len(stems)} URMP solo stems across {len({s.piece_id for s in stems})} pieces.", flush=True)

    train_pairs, val_pairs = build_disjoint_pairs(
        stems,
        window_sec=window_sec,
        hop_sec=hop_sec,
        seed=seed,
    )
    if max_pairs > 0:
        train_pairs = train_pairs[:max_pairs]
        val_pairs = val_pairs[: max(4, max_pairs // 8)]
    save_pairs_jsonl(train_pairs, out_root / "pairs_train.jsonl")
    save_pairs_jsonl(val_pairs, out_root / "pairs_val.jsonl")
    print(f"[preprocess] Built {len(train_pairs)} train pairs and {len(val_pairs)} val pairs.", flush=True)

    # Symlink /vol/checkpoints into ACESTEP_ROOT/checkpoints so AceStepHandler finds cached weights
    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path="acestep-v15-base",
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer
    silence_latent = dit.silence_latent.to(device=device, dtype=dtype)

    def _vae_encode_stereo(arr_f32: np.ndarray) -> torch.Tensor:
        # arr_f32: [N, 2] float32 -> [1, T, 64]
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        # tiled_encode returns [B, 64, T] -> transpose to [B, T, 64]
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    def _format_prompt(instruction: str, caption: str, dur_sec: float) -> str:
        return (
            f"# Instruction\n{instruction}\n\n"
            f"# Caption\n{caption}\n\n"
            f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
        )

    def _encode_split(pairs: list[Any], split_dir: Path, label: str) -> list[str]:
        saved_paths: list[str] = []
        t_start = time.perf_counter()
        for idx, pair in enumerate(pairs):
            out_pt = split_dir / f"{pair.pair_id}.pt"
            if out_pt.is_file():
                saved_paths.append(str(out_pt))
                continue

            target_arr, guide_arr, ref_arr = render_pair_audio(pair, sample_rate=48000)
            dur_sec = len(target_arr) / 48000.0

            target_lat = _vae_encode_stereo(target_arr)  # [1, T, 64]
            guide_lat = _vae_encode_stereo(guide_arr)    # [1, T, 64]
            T = min(target_lat.shape[1], guide_lat.shape[1])
            target_lat = target_lat[:, :T, :]
            guide_lat = guide_lat[:, :T, :]

            ref_lat = None
            ref_order = None
            if ref_arr is not None and len(ref_arr) >= 48000:
                ref_lat = _vae_encode_stereo(ref_arr)
                ref_order = torch.zeros(1, device=device, dtype=torch.long)

            text_prompt = _format_prompt(pair.instruction, pair.caption, dur_sec)
            lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"
            with torch.no_grad():
                text_hs, text_mask = encode_text(text_encoder, text_tokenizer, text_prompt, device, dtype)
                lyr_hs, lyr_mask = encode_lyrics(text_encoder, text_tokenizer, lyrics_text, device, dtype)
                enc_hs, enc_mask = run_encoder(
                    model,
                    text_hidden_states=text_hs,
                    text_attention_mask=text_mask,
                    lyric_hidden_states=lyr_hs,
                    lyric_attention_mask=lyr_mask,
                    device=device,
                    dtype=dtype,
                    refer_audio_hidden_states_packed=ref_lat,
                    refer_audio_order_mask=ref_order,
                )
                ctx_lat = build_context_latents(
                    silence_latent,
                    T,
                    device,
                    dtype,
                    src_latents=guide_lat,
                )  # [1, T, 128]

            attn_mask = torch.ones(T, dtype=torch.bool)
            torch.save(
                {
                    "pair_id": pair.pair_id,
                    "instrument_code": pair.instrument_code,
                    "modality": pair.modality,
                    "target_latents": target_lat.squeeze(0).to(torch.bfloat16).cpu(),
                    "context_latents": ctx_lat.squeeze(0).to(torch.bfloat16).cpu(),
                    "attention_mask": attn_mask,
                    "encoder_hidden_states": enc_hs.squeeze(0).to(torch.bfloat16).cpu(),
                    "encoder_attention_mask": enc_mask.squeeze(0).cpu(),
                },
                out_pt,
            )
            saved_paths.append(str(out_pt))
            if (idx + 1) % 25 == 0 or idx + 1 == len(pairs):
                dt = time.perf_counter() - t_start
                print(f"[preprocess:{label}] {idx + 1}/{len(pairs)} ({dt:.1f}s)", flush=True)

        (split_dir / "manifest.json").write_text(
            json.dumps({"samples": saved_paths}, indent=2), encoding="utf-8"
        )
        return saved_paths

    tr_paths = _encode_split(train_pairs, train_dir, "train")
    va_paths = _encode_split(val_pairs, val_dir, "val")
    vol.commit()
    return {"train_tensors": len(tr_paths), "val_tensors": len(va_paths), "tensor_root": str(out_root)}


def _build_stage0_eval_melody() -> list[Any]:
    """Unseen 8-bar (16.0s @ 120 BPM) A-minor lyrical melody used to ear-test timbre switching across epochs."""
    from daw_instrument.guide_synth import GuideNote

    # Phrase A (bars 1-4) + Phrase B (bars 5-8) with varied durations & dynamics
    seq = [
        (0.0, 1.0, 69, 0.80), (1.0, 1.5, 72, 0.85), (1.5, 2.0, 76, 0.90),
        (2.0, 3.0, 74, 0.85), (3.0, 4.0, 72, 0.75),
        (4.0, 4.75, 71, 0.80), (4.75, 5.5, 69, 0.78), (5.5, 6.0, 67, 0.75),
        (6.0, 7.8, 64, 0.85),
        (8.0, 9.0, 65, 0.82), (9.0, 9.5, 69, 0.88), (9.5, 10.0, 72, 0.92),
        (10.0, 11.0, 76, 0.95), (11.0, 12.0, 74, 0.85),
        (12.0, 12.5, 72, 0.82), (12.5, 13.0, 71, 0.80), (13.0, 14.0, 69, 0.88),
        (14.0, 15.8, 69, 0.75),
    ]
    return [GuideNote(s, e, p, v) for s, e, p, v in seq]


def _build_stage2_poly_eval_chords() -> list[Any]:
    """Unseen 8-bar (16.0s @ 120 BPM) 4-voice Dm->Bb->C->Am->Gm->Dm->A7->Dm chord progression (block + arpeggio)."""
    from daw_instrument.guide_synth import GuideNote

    # Each bar = 2.0s @ 120 BPM
    chords = [
        (0.0, 1.9, [50, 57, 62, 65]),   # Dm
        (2.0, 3.9, [46, 53, 58, 62]),   # Bb
        (4.0, 5.9, [48, 55, 60, 64]),   # C
        (6.0, 7.9, [45, 52, 57, 60]),   # Am
        (8.0, 9.9, [43, 50, 55, 58]),   # Gm
        (10.0, 11.9, [50, 57, 62, 65]), # Dm
        (12.0, 13.9, [45, 52, 57, 61]), # A7
        (14.0, 15.8, [50, 57, 62, 65]), # Dm
    ]
    out: list[Any] = []
    for idx, (t0, t1, pitches) in enumerate(chords):
        # Alternate crisp block chords (even bars) and gently rolled arpeggiated chords (odd bars)
        stagger = 0.0 if (idx % 2 == 0) else 0.12
        for v_i, p in enumerate(pitches):
            s0 = t0 + v_i * stagger
            out.append(GuideNote(s0, t1, p, 0.78 if v_i == 0 else 0.72))
    return out


def _build_stage2_bass_eval_line() -> list[Any]:
    """Unseen 8-bar (16.0s @ 120 BPM) D-minor bassline in authentic electric/synth bass register (E1..F3)."""
    from daw_instrument.guide_synth import GuideNote

    seq = [
        (0.0, 0.9, 38, 0.88), (1.0, 1.45, 38, 0.78), (1.5, 1.95, 45, 0.82),
        (2.0, 2.9, 46, 0.86), (3.0, 3.45, 46, 0.76), (3.5, 3.95, 41, 0.80),
        (4.0, 4.9, 48, 0.86), (5.0, 5.45, 48, 0.78), (5.5, 5.95, 43, 0.80),
        (6.0, 7.8, 45, 0.85),
        (8.0, 8.9, 43, 0.88), (9.0, 9.45, 43, 0.78), (9.5, 9.95, 50, 0.82),
        (10.0, 10.9, 38, 0.86), (11.0, 11.45, 45, 0.80), (11.5, 11.95, 50, 0.82),
        (12.0, 12.9, 45, 0.88), (13.0, 13.45, 49, 0.82), (13.5, 13.95, 52, 0.84),
        (14.0, 15.8, 38, 0.86),
    ]
    return [GuideNote(s, e, p, v) for s, e, p, v in seq]


def _render_eval_grid(
    dit: Any,
    eval_dir: Path,
    epoch_tag: str,
    val_refs: dict[str, dict[str, Any]],
    *,
    config_path: str = "acestep-v15-base",
) -> dict[str, Any]:
    """Render unseen monophonic, bass, and polyphonic eval guides across target instruments & vocals."""
    import soundfile as sf
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION
    from daw_instrument.eval import measure_chroma_fidelity, measure_pitch_fidelity
    from daw_instrument.guide_synth import render_notes_to_guide

    eval_dir.mkdir(parents=True, exist_ok=True)
    guides: dict[str, tuple[Path, Any]] = {}
    guide_builders = {
        "melody": ("eval_melody_guide.wav", _build_stage0_eval_melody, "A minor"),
        "poly_chords": ("eval_poly_chords_guide.wav", _build_stage2_poly_eval_chords, "D minor"),
        "bass": ("eval_bass_guide.wav", _build_stage2_bass_eval_line, "D minor"),
    }
    needed_kinds = {str(spec.get("guide_kind", "melody")) for spec in val_refs.values()}
    for kind in needed_kinds:
        fname, builder, _ks = guide_builders.get(kind, guide_builders["melody"])
        gwav = eval_dir / fname
        gaudio = render_notes_to_guide(builder(), 16.0, sample_rate=48000)
        if not gwav.is_file():
            sf.write(gwav, gaudio, 48000, subtype="PCM_24")
        guides[kind] = (gwav, gaudio)

    metrics: dict[str, Any] = {}

    for inst_code, spec in val_refs.items():
        guide_kind = str(spec.get("guide_kind", "melody"))
        guide_wav, guide_audio = guides[guide_kind]
        keyscale = guide_builders.get(guide_kind, guide_builders["melody"])[2]

        ref_wav_path = spec.get("ref_wav")
        caption = str(spec["caption"])
        lyrics = str(spec.get("lyrics", "[Instrumental]"))
        vocal_language = str(spec.get("vocal_language", "unknown"))
        instrumental = bool(spec.get("instrumental", lyrics.strip().lower() == "[instrumental]"))
        is_turbo = "turbo" in config_path.lower()
        is_xl = "xl" in config_path.lower()
        cfg_scale = 1.0 if is_turbo else float(spec.get("guidance_scale", 2.0))
        eval_mode = str(spec.get("eval_mode", "poly" if guide_kind == "poly_chords" else ("bass" if guide_kind == "bass" else "mono")))

        params = GenerationParams(
            task_type="lego",
            instruction=SUPER_INSTRUMENT_INSTRUCTION,
            src_audio=str(guide_wav),
            reference_audio=ref_wav_path,
            repainting_start=0.0,
            repainting_end=16.0,
            caption=caption,
            lyrics=lyrics,
            instrumental=instrumental,
            vocal_language=vocal_language,
            bpm=120,
            keyscale=keyscale,
            timesignature="4",
            duration=16.0,
            inference_steps=8 if is_turbo else 40,
            guidance_scale=cfg_scale,
            use_adg=(not is_turbo),
            shift=3.0 if (is_turbo or is_xl) else 1.0,
            seed=1234,
            thinking=False,
        )
        cfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[1234], audio_format="flac")
        res = generate_music(dit, llm_handler=None, params=params, config=cfg, save_dir=str(eval_dir / "tmp"))
        if res.success and res.audios:
            out_flac = eval_dir / f"{epoch_tag}_{inst_code}.flac"
            shutil.copyfile(res.audios[0]["path"], out_flac)
            gen_arr, _ = sf.read(out_flac, always_2d=True, dtype="float32")
            chroma = measure_chroma_fidelity(guide_audio, gen_arr, 48000)
            entry: dict[str, Any] = {
                "file": out_flac.name,
                "cfg": cfg_scale,
                "eval_mode": eval_mode,
                "chroma_cosine": round(chroma["chroma_cosine"], 3),
                "top_pc_match": round(chroma["top_pc_in_guide_top4"], 3),
            }
            if eval_mode in ("mono", "bass"):
                fmin = 35.0 if eval_mode == "bass" else 65.0
                pf = measure_pitch_fidelity(guide_audio, gen_arr, 48000, fmin=fmin)
                entry["within_1_semitone"] = round(pf["within_1_semitone"], 3)
                entry["oct_fold"] = round(pf["within_1_semitone_octave_folded"], 3)
                entry["median_cents_err"] = round(pf["median_cents_err"], 1)
            metrics[inst_code] = entry
            print(f"[eval:{epoch_tag}] {inst_code}: {entry}", flush=True)
    return metrics


def _train_lora_core(
    *,
    run_name: str = "stage0",
    config_path: str = "acestep-v15-base",
    epochs: int = 20,
    lr: float = 1.5e-4,
    rank: int = 16,
    alpha: int = 32,
    batch_size: int = 8,
    grad_accum: int = 2,
    cfg_dropout: float = 0.15,
    eval_every: int = 5,
    balance_strength: float = 0.75,
    epoch_samples: int = 0,
    seed: int = 42,
    init_from_adapter: str = "",
) -> dict[str, Any]:
    """Train continuous flow-matching PEFT LoRA on frozen 2B or 4B XL ACE-Step 1.5 with family-balanced sampling."""
    from concurrent.futures import ThreadPoolExecutor

    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from daw_core.store import read_audio_file
    from daw_instrument.dataset import (
        SLAKH_INSTRUMENTS,
        URMP_INSTRUMENTS,
        build_balanced_epoch_indices,
        load_pairs_jsonl,
        summarize_family_distribution,
    )
    from peft import LoraConfig, PeftModel, get_peft_model

    torch.manual_seed(seed)
    random.seed(seed)

    tensor_root = Path(VOL_MOUNT) / "tensors" / run_name
    cache_manifest = tensor_root / "cache_manifest.json"
    packed_cache = tensor_root / "packed_cache.pt"
    train_files = sorted((tensor_root / "train").glob("*.pt")) if (tensor_root / "train").is_dir() else []
    val_files = sorted((tensor_root / "val").glob("*.pt")) if (tensor_root / "val").is_dir() else []
    if not cache_manifest.is_file() and not packed_cache.is_file() and not train_files:
        raise RuntimeError(f"No preprocessed tensors/cache found in {tensor_root}. Run preprocess first.")

    run_dir = Path(VOL_MOUNT) / "runs" / run_name
    eval_dir = run_dir / "eval_audio"
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    # Link checkpoints into ACESTEP_ROOT
    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")

    # Build consistent ear-test suite across epochs (instruments + English vocals + Zero-Shot Finnish vocals!)
    val_refs: dict[str, dict[str, Any]] = {}
    all_pairs = []
    if (tensor_root / "pairs_val.jsonl").is_file():
        all_pairs += load_pairs_jsonl(tensor_root / "pairs_val.jsonl")
    if (tensor_root / "pairs_train.jsonl").is_file():
        all_pairs += load_pairs_jsonl(tensor_root / "pairs_train.jsonl")

    def _extract_ref_wav(inst_code: str, out_name: str) -> tuple[str | None, str | None]:
        match = next((p for p in all_pairs if p.instrument_code == inst_code and p.ref_audio_path), None)
        if match is None:
            match = next((p for p in all_pairs if p.instrument_code == inst_code), None)
        if match is None:
            return None, None
        ref_src = match.ref_audio_path or match.target_audio_path
        r0 = match.ref_start_sec if match.ref_audio_path else match.target_start_sec
        r1 = match.ref_end_sec if match.ref_audio_path else min(match.target_end_sec, match.target_start_sec + 8.0)
        if not Path(ref_src).is_file():
            return None, match.caption
        arr, sr = read_audio_file(ref_src, target_sr=48000)
        seg = arr[int(r0 * sr) : int(r1 * sr)]
        ref_wav = eval_dir / f"ref_{out_name}.wav"
        sf.write(ref_wav, seg, 48000, subtype="PCM_24")
        return str(ref_wav), match.caption

    has_vocals = any(p.instrument_code.startswith("voc_") for p in all_pairs)
    has_guitar = any(p.instrument_code == "gtr_ac" for p in all_pairs)
    has_slakh = any(p.instrument_code in ("piano_ac", "epiano", "gtr_el_dist", "bass_el", "synth_lead", "synth_pad") for p in all_pairs)

    if has_slakh:
        # Stage 2 comprehensive mono + bass + polyphonic chordal ear-test suite
        vn_rw, _ = _extract_ref_wav("vn", "vn")
        val_refs["vn"] = {
            "ref_wav": vn_rw,
            "caption": URMP_INSTRUMENTS["vn"][1],
            "guide_kind": "melody",
            "eval_mode": "mono",
            "guidance_scale": 2.0,
        }
        val_refs["voc_fi"] = {
            "ref_wav": None,
            "caption": "solo expressive female pop singing voice in finnish, clean dry studio acapella vocals only, no instruments",
            "lyrics": "[Verse]\nOnko oikein kysyä\nmiksi minut on tehty tällaiseksi\nolen kaunis ja vahva\nja laulan tämän yön yli",
            "vocal_language": "fi",
            "instrumental": False,
            "guide_kind": "melody",
            "eval_mode": "mono",
            "guidance_scale": 2.5,
        }
        val_refs["voc_fi_spoken"] = {
            "ref_wav": None,
            "caption": "solo natural expressive female spoken word voice in finnish, clear crisp native finnish pronunciation, dry studio vocal only, no instruments",
            "lyrics": "[Spoken Word]\nOlen kukkanen.\nÄlä haista mua, pliis.\nOstithan niitä konvehteja?",
            "vocal_language": "fi",
            "instrumental": False,
            "guide_kind": "melody",
            "eval_mode": "mono",
            "guidance_scale": 2.2,
        }
        for code in ("gtr_el_dist", "synth_lead"):
            rw, _ = _extract_ref_wav(code, code)
            val_refs[code] = {
                "ref_wav": rw,
                "caption": SLAKH_INSTRUMENTS[code][1],
                "guide_kind": "melody",
                "eval_mode": "mono",
                "guidance_scale": 2.0,
            }
        bass_rw, _ = _extract_ref_wav("bass_el", "bass_el")
        val_refs["bass_el"] = {
            "ref_wav": bass_rw,
            "caption": SLAKH_INSTRUMENTS["bass_el"][1],
            "guide_kind": "bass",
            "eval_mode": "bass",
            "guidance_scale": 2.0,
        }
        for code in ("piano_ac", "epiano", "synth_pad"):
            rw, _ = _extract_ref_wav(code, code)
            val_refs[f"{code}_poly"] = {
                "ref_wav": rw,
                "caption": SLAKH_INSTRUMENTS[code][1],
                "guide_kind": "poly_chords",
                "eval_mode": "poly",
                "guidance_scale": 2.0,
            }
    elif has_vocals or has_guitar:
        # Stage 1 multi-family ear-test suite: Violin, Trumpet, Acoustic Guitar, English Vocals, Zero-Shot Finnish Vocals
        for inst_code in ("vn", "tpt"):
            rw, cap = _extract_ref_wav(inst_code, inst_code)
            _, default_cap = URMP_INSTRUMENTS[inst_code]
            val_refs[inst_code] = {
                "ref_wav": rw,
                "caption": default_cap,
                "lyrics": "[Instrumental]",
                "vocal_language": "unknown",
                "instrumental": True,
                "guidance_scale": 2.0,
            }
        gtr_rw, gtr_cap = _extract_ref_wav("gtr_ac", "gtr_ac")
        val_refs["gtr_ac"] = {
            "ref_wav": gtr_rw,
            "caption": gtr_cap or "solo warm expressive steel-string acoustic guitar melody, fingerstyle, clean studio recording",
            "lyrics": "[Instrumental]",
            "vocal_language": "unknown",
            "instrumental": True,
            "guidance_scale": 2.0,
        }
        voc_rw, voc_cap = _extract_ref_wav("voc_en", "voc_en")
        val_refs["voc_en"] = {
            "ref_wav": voc_rw,
            "caption": voc_cap or "solo expressive female alto pop singing voice in english, clean dry studio acapella vocals only, no instruments",
            "lyrics": "[Verse]\nWhere the north wind meets the sea\nCome my darling homeward bound\nIn the silence hear the melody\nSoftly calling out your name",
            "vocal_language": "en",
            "instrumental": False,
            "guidance_scale": 2.5,
        }
        # Zero-Shot Finnish Vocals (never in GTSinger — tests cross-lingual generalization!)
        val_refs["voc_fi"] = {
            "ref_wav": None,
            "caption": "solo expressive female pop singing voice in finnish, clean dry studio acapella vocals only, no instruments",
            "lyrics": "[Verse]\nOnko oikein kysyä\nmiksi minut on tehty tällaiseksi\nolen kaunis ja vahva\nja laulan tämän yön yli",
            "vocal_language": "fi",
            "instrumental": False,
            "guidance_scale": 2.5,
        }
    else:
        for target_inst in ("vn", "tpt", "vc", "cl", "fl", "sax"):
            if len(val_refs) >= 4:
                break
            rw, cap = _extract_ref_wav(target_inst, target_inst)
            if rw is not None:
                _, default_cap = URMP_INSTRUMENTS.get(target_inst, (target_inst, cap or target_inst))
                val_refs[target_inst] = {
                    "ref_wav": rw,
                    "caption": default_cap,
                    "lyrics": "[Instrumental]",
                    "vocal_language": "unknown",
                    "instrumental": True,
                    "guidance_scale": 2.0,
                }

    print(
        f"[train] run={run_name} batch_size={batch_size}, grad_accum={grad_accum}, rank={rank}, alpha={alpha}. "
        f"Eval targets: {list(val_refs)}",
        flush=True,
    )

    # Fast tensor load: supports sharded cache_manifest.json (Stage 2), single packed_cache.pt, or individual .pt files
    t_load0 = time.perf_counter()
    if cache_manifest.is_file():
        manifest = json.loads(cache_manifest.read_text(encoding="utf-8"))
        train_data: list[dict[str, Any]] = []
        val_data: list[dict[str, Any]] = []
        for shard_p in manifest.get("shards", []):
            print(f"[train] Loading tensor shard {shard_p}...", flush=True)
            cached = torch.load(shard_p, map_location="cpu", weights_only=False)
            train_data.extend(cached["train"])
            val_data.extend(cached["val"])
        enc_override_paths: list[str] = []
        if manifest.get("encoder_override"):
            enc_override_paths.append(str(manifest["encoder_override"]))
        for ep in manifest.get("encoder_overrides", []):
            if str(ep) not in enc_override_paths:
                enc_override_paths.append(str(ep))
        if enc_override_paths:
            enc_map: dict[str, Any] = {}
            for ep in enc_override_paths:
                print(f"[train] Loading model-specific encoder_override from {ep}...", flush=True)
                enc_map.update(torch.load(ep, map_location="cpu", weights_only=False))
            matched_tr = matched_va = 0
            filtered_tr: list[dict[str, Any]] = []
            filtered_va: list[dict[str, Any]] = []
            for s in train_data:
                ov = enc_map.get(s.get("pair_id"))
                if ov is not None:
                    s["encoder_hidden_states"], s["encoder_attention_mask"] = ov
                    filtered_tr.append(s)
                    matched_tr += 1
            for s in val_data:
                ov = enc_map.get(s.get("pair_id"))
                if ov is not None:
                    s["encoder_hidden_states"], s["encoder_attention_mask"] = ov
                    filtered_va.append(s)
                    matched_va += 1
            print(
                f"[train] Applied encoder_override ({len(enc_override_paths)} files): train={matched_tr}/{len(train_data)}, val={matched_va}/{len(val_data)}",
                flush=True,
            )
            train_data, val_data = filtered_tr, filtered_va
            del enc_map
        print(
            f"[train] Loaded {len(manifest.get('shards', []))} shards "
            f"({len(train_data)} train, {len(val_data)} val) in {time.perf_counter()-t_load0:.1f}s",
            flush=True,
        )
    elif packed_cache.is_file():
        print(f"[train] Loading packed tensor cache from {packed_cache}...", flush=True)
        cached = torch.load(packed_cache, map_location="cpu", weights_only=False)
        train_data, val_data = cached["train"], cached["val"]
        print(f"[train] Loaded packed cache ({len(train_data)} train, {len(val_data)} val) in {time.perf_counter()-t_load0:.1f}s", flush=True)
    else:
        print(f"[train] Parallel-loading {len(train_files) + len(val_files)} .pt tensors (16 threads)...", flush=True)

        def _load_one(p: Path) -> dict[str, Any]:
            return torch.load(p, map_location="cpu", weights_only=False)

        with ThreadPoolExecutor(max_workers=16) as pool:
            train_data = list(pool.map(_load_one, train_files))
            val_data = list(pool.map(_load_one, val_files))
        print(f"[train] Loaded {len(train_data)} train + {len(val_data)} val in {time.perf_counter()-t_load0:.1f}s. Saving packed cache...", flush=True)
        torch.save({"train": train_data, "val": val_data}, packed_cache)
        vol.commit()

    train_inst_codes = [str(s.get("instrument_code", "other")) for s in train_data]
    eff_epoch_size = epoch_samples if (epoch_samples and epoch_samples > 0) else len(train_data)
    raw_family_dist = summarize_family_distribution(train_inst_codes)
    preview_idx = build_balanced_epoch_indices(
        train_inst_codes,
        epoch_size=eff_epoch_size,
        balance_strength=balance_strength,
        seed=seed + 1,
    )
    balanced_family_dist = summarize_family_distribution([train_inst_codes[i] for i in preview_idx])
    print(f"[train] Raw family distribution ({len(train_data)}): {raw_family_dist}", flush=True)
    print(
        f"[train] Balanced epoch distribution (strength={balance_strength}, epoch_size={eff_epoch_size}): "
        f"{balanced_family_dist}",
        flush=True,
    )

    # Epoch 0 baseline ear-test BEFORE LoRA injection (reuse if already generated)
    eval_history: dict[str, Any] = {}
    if not (eval_dir / "epoch_00_vn.flac").is_file():
        eval_history["epoch_00"] = _render_eval_grid(dit, eval_dir, "epoch_00", val_refs, config_path=config_path)
        vol.commit()
    else:
        print("[train] epoch_00 baseline eval audio already exists on Volume, skipping re-render.", flush=True)

    # Freeze base model & inject (or warm-start from) PEFT LoRA into DiT decoder
    model = dit.model
    model.requires_grad_(False)
    if init_from_adapter and Path(init_from_adapter).is_dir():
        print(f"[train] Warm-starting PEFT LoRA from existing adapter: {init_from_adapter}", flush=True)
        model.decoder = PeftModel.from_pretrained(model.decoder, init_from_adapter, is_trainable=True)
    else:
        peft_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        model.decoder = get_peft_model(model.decoder, peft_cfg)
    model.decoder.print_trainable_parameters()

    device = dit.device
    dtype = dit.dtype
    null_emb = model.null_condition_emb.to(device=device, dtype=dtype)

    trainable = [p for p in model.decoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    batches_per_epoch = max(1, math.ceil(eff_epoch_size / batch_size))
    total_opt_steps = max(1, (batches_per_epoch * epochs) // max(1, grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=lr * 0.1)

    def _collate(samples: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = len(samples)
        max_T = max(s["target_latents"].shape[0] for s in samples)
        max_L = max(s["encoder_hidden_states"].shape[0] for s in samples)
        D = samples[0]["encoder_hidden_states"].shape[1]

        x0 = torch.zeros((B, max_T, 64), dtype=dtype)
        ctx = torch.zeros((B, max_T, 128), dtype=dtype)
        attn = torch.zeros((B, max_T), dtype=dtype)
        enc_hs = torch.zeros((B, max_L, D), dtype=dtype)
        enc_mask = torch.zeros((B, max_L), dtype=dtype)

        for i, s in enumerate(samples):
            t_len = s["target_latents"].shape[0]
            l_len = s["encoder_hidden_states"].shape[0]
            x0[i, :t_len] = s["target_latents"].to(dtype)
            ctx[i, :t_len] = s["context_latents"].to(dtype)
            attn[i, :t_len] = s["attention_mask"].to(dtype)
            enc_hs[i, :l_len] = s["encoder_hidden_states"].to(dtype)
            enc_mask[i, :l_len] = s["encoder_attention_mask"].to(dtype)

        return (
            x0.to(device, non_blocking=True),
            ctx.to(device, non_blocking=True),
            attn.to(device, non_blocking=True),
            enc_hs.to(device, non_blocking=True),
            enc_mask.to(device, non_blocking=True),
        )

    is_turbo = "turbo" in config_path.lower()
    eff_cfg_dropout = 0.0 if is_turbo else cfg_dropout
    # Official ACE-Step 1.5 Turbo shift=3.0 discrete 8-step schedule (matches inference!)
    turbo_timesteps = torch.tensor(
        [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75, 0.6428571428571429, 0.5, 0.3],
        device=device,
        dtype=dtype,
    )

    def _batch_loss(samples: list[dict[str, Any]], apply_cfg_drop: bool) -> torch.Tensor:
        x0, ctx, attn, enc_hs, enc_mask = _collate(samples)
        B = x0.shape[0]

        if apply_cfg_drop and eff_cfg_dropout > 0.0:
            drop_mask = (torch.rand((B, 1, 1), device=device) < eff_cfg_dropout)
            enc_hs = torch.where(drop_mask, null_emb.expand_as(enc_hs), enc_hs)

        x1 = torch.randn_like(x0)
        if is_turbo:
            t_idx = torch.randint(0, turbo_timesteps.shape[0], (B,), device=device)
            t = turbo_timesteps[t_idx]
        else:
            t = torch.sigmoid(torch.randn((B,), device=device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3).to(dtype)
        t_ = t.view(B, 1, 1)
        xt = t_ * x1 + (1.0 - t_) * x0

        with torch.autocast(device_type="cuda", dtype=dtype):
            pred_v = model.decoder(
                hidden_states=xt,
                timestep=t,
                timestep_r=t,
                attention_mask=attn,
                encoder_hidden_states=enc_hs,
                encoder_attention_mask=enc_mask,
                context_latents=ctx,
            )[0]
            target_v = x1 - x0
            sq_err = (pred_v.float() - target_v.float()) ** 2  # [B, T, 64]
            mask3 = attn.float().unsqueeze(-1)
            loss = (sq_err * mask3).sum() / (mask3.sum() * 64.0 + 1e-8)
        return loss

    t_train0 = time.perf_counter()
    loss_log: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.decoder.train()
        epoch_indices = build_balanced_epoch_indices(
            train_inst_codes,
            epoch_size=eff_epoch_size,
            balance_strength=balance_strength,
            seed=seed + epoch,
        )
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for b_idx in range(0, len(epoch_indices), batch_size):
            batch_idx = epoch_indices[b_idx : b_idx + batch_size]
            batch_samples = [train_data[i] for i in batch_idx]
            loss = _batch_loss(batch_samples, apply_cfg_drop=True)
            (loss / float(grad_accum)).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if n_batches % grad_accum == 0 or (b_idx + batch_size) >= len(epoch_indices):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if n_batches % 50 == 0 or n_batches == 1:
                print(
                    f"  [epoch {epoch:02d}/{epochs:02d} batch {n_batches:03d}/{batches_per_epoch:03d}] "
                    f"avg_loss={running_loss / n_batches:.4f} ({time.perf_counter()-t_ep0:.1f}s)",
                    flush=True,
                )

        avg_train = running_loss / max(1, n_batches)

        # Validation loss (mini-batched)
        model.decoder.eval()
        val_loss = 0.0
        val_batches = 0
        with torch.no_grad():
            for vb_idx in range(0, len(val_data), batch_size):
                val_loss += float(_batch_loss(val_data[vb_idx : vb_idx + batch_size], apply_cfg_drop=False).item())
                val_batches += 1
        avg_val = val_loss / max(1, val_batches)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.perf_counter() - t_ep0
        loss_log.append({"epoch": epoch, "train_loss": round(avg_train, 5), "val_loss": round(avg_val, 5), "lr": cur_lr, "sec": round(ep_sec, 1)})
        print(
            f"[epoch {epoch:02d}/{epochs:02d}] train={avg_train:.4f} val={avg_val:.4f} lr={cur_lr:.2e} "
            f"(ep={ep_sec:.1f}s total={time.perf_counter()-t_train0:.0f}s)",
            flush=True,
        )

        if epoch % eval_every == 0 or epoch == epochs:
            ckpt_out = run_dir / f"epoch_{epoch:03d}" / "adapter"
            ckpt_out.parent.mkdir(parents=True, exist_ok=True)
            model.decoder.save_pretrained(str(ckpt_out))
            eval_history[f"epoch_{epoch:03d}"] = _render_eval_grid(dit, eval_dir, f"epoch_{epoch:03d}", val_refs, config_path=config_path)
            vol.commit()

    final_adapter = run_dir / "final" / "adapter"
    final_adapter.parent.mkdir(parents=True, exist_ok=True)
    model.decoder.save_pretrained(str(final_adapter))
    summary = {
        "run_name": run_name,
        "config_path": config_path,
        "epochs": epochs,
        "rank": rank,
        "alpha": alpha,
        "batch_size": batch_size,
        "balance_strength": balance_strength,
        "epoch_samples": eff_epoch_size,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "raw_family_distribution": raw_family_dist,
        "balanced_epoch_distribution": balanced_family_dist,
        "final_adapter": str(final_adapter),
        "eval_history": eval_history,
        "loss_log": loss_log,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[train] DONE! Saved final PEFT LoRA adapter ({config_path}) to {final_adapter}", flush=True)
    return summary


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=49152,
    timeout=10800,
)
def train_lora(
    run_name: str = "stage0",
    epochs: int = 20,
    lr: float = 1.5e-4,
    rank: int = 16,
    alpha: int = 32,
    batch_size: int = 8,
    grad_accum: int = 2,
    cfg_dropout: float = 0.15,
    eval_every: int = 5,
    balance_strength: float = 0.75,
    epoch_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 2B `acestep-v15-base` LoRA on A100-40GB."""
    return _train_lora_core(
        run_name=run_name,
        config_path="acestep-v15-base",
        epochs=epochs,
        lr=lr,
        rank=rank,
        alpha=alpha,
        batch_size=batch_size,
        grad_accum=grad_accum,
        cfg_dropout=cfg_dropout,
        eval_every=eval_every,
        balance_strength=balance_strength,
        epoch_samples=epoch_samples,
        seed=seed,
    )


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    memory=65536,
    timeout=10800,
)
def train_lora_xl(
    run_name: str = "stage2_xl_super",
    epochs: int = 20,
    lr: float = 1.2e-4,
    rank: int = 48,
    alpha: int = 96,
    batch_size: int = 8,
    grad_accum: int = 2,
    cfg_dropout: float = 0.15,
    eval_every: int = 5,
    balance_strength: float = 0.75,
    epoch_samples: int = 4800,
    seed: int = 42,
    init_from_adapter: str = "",
) -> dict[str, Any]:
    """Train 4B XL `acestep-v15-xl-base` LoRA on H100 (80 GB VRAM)."""
    return _train_lora_core(
        run_name=run_name,
        config_path="acestep-v15-xl-base",
        epochs=epochs,
        lr=lr,
        rank=rank,
        alpha=alpha,
        batch_size=batch_size,
        grad_accum=grad_accum,
        cfg_dropout=cfg_dropout,
        eval_every=eval_every,
        balance_strength=balance_strength,
        epoch_samples=epoch_samples,
        seed=seed,
        init_from_adapter=init_from_adapter,
    )


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=49152,
    timeout=10800,
)
def train_lora_turbo(
    run_name: str = "stage2_turbo_super",
    epochs: int = 20,
    lr: float = 1.5e-4,
    rank: int = 48,
    alpha: int = 96,
    batch_size: int = 8,
    grad_accum: int = 2,
    eval_every: int = 5,
    balance_strength: float = 0.75,
    epoch_samples: int = 4800,
    seed: int = 42,
    init_from_adapter: str = "",
) -> dict[str, Any]:
    """Train 2B 8-step distilled `acestep-v15-turbo` Super-Instrument LoRA on A100-40GB."""
    return _train_lora_core(
        run_name=run_name,
        config_path="acestep-v15-turbo",
        epochs=epochs,
        lr=lr,
        rank=rank,
        alpha=alpha,
        batch_size=batch_size,
        grad_accum=grad_accum,
        cfg_dropout=0.0,
        eval_every=eval_every,
        balance_strength=balance_strength,
        epoch_samples=epoch_samples,
        seed=seed,
        init_from_adapter=init_from_adapter,
    )


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    cpu=4,
    memory=16384,
    timeout=5400,
)
def setup_stage5_fi_vocal(
    max_cv: int = 3000,
    max_eurospeech: int = 3600,
    max_css10: int = 1800,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Download & quality-filter high-bandwidth (22-48 kHz) multi-speaker Finnish speech for Stage 5.

    Drops 16 kHz FLEURS completely so Finnish vocals retain crisp 6-14 kHz consonant sibilance!
    All 3 sources are publicly accessible (`gated=False`) on HuggingFace Hub:
      1. `fsicoli/common_voice_22_0` (`fi`, native 32-48 kHz MP3, CC0, diverse speakers)
      2. `disco-eth/EuroSpeech-24kHz` (`finland/`, 24 kHz, 150 parquet shards, multi-speaker)
      3. `davidguzmanr/CSS10-Multilingual-LJSpeech` (`Finnish/`, 22.05 kHz studio audiobook, all 7 shards)
    """
    import csv
    import io
    import re
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfApi, hf_hub_download
    from daw_instrument.guide_synth import extract_f0_rms

    fi_root = Path(VOL_MOUNT) / "finnish_vocal_hq"
    manifest_p = fi_root / "manifest.jsonl"
    if manifest_p.is_file() and not force_refresh:
        n_lines = sum(1 for ln in manifest_p.read_text(encoding="utf-8").splitlines() if ln.strip())
        if n_lines >= 4000:
            print(f"[setup_stage5_fi_vocal] Already prepared ({n_lines} items), skipping.", flush=True)
            return {"finnish_root": str(fi_root), "items": n_lines, "skipped": True}

    fi_root.mkdir(parents=True, exist_ok=True)
    api = HfApi()

    def _clean_text(raw: Any) -> str:
        txt = re.sub(r"\s+", " ", str(raw or "")).strip()
        if len(txt) < 12 or len(txt.split()) < 3 or len(txt) > 260:
            return ""
        if re.search(r"[0-9]|http|www\.|\[|\]|\{|\}|@|#", txt, re.IGNORECASE):
            return ""
        letters = re.findall(r"[a-zA-ZäöåÄÖÅ]", txt)
        if len(letters) < 10:
            return ""
        return txt

    def _decode_audio(raw_bytes: bytes) -> tuple[np.ndarray, int] | None:
        if not raw_bytes:
            return None
        try:
            arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            return arr.astype(np.float32), int(sr)
        except Exception:
            pass
        try:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", "pipe:0", "-ac", "1", "-f", "wav", "pipe:1"],
                input=raw_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            arr, sr = sf.read(io.BytesIO(proc.stdout), dtype="float32", always_2d=False)
            if arr.ndim == 2:
                arr = arr.mean(axis=1)
            return arr.astype(np.float32), int(sr)
        except Exception:
            return None

    def _inspect_quality(arr: np.ndarray, sr: int, min_hi_band_db: float = -46.0) -> dict[str, Any] | None:
        if sr < 22050 or len(arr) < int(2.8 * sr):
            return None
        dur = float(len(arr)) / float(sr)
        if dur < 2.8 or dur > 16.5:
            return None
        rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
        if rms < 0.008:
            return None
        clip_frac = float(np.mean(np.abs(arr) >= 0.995))
        if clip_frac > 0.015:
            return None

        frame_n = max(512, int(0.04 * sr))
        hop_n = frame_n // 2
        n_frames = max(1, (len(arr) - frame_n) // hop_n)
        if n_frames < 8:
            return None
        f_rms = np.array(
            [float(np.sqrt(np.mean(arr[i * hop_n : i * hop_n + frame_n] ** 2))) for i in range(n_frames)],
            dtype=np.float32,
        )
        max_r = float(np.max(f_rms)) + 1e-9
        active_idx = np.where(f_rms >= 0.08 * max_r)[0]
        voiced_ratio = float(len(active_idx)) / float(n_frames)
        if voiced_ratio < 0.30 or len(active_idx) < 6:
            return None

        # High-frequency consonant/sibilant energy check (4.5..10.5 kHz in top-15% brightest frames)
        # Rejects 8 kHz telephone/muffled audio while keeping natural deep male & studio voices!
        sel = active_idx[np.linspace(0, len(active_idx) - 1, min(32, len(active_idx)), dtype=int)]
        win = np.hanning(frame_n).astype(np.float32)
        freqs = np.fft.rfftfreq(frame_n, d=1.0 / float(sr))
        hi_mask = (freqs >= 4500.0) & (freqs <= min(10500.0, 0.48 * sr))
        hi_ratios: list[float] = []
        rolloffs: list[float] = []
        for idx in sel:
            seg = arr[idx * hop_n : idx * hop_n + frame_n] * win
            pwr = np.abs(np.fft.rfft(seg)) ** 2
            tot = float(np.sum(pwr))
            if tot <= 1e-12:
                continue
            hi_ratios.append(float(np.sum(pwr[hi_mask])) / tot)
            csum = np.cumsum(pwr) / tot
            r_idx = int(np.searchsorted(csum, 0.95))
            rolloffs.append(float(freqs[min(r_idx, len(freqs) - 1)]))
        if not hi_ratios:
            return None
        hi_p85 = float(np.percentile(hi_ratios, 85))
        hi_band_db = 10.0 * math.log10(max(1e-10, hi_p85))
        if hi_band_db < min_hi_band_db:
            return None
        rolloff95 = float(np.percentile(rolloffs, 90))

        # Estimate gender from median voiced F0 when source metadata doesn't provide it
        f0, _ = extract_f0_rms(arr, sr, hop_sec=0.03, fmin=65.0, fmax=420.0)
        v_f0 = f0[f0 > 65.0]
        med_f0 = float(np.median(v_f0)) if len(v_f0) >= 5 else 0.0
        gender_f0 = "male" if (65.0 < med_f0 < 165.0) else ("female" if med_f0 >= 175.0 else "unknown")
        return {
            "duration_sec": round(dur, 3),
            "sample_rate": int(sr),
            "rms": round(rms, 4),
            "hi_band_db": round(hi_band_db, 2),
            "rolloff95_hz": round(rolloff95, 1),
            "voiced_ratio": round(voiced_ratio, 3),
            "gender_f0": gender_f0,
            "med_f0": round(med_f0, 1),
        }

    records: list[dict[str, Any]] = []
    source_stats: dict[str, int] = {}
    seen_texts: set[str] = set()

    # 1. Mozilla Common Voice 22.0 Finnish (`fsicoli/common_voice_22_0`, native 32-48 kHz MP3, CC0!)
    cv_dir = fi_root / "common_voice"
    cv_dir.mkdir(parents=True, exist_ok=True)
    cv_added = 0
    cv_rejected = 0
    cv_spk_counts: dict[str, int] = {}
    for split in ("train", "dev", "test", "other"):
        if cv_added >= max_cv:
            break
        try:
            tsv_local = hf_hub_download("fsicoli/common_voice_22_0", f"transcript/fi/{split}.tsv", repo_type="dataset")
            tar_local = hf_hub_download("fsicoli/common_voice_22_0", f"audio/fi/{split}/fi_{split}_0.tar", repo_type="dataset")
        except Exception as exc:
            print(f"[setup_stage5:common_voice] Split {split} unavailable: {exc}", flush=True)
            continue

        meta_by_name: dict[str, dict[str, str]] = {}
        with open(tsv_local, "r", encoding="utf-8", errors="ignore") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                p_name = Path(str(row.get("path") or "")).name
                if not p_name:
                    continue
                if int(row.get("down_votes") or 0) > 0:
                    continue
                meta_by_name[p_name] = row

        print(f"[setup_stage5:common_voice] Scanning {split} ({len(meta_by_name)} clean metadata rows)...", flush=True)
        with tarfile.open(tar_local, "r:*") as tf:
            for member in tf:
                if cv_added >= max_cv:
                    break
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                row = meta_by_name.get(fname)
                if row is None:
                    continue
                txt = _clean_text(row.get("sentence"))
                if not txt or txt.lower() in seen_texts:
                    continue
                cid = str(row.get("client_id") or "")[:16]
                spk_id = f"cv_{cid}" if cid else f"cv_{split}_{cv_added // 20}"
                if cv_spk_counts.get(spk_id, 0) >= 35:
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                decoded = _decode_audio(fobj.read())
                if decoded is None:
                    cv_rejected += 1
                    continue
                arr, sr = decoded
                if sr < 24000:
                    cv_rejected += 1
                    continue
                q = _inspect_quality(arr, sr, min_hi_band_db=-44.0)
                if q is None:
                    cv_rejected += 1
                    continue

                raw_gen = str(row.get("gender") or "").strip().lower()
                if "female" in raw_gen:
                    gender = "female"
                elif "male" in raw_gen:
                    gender = "male"
                else:
                    gender = q["gender_f0"]

                out_wav = cv_dir / f"cv_{split}_{cv_added:05d}.wav"
                if not out_wav.is_file():
                    pk = float(np.max(np.abs(arr))) + 1e-9
                    if pk > 0.95:
                        arr = arr * (0.95 / pk)
                    sf.write(out_wav, arr, sr, subtype="PCM_16")
                records.append(
                    {
                        "id": f"cv_{split}_{cv_added:05d}",
                        "wav_path": str(out_wav.resolve()),
                        "text": txt,
                        "duration_sec": q["duration_sec"],
                        "sample_rate": q["sample_rate"],
                        "hi_band_db": q["hi_band_db"],
                        "rolloff95_hz": q["rolloff95_hz"],
                        "speaker_id": spk_id,
                        "gender": gender,
                        "source": "common_voice",
                    }
                )
                seen_texts.add(txt.lower())
                cv_spk_counts[spk_id] = cv_spk_counts.get(spk_id, 0) + 1
                cv_added += 1
        print(
            f"[setup_stage5:common_voice] after {split}: kept={cv_added}, rejected={cv_rejected}, speakers={len(cv_spk_counts)}",
            flush=True,
        )
    source_stats["common_voice"] = cv_added

    def _ingest_parquet_repo(
        *,
        repo_id: str,
        source_name: str,
        out_subdir: str,
        file_predicate: Any,
        max_items: int,
        max_per_speaker: int,
        min_sr: int,
        min_hi_band_db: float,
        default_speaker: str = "",
        default_gender: str = "",
        max_shards: int = 24,
    ) -> int:
        if max_items <= 0:
            return 0
        out_dir = fi_root / out_subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            all_files = api.list_repo_files(repo_id, repo_type="dataset")
        except Exception as exc:
            print(f"[setup_stage5:{source_name}] Could not list {repo_id}: {exc}", flush=True)
            return 0
        parquets = sorted(f for f in all_files if f.endswith(".parquet") and file_predicate(f))
        if not parquets:
            print(f"[setup_stage5:{source_name}] No matching parquet files in {repo_id}.", flush=True)
            return 0
        print(f"[setup_stage5:{source_name}] Found {len(parquets)} parquet shards in {repo_id} (target={max_items}).", flush=True)

        added = 0
        rejected = 0
        spk_counts: dict[str, int] = {}

        for shard_i, pq_rel in enumerate(parquets[:max_shards]):
            if added >= max_items:
                break
            try:
                pq_local = hf_hub_download(repo_id, pq_rel, repo_type="dataset")
                table = pq.read_table(pq_local)
            except Exception as exc:
                print(f"[setup_stage5:{source_name}] Failed shard {pq_rel}: {exc}", flush=True)
                continue

            cols = list(table.column_names)
            cols_set = set(cols)
            txt_col = next(
                (
                    c
                    for c in (
                        "normalized_text",
                        "human_transcript",
                        "transcript",
                        "transcription",
                        "text",
                        "sentence",
                        "asr_transcript",
                    )
                    if c in cols_set
                ),
                None,
            )
            aud_col = next((c for c in ("audio", "mp3", "wav", "flac") if c in cols_set), None)
            spk_col = next((c for c in ("speaker_id", "speaker", "client_id", "voice_id", "spk_id", "video_id") if c in cols_set), None)
            gen_col = next((c for c in ("gender", "sex") if c in cols_set), None)
            if shard_i == 0:
                print(f"[setup_stage5:{source_name}] columns={cols} -> txt={txt_col}, aud={aud_col}, spk={spk_col}", flush=True)
            if not txt_col or not aud_col:
                continue

            n_rows = table.num_rows
            txts = table[txt_col].to_pylist()
            auds = table[aud_col].to_pylist()
            spks = table[spk_col].to_pylist() if spk_col else [None] * n_rows
            gens = table[gen_col].to_pylist() if gen_col else [None] * n_rows

            for r_i in range(n_rows):
                if added >= max_items:
                    break
                txt = _clean_text(txts[r_i])
                if not txt or txt.lower() in seen_texts:
                    continue

                raw_spk = str(spks[r_i] or "").strip() if spks[r_i] is not None else ""
                spk_id = f"{source_name}_{raw_spk}" if raw_spk else (default_speaker or f"{source_name}_spk_{shard_i}_{r_i // 20}")
                if max_per_speaker > 0 and spk_counts.get(spk_id, 0) >= max_per_speaker:
                    continue

                aud_obj = auds[r_i]
                raw_bytes = aud_obj.get("bytes") if isinstance(aud_obj, dict) else (aud_obj if isinstance(aud_obj, (bytes, bytearray)) else None)
                if not raw_bytes:
                    continue
                decoded = _decode_audio(bytes(raw_bytes))
                if decoded is None:
                    rejected += 1
                    continue
                arr, sr = decoded
                if sr < min_sr:
                    rejected += 1
                    continue
                q = _inspect_quality(arr, sr, min_hi_band_db=min_hi_band_db)
                if q is None:
                    rejected += 1
                    continue

                raw_gen = str(gens[r_i] or default_gender or "").strip().lower()
                if "female" in raw_gen or raw_gen in ("f", "woman"):
                    gender = "female"
                elif "male" in raw_gen or raw_gen in ("m", "man"):
                    gender = "male"
                else:
                    gender = q["gender_f0"]

                out_wav = out_dir / f"{source_name}_s{shard_i:03d}_{r_i:06d}.wav"
                if not out_wav.is_file():
                    pk = float(np.max(np.abs(arr))) + 1e-9
                    if pk > 0.95:
                        arr = arr * (0.95 / pk)
                    sf.write(out_wav, arr, sr, subtype="PCM_16")

                records.append(
                    {
                        "id": f"{source_name}_s{shard_i:03d}_{r_i:06d}",
                        "wav_path": str(out_wav.resolve()),
                        "text": txt,
                        "duration_sec": q["duration_sec"],
                        "sample_rate": q["sample_rate"],
                        "hi_band_db": q["hi_band_db"],
                        "rolloff95_hz": q["rolloff95_hz"],
                        "speaker_id": spk_id,
                        "gender": gender,
                        "source": source_name,
                    }
                )
                seen_texts.add(txt.lower())
                spk_counts[spk_id] = spk_counts.get(spk_id, 0) + 1
                added += 1

            print(
                f"[setup_stage5:{source_name}] shard {shard_i + 1}/{min(len(parquets), max_shards)} ({pq_rel}): "
                f"kept={added}, rejected={rejected}, speakers={len(spk_counts)}",
                flush=True,
            )
        source_stats[source_name] = added
        return added

    # 2. disco-eth/EuroSpeech-24kHz (`finland/`, 24 kHz multi-speaker Finnish, 150 parquet shards!)
    _ingest_parquet_repo(
        repo_id="disco-eth/EuroSpeech-24kHz",
        source_name="eurospeech",
        out_subdir="eurospeech",
        file_predicate=lambda f: f.startswith("finland/train-"),
        max_items=max_eurospeech,
        max_per_speaker=25,
        min_sr=22050,
        min_hi_band_db=-45.0,
        max_shards=20,
    )

    # 3. CSS10 Finnish (all 7 shards, crisp 22.05 kHz studio audiobook)
    _ingest_parquet_repo(
        repo_id="davidguzmanr/CSS10-Multilingual-LJSpeech",
        source_name="css10",
        out_subdir="css10",
        file_predicate=lambda f: f.startswith("Finnish/train-"),
        max_items=max_css10,
        max_per_speaker=0,
        min_sr=22050,
        min_hi_band_db=-52.0,
        default_speaker="css10_fi_main",
        default_gender="male",
        max_shards=7,
    )

    if not records:
        raise RuntimeError("[setup_stage5_fi_vocal] Failed to collect any high-bandwidth Finnish audio!")

    with manifest_p.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    vol.commit()

    sr_hist: dict[int, int] = {}
    gen_hist: dict[str, int] = {}
    for rec in records:
        sr_hist[int(rec["sample_rate"])] = sr_hist.get(int(rec["sample_rate"]), 0) + 1
        gen_hist[str(rec["gender"])] = gen_hist.get(str(rec["gender"]), 0) + 1
    med_rolloff = round(float(np.median([float(r["rolloff95_hz"]) for r in records])), 1)
    med_hi_db = round(float(np.median([float(r["hi_band_db"]) for r in records])), 2)
    summary = {
        "finnish_root": str(fi_root),
        "items": len(records),
        "sources": source_stats,
        "sample_rates": sr_hist,
        "genders": gen_hist,
        "median_rolloff95_hz": med_rolloff,
        "median_hi_band_db": med_hi_db,
    }
    print(f"[setup_stage5_fi_vocal] DONE: {json.dumps(summary)}", flush=True)
    return summary


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="A100-40GB",
    memory=49152,
    timeout=7200,
)
def preprocess_stage5_fi_vocal(
    run_name: str = "stage5_fi_vocal_xl",
    config_path: str = "acestep-v15-xl-base",
    max_fi_train_pairs: int = 6800,
    max_gtsinger_per_singer: int = 240,
    shard_size: int = 1000,
    seed: int = 105,
) -> dict[str, Any]:
    """Precompute Stage 5 vocal-only tensors for LIVE `lyric_encoder` + `decoder` joint training.

    Caches ONLY frozen inputs (`target_latents`, `context_latents`, `lyric_embeds [L_y, 1024]`,
    `text_proj [L_t, 2560]`, `timbre_embs [L_r, 2560]`) trimmed to exact non-pad token lengths
    (matching inference `padding="longest"`), so `model.encoder.lyric_encoder` runs live with
    gradients during Stage 5 H100 training!
    """
    import torch
    from acestep.handler import AceStepHandler
    from acestep.training.dataset_builder_modules.preprocess_context import build_context_latents
    from daw_instrument.dataset import (
        discover_gtsinger_pairs,
        discover_stage5_finnish_vocal_pairs,
        render_pair_audio,
        save_pairs_jsonl,
    )

    fi_root = Path(VOL_MOUNT) / "finnish_vocal_hq"
    gts_root = Path(VOL_MOUNT) / "gtsinger"
    out_root = Path(VOL_MOUNT) / "tensors" / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_out = out_root / "stage5_manifest.json"

    fi_train, fi_val = discover_stage5_finnish_vocal_pairs(
        fi_root,
        max_train_pairs=max_fi_train_pairs,
        legato_notes_fraction=0.65,
        legato_f0_fraction=0.20,
        f0_notes_fraction=0.15,
        neutral_vocal_tag_fraction=0.50,
        seed=seed,
    )
    if not fi_train:
        raise RuntimeError(f"No Finnish vocal pairs found in {fi_root}. Run --stage setup_stage5 first.")

    gts_train, gts_val = discover_gtsinger_pairs(
        gts_root,
        max_pairs_per_singer=max_gtsinger_per_singer,
        seed=seed + 1,
    )
    print(
        f"[preprocess_stage5] Discovered Finnish={len(fi_train)} train / {len(fi_val)} val, "
        f"GTSinger 48kHz={len(gts_train)} train / {len(gts_val)} val.",
        flush=True,
    )

    tr_all = fi_train + gts_train
    va_all = fi_val + gts_val
    save_pairs_jsonl(tr_all, out_root / "pairs_train.jsonl")
    save_pairs_jsonl(va_all, out_root / "pairs_val.jsonl")

    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")

    device = dit.device
    dtype = dit.dtype
    model = dit.model
    vae = dit.vae
    text_encoder = dit.text_encoder
    text_tokenizer = dit.text_tokenizer
    silence_latent = dit.silence_latent.to(device=device, dtype=dtype)
    text_dev = next(text_encoder.parameters()).device

    def _vae_enc(arr_f32: Any) -> torch.Tensor:
        wav = torch.from_numpy(arr_f32.T).unsqueeze(0).to(device=device, dtype=vae.dtype)
        with torch.no_grad():
            lat = dit.tiled_encode(wav, offload_latent_to_cpu=False)
        if lat.shape[1] == 64 and lat.shape[2] != 64:
            lat = lat.transpose(1, 2)
        return lat.to(device=device, dtype=dtype)

    def _encode_one(pair: Any) -> dict[str, Any] | None:
        try:
            target_arr, guide_arr, ref_arr = render_pair_audio(pair, sample_rate=48000)
        except Exception as exc:
            print(f"[preprocess_stage5] Skip {pair.pair_id}: audio error {exc}", flush=True)
            return None
        if len(target_arr) < 48000:
            return None
        dur_sec = max(1.0, len(target_arr) / 48000.0)

        # Reference timbre embedding (frozen timbre_encoder output, trimmed to valid tokens)
        if ref_arr is not None and len(ref_arr) >= 48000:
            ref_lat = _vae_enc(ref_arr)
        else:
            ref_lat = torch.zeros((1, 1, 64), device=device, dtype=dtype)
        ref_order = torch.zeros(1, device=device, dtype=torch.long)

        text_prompt = (
            f"# Instruction\n{pair.instruction}\n\n"
            f"# Caption\n{pair.caption}\n\n"
            f"# Metas\n- duration: {int(round(dur_sec))} seconds\n<|endoftext|>"
        )
        lyrics_text = f"# Languages\n{pair.vocal_language}\n\n# Lyric\n{pair.lyrics}<|endoftext|>"

        t_in = text_tokenizer(text_prompt, padding="longest", truncation=True, max_length=256, return_tensors="pt")
        l_in = text_tokenizer(lyrics_text, padding="longest", truncation=True, max_length=512, return_tensors="pt")
        t_ids = t_in.input_ids.to(text_dev)
        l_ids = l_in.input_ids.to(text_dev)

        with torch.no_grad():
            text_hs = text_encoder(t_ids).last_hidden_state.to(device=device, dtype=dtype)
            text_proj = model.encoder.text_projector(text_hs)  # [1, L_t, 2560]
            lyric_emb = text_encoder.embed_tokens(l_ids).to(device=device, dtype=dtype)  # [1, L_y, 1024]
            timbre_embs, timbre_mask = model.encoder.timbre_encoder(ref_lat, ref_order)  # [1, L_r, 2560]
            valid_r = timbre_mask[0].bool()
            timbre_trim = timbre_embs[0][valid_r] if valid_r.any() else timbre_embs[0, :1]

            t_lat = _vae_enc(target_arr)
            g_lat = _vae_enc(guide_arr)
            T = min(t_lat.shape[1], g_lat.shape[1])
            if T < 10:
                return None
            t_lat, g_lat = t_lat[:, :T, :], g_lat[:, :T, :]
            ctx_lat = build_context_latents(silence_latent, T, device, dtype, src_latents=g_lat)

        return {
            "pair_id": pair.pair_id,
            "instrument_code": pair.instrument_code,
            "modality": pair.modality,
            "target_latents": t_lat.squeeze(0).to(torch.bfloat16).cpu(),
            "context_latents": ctx_lat.squeeze(0).to(torch.bfloat16).cpu(),
            "lyric_embeds": lyric_emb.squeeze(0).to(torch.bfloat16).cpu(),
            "text_proj": text_proj.squeeze(0).to(torch.bfloat16).cpu(),
            "timbre_embs": timbre_trim.to(torch.bfloat16).cpu(),
        }

    t0 = time.perf_counter()
    train_shards: list[str] = []
    n_train_ok = 0
    for s_idx, start in enumerate(range(0, len(tr_all), shard_size)):
        shard_p = out_root / f"train_shard_{s_idx:03d}.pt"
        chunk = tr_all[start : start + shard_size]
        if shard_p.is_file():
            existing = torch.load(shard_p, map_location="cpu", weights_only=False)
            n_train_ok += len(existing)
            train_shards.append(str(shard_p))
            print(f"[preprocess_stage5] Reusing existing {shard_p.name} ({len(existing)} items).", flush=True)
            continue
        items: list[dict[str, Any]] = []
        for j, pair in enumerate(chunk, start=1):
            rec = _encode_one(pair)
            if rec is not None:
                items.append(rec)
            if j % 200 == 0 or j == len(chunk):
                print(
                    f"[preprocess_stage5:train shard {s_idx:02d}] {j}/{len(chunk)} "
                    f"(kept={len(items)}, elapsed={time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
        torch.save(items, shard_p)
        vol.commit()
        n_train_ok += len(items)
        train_shards.append(str(shard_p))

    val_shard_p = out_root / "val_shard.pt"
    if val_shard_p.is_file():
        val_items = torch.load(val_shard_p, map_location="cpu", weights_only=False)
        print(f"[preprocess_stage5] Reusing existing {val_shard_p.name} ({len(val_items)} items).", flush=True)
    else:
        val_items = []
        for j, pair in enumerate(va_all, start=1):
            rec = _encode_one(pair)
            if rec is not None:
                val_items.append(rec)
            if j % 100 == 0 or j == len(va_all):
                print(f"[preprocess_stage5:val] {j}/{len(va_all)} (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)
        torch.save(val_items, val_shard_p)
        vol.commit()

    manifest = {
        "run_name": run_name,
        "config_path": config_path,
        "train_shards": train_shards,
        "val_shard": str(val_shard_p),
        "train_count": n_train_ok,
        "val_count": len(val_items),
        "fi_train_discovered": len(fi_train),
        "gtsinger_train_discovered": len(gts_train),
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    vol.commit()
    print(f"[preprocess_stage5] DONE in {time.perf_counter()-t0:.1f}s: {json.dumps(manifest)}", flush=True)
    return manifest


def _pack_sequences_live(
    hidden1: Any,
    hidden2: Any,
    mask1: Any,
    mask2: Any,
) -> tuple[Any, Any]:
    """Differentiable replica of ACE-Step `pack_sequences` for live `lyric_encoder` training."""
    import torch

    hidden_cat = torch.cat([hidden1, hidden2], dim=1)
    mask_cat = torch.cat([mask1, mask2], dim=1)
    B, L, D = hidden_cat.shape
    sort_idx = mask_cat.argsort(dim=1, descending=True, stable=True)
    hidden_left = torch.gather(hidden_cat, 1, sort_idx.unsqueeze(-1).expand(B, L, D))
    lengths = mask_cat.sum(dim=1)
    new_mask = torch.arange(L, dtype=torch.long, device=hidden_cat.device).unsqueeze(0) < lengths.unsqueeze(1)
    return hidden_left, new_mask


def _build_stage5_musta_joulu_eval_guide() -> list[Any]:
    """14s smooth baritone legato melody (`C3..G4`) for Musta Joulu `ä/ö/y/s/h/k` singing stress test."""
    from daw_instrument.guide_synth import GuideNote

    # 4 phrases over 14.0s matching:
    #   "Mustaa joulua! / Tähti kuusen latvassa, / sähköpalon vaara, / ulkona vain pelkkää räntää."
    raw = [
        # Mus-taa jou-lu-a! (0.2..3.0)
        (0.20, 0.90, 60), (0.90, 1.55, 63), (1.55, 2.20, 62), (2.20, 3.00, 60),
        # Täh-ti kuu-sen lat-vas-sa (3.4..6.6)
        (3.40, 4.10, 60), (4.10, 4.85, 63), (4.85, 5.65, 62), (5.65, 6.60, 58),
        # säh-kö-pa-lon vaa-ra (7.0..10.0)
        (7.00, 7.75, 60), (7.75, 8.50, 63), (8.50, 9.25, 62), (9.25, 10.00, 59),
        # ul-ko-na vain pelk-kää rän-tää (10.4..13.6)
        (10.40, 11.20, 60), (11.20, 12.00, 62), (12.00, 12.80, 63), (12.80, 13.60, 60),
    ]
    return [GuideNote(start_sec=s0, end_sec=s1, pitch=p, velocity=0.86) for s0, s1, p in raw]


def _build_stage5_spoken_eval_guide() -> list[Any]:
    """10s smooth natural baritone contour for Musta Joulu spoken punchline test."""
    from daw_instrument.guide_synth import GuideNote

    raw = [
        (0.30, 1.80, 50), (1.80, 3.20, 48), (3.60, 5.40, 51), (5.40, 6.80, 48), (7.20, 9.40, 47),
    ]
    return [GuideNote(start_sec=s0, end_sec=s1, pitch=p, velocity=0.78) for s0, s1, p in raw]


@app.function(
    image=image,
    volumes={VOL_MOUNT: vol},
    gpu="H100",
    memory=65536,
    timeout=10800,
)
def train_stage5_fi_vocal_xl(
    run_name: str = "stage5_fi_vocal_xl",
    config_path: str = "acestep-v15-xl-base",
    epochs: int = 16,
    lyric_lr: float = 1.5e-4,
    decoder_lr: float = 5.0e-5,
    lyric_rank: int = 32,
    lyric_alpha: int = 64,
    decoder_rank: int = 48,
    decoder_alpha: int = 96,
    batch_size: int = 8,
    grad_accum: int = 2,
    cfg_dropout: float = 0.15,
    fi_ratio: float = 0.68,
    epoch_samples: int = 4800,
    eval_every: int = 4,
    seed: int = 105,
    init_decoder_adapter: str = "/vol/runs/stage2_xl_super/final/adapter",
) -> dict[str, Any]:
    """Stage 5 H100 joint trainer: LIVE `model.encoder.lyric_encoder` LoRA + `model.decoder` LoRA.

    - Warm-starts `model.decoder` from `stage2_xl_super` (48 kHz studio singing, zero 16 kHz FLEURS muffling).
    - Adds a fresh PEFT LoRA (attention + MLP + `embed_tokens`) onto `model.encoder.lyric_encoder`
      so native Finnish G2P (`ä/ö/y`, diphthongs, geminates) is learned directly inside the lyric encoder.
    - Runs automated Finnish Whisper CER + F0 fidelity ear-tests on Musta Joulu stress phrases every `eval_every` epochs.
    """
    import numpy as np
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from daw_core.store import read_audio_file, write_audio_file
    from daw_instrument import SUPER_INSTRUMENT_INSTRUCTION
    from daw_instrument.dataset import (
        build_stage5_vocal_epoch_indices,
        load_pairs_jsonl,
        summarize_family_distribution,
    )
    from daw_instrument.eval import compute_finnish_cer, measure_pitch_fidelity
    from daw_instrument.guide_synth import render_notes_to_guide
    from daw_instrument.lora_utils import LYRIC_ENCODER_LORA_SUBDIR
    from peft import LoraConfig, PeftModel, get_peft_model

    torch.manual_seed(seed)
    random.seed(seed)

    tensor_root = Path(VOL_MOUNT) / "tensors" / run_name
    manifest_p = tensor_root / "stage5_manifest.json"
    if not manifest_p.is_file():
        raise RuntimeError(f"Missing {manifest_p}. Run --stage preprocess_stage5 first.")
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))

    run_dir = Path(VOL_MOUNT) / "runs" / run_name
    eval_dir = run_dir / "eval_audio"
    run_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    ckpt_link = Path(ACESTEP_ROOT) / "checkpoints"
    if ckpt_link.exists() or ckpt_link.is_symlink():
        if ckpt_link.is_symlink():
            ckpt_link.unlink()
        else:
            shutil.rmtree(ckpt_link)
    ckpt_link.symlink_to(Path(VOL_MOUNT) / "checkpoints")

    dit = AceStepHandler()
    msg, ok = dit.initialize_service(
        project_root=ACESTEP_ROOT,
        config_path=config_path,
        device="cuda",
        use_flash_attention=False,
        compile_model=False,
    )
    if not ok:
        raise RuntimeError(f"ACE-Step ({config_path}) init failed: {msg}")

    # Load Stage 5 shards
    t_load0 = time.perf_counter()
    train_data: list[dict[str, Any]] = []
    for sp in manifest["train_shards"]:
        train_data.extend(torch.load(sp, map_location="cpu", weights_only=False))
    val_data: list[dict[str, Any]] = torch.load(manifest["val_shard"], map_location="cpu", weights_only=False)
    print(
        f"[stage5] Loaded {len(train_data)} train + {len(val_data)} val vocal tensors in {time.perf_counter()-t_load0:.1f}s",
        flush=True,
    )

    train_inst_codes = [str(s.get("instrument_code", "voc_fi")) for s in train_data]
    raw_dist = summarize_family_distribution(train_inst_codes)
    preview_idx = build_stage5_vocal_epoch_indices(train_inst_codes, epoch_size=epoch_samples, fi_ratio=fi_ratio, seed=seed)
    bal_dist = summarize_family_distribution([train_inst_codes[i] for i in preview_idx])
    print(f"[stage5] Raw distribution: {raw_dist}", flush=True)
    print(f"[stage5] Epoch distribution (fi_ratio={fi_ratio}, N={epoch_samples}): {bal_dist}", flush=True)

    # Extract a held-out English singing ref WAV for GTSinger eval check
    en_ref_wav: str | None = None
    if (tensor_root / "pairs_val.jsonl").is_file():
        val_pairs = load_pairs_jsonl(tensor_root / "pairs_val.jsonl")
        en_match = next((p for p in val_pairs if p.instrument_code == "voc_en" and p.ref_audio_path and Path(p.ref_audio_path).is_file()), None)
        if en_match is not None and en_match.ref_audio_path:
            arr, sr = read_audio_file(en_match.ref_audio_path, target_sr=48000)
            seg = arr[int(en_match.ref_start_sec * sr) : int(en_match.ref_end_sec * sr)]
            en_ref_p = eval_dir / "ref_voc_en.wav"
            sf.write(en_ref_p, seg, 48000, subtype="PCM_24")
            en_ref_wav = str(en_ref_p)

    # Freeze base model & inject DUAL LoRAs (`lyric_encoder` + `decoder`)
    model = dit.model
    model.requires_grad_(False)

    # 1. Fresh `lyric_encoder` LoRA (attention + MLP + input projection)
    lyric_peft_cfg = LoraConfig(
        r=lyric_rank,
        lora_alpha=lyric_alpha,
        lora_dropout=0.05,
        target_modules=["embed_tokens", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model.encoder.lyric_encoder = get_peft_model(model.encoder.lyric_encoder, lyric_peft_cfg)
    print("[stage5] lyric_encoder LoRA:", flush=True)
    model.encoder.lyric_encoder.print_trainable_parameters()

    # 2. Warm-start `decoder` LoRA from pristine 48kHz `stage2_xl_super` (or fresh if missing)
    if init_decoder_adapter and Path(init_decoder_adapter).is_dir():
        print(f"[stage5] Warm-starting decoder LoRA from {init_decoder_adapter}", flush=True)
        model.decoder = PeftModel.from_pretrained(model.decoder, init_decoder_adapter, is_trainable=True)
    else:
        dec_peft_cfg = LoraConfig(
            r=decoder_rank,
            lora_alpha=decoder_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            bias="none",
        )
        model.decoder = get_peft_model(model.decoder, dec_peft_cfg)
    print("[stage5] decoder LoRA:", flush=True)
    model.decoder.print_trainable_parameters()

    device = dit.device
    dtype = dit.dtype
    model.encoder.lyric_encoder = model.encoder.lyric_encoder.to(device=device, dtype=dtype)
    model.decoder = model.decoder.to(device=device, dtype=dtype)
    null_emb = model.null_condition_emb.to(device=device, dtype=dtype)

    # Lazy Whisper Finnish ASR evaluator (cached on CPU between eval epochs so 0 VRAM used in training!)
    whisper_holder: dict[str, Any] = {"pipe": None}

    def _transcribe_finnish(wav_path: Path) -> str:
        try:
            from transformers import pipeline as hf_pipeline

            if whisper_holder["pipe"] is None:
                whisper_holder["pipe"] = hf_pipeline(
                    "automatic-speech-recognition",
                    model="openai/whisper-small",
                    device="cpu",
                )
            arr, sr = read_audio_file(wav_path, target_sr=16000)
            mono = arr.mean(axis=1) if arr.ndim == 2 else arr
            out = whisper_holder["pipe"](
                {"array": mono.astype(np.float32), "sampling_rate": 16000},
                generate_kwargs={"language": "finnish", "task": "transcribe"},
            )
            return str(out.get("text", "")).strip()
        except Exception as exc:
            print(f"[stage5:whisper] Warning: ASR eval failed ({exc})", flush=True)
            return ""

    # Prepare fixed Stage 5 ear-test guides (Musta Joulu stress test + Female singing + Spoken punchline + EN singing)
    mj_notes = _build_stage5_musta_joulu_eval_guide()
    mj_guide = render_notes_to_guide(mj_notes, 14.0, sample_rate=48000, attack_ms=8.0, release_ms=14.0)
    mj_guide_p = eval_dir / "eval_musta_joulu_guide.wav"
    write_audio_file(mj_guide_p, mj_guide, 48000)

    mel_notes = _build_stage0_eval_melody()
    mel_guide = render_notes_to_guide(mel_notes, 16.0, sample_rate=48000)
    mel_guide_p = eval_dir / "eval_melody_guide.wav"
    write_audio_file(mel_guide_p, mel_guide, 48000)

    sp_notes = _build_stage5_spoken_eval_guide()
    sp_guide = render_notes_to_guide(sp_notes, 10.0, sample_rate=48000, attack_ms=14.0, release_ms=20.0)
    sp_guide_p = eval_dir / "eval_spoken_guide.wav"
    write_audio_file(sp_guide_p, sp_guide, 48000)

    eval_specs = [
        {
            "key": "voc_fi_musta_joulu",
            "guide_path": mj_guide_p,
            "guide_arr": mj_guide,
            "dur": 14.0,
            "caption": (
                "solo expressive clear smooth legato baritone male singing voice in finnish, "
                "natural human phrasing and vibrato, crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
            ),
            "lyrics": "[Chorus]\nMustaa joulua!\nTähti kuusen latvassa,\nsähköpalon vaara,\nulkona vain pelkkää räntää.",
            "lang": "fi",
            "ref_wav": None,
            "cfg": 2.6,
            "seed": 5101,
        },
        {
            "key": "voc_fi_sing",
            "guide_path": mel_guide_p,
            "guide_arr": mel_guide,
            "dur": 16.0,
            "caption": (
                "solo expressive clear female pop singing voice in finnish, "
                "crisp native finnish articulation, clean dry studio acapella vocals only, no instruments"
            ),
            "lyrics": "[Verse]\nOnko oikein kysyä\nmiksi minut on tehty tällaiseksi\nolen kaunis ja vahva\nja laulan tämän yön yli",
            "lang": "fi",
            "ref_wav": None,
            "cfg": 2.5,
            "seed": 5102,
        },
        {
            "key": "voc_fi_spoken",
            "guide_path": sp_guide_p,
            "guide_arr": sp_guide,
            "dur": 10.0,
            "caption": (
                "solo dry natural baritone male spoken word voice in finnish, "
                "clear crisp native finnish pronunciation, dry studio vocal only, no singing, no instruments"
            ),
            "lyrics": "[Spoken Word]\nOstithan niitä konvehteja, minne ne lastasit kun en enää löydä niitä?",
            "lang": "fi",
            "ref_wav": None,
            "cfg": 2.3,
            "seed": 5103,
        },
        {
            "key": "voc_en_sing",
            "guide_path": mel_guide_p,
            "guide_arr": mel_guide,
            "dur": 16.0,
            "caption": "solo expressive female alto pop singing voice in english, clean dry studio acapella vocals only, no instruments",
            "lyrics": "[Verse]\nWhere the north wind meets the sea\nCome my darling homeward bound\nIn the silence hear the melody\nSoftly calling out your name",
            "lang": "en",
            "ref_wav": en_ref_wav,
            "cfg": 2.5,
            "seed": 5104,
        },
    ]

    def _run_stage5_eval(tag: str) -> dict[str, Any]:
        model.decoder.eval()
        model.encoder.lyric_encoder.eval()
        metrics: dict[str, Any] = {}
        fi_sing_cers: list[float] = []
        for spec in eval_specs:
            params = GenerationParams(
                task_type="lego",
                instruction=SUPER_INSTRUMENT_INSTRUCTION,
                src_audio=str(spec["guide_path"]),
                reference_audio=spec["ref_wav"],
                repainting_start=0.0,
                repainting_end=spec["dur"],
                caption=spec["caption"],
                lyrics=spec["lyrics"],
                instrumental=False,
                vocal_language=spec["lang"],
                duration=spec["dur"],
                inference_steps=32,
                guidance_scale=spec["cfg"],
                use_adg=True,
                shift=3.0,
                seed=spec["seed"],
                thinking=False,
            )
            gcfg = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[spec["seed"]], audio_format="wav")
            res = generate_music(dit, llm_handler=None, params=params, config=gcfg, save_dir=str(eval_dir / "tmp"))
            if not res.success or not res.audios:
                metrics[spec["key"]] = {"error": res.error or res.status_message}
                continue
            gen_p = Path(res.audios[0]["path"])
            out_flac = eval_dir / f"{tag}_{spec['key']}.flac"
            gen_arr, sr = read_audio_file(gen_p, target_sr=48000)
            sf.write(out_flac, gen_arr, sr)
            pf = measure_pitch_fidelity(spec["guide_arr"], gen_arr, 48000, fmin=70.0)
            entry: dict[str, Any] = {
                "file": out_flac.name,
                "oct_fold": round(float(pf["within_1_semitone_octave_folded"]), 4),
                "within_1st": round(float(pf["within_1_semitone"]), 4),
            }
            if spec["lang"] == "fi":
                hyp = _transcribe_finnish(out_flac)
                cer_rep = compute_finnish_cer(spec["lyrics"], hyp)
                entry["whisper_fi"] = hyp
                entry["cer"] = cer_rep["cer"]
                if spec["key"] in ("voc_fi_musta_joulu", "voc_fi_sing"):
                    fi_sing_cers.append(float(cer_rep["cer"]))
                print(
                    f"  [eval:{tag} | {spec['key']:18s}] oct_fold={entry['oct_fold']:.3f} CER={entry['cer']:.3f} | Whisper: {hyp!r}",
                    flush=True,
                )
            else:
                print(
                    f"  [eval:{tag} | {spec['key']:18s}] oct_fold={entry['oct_fold']:.3f} within_1st={entry['within_1st']:.3f}",
                    flush=True,
                )
            metrics[spec["key"]] = entry
        if fi_sing_cers:
            metrics["mean_fi_sing_cer"] = round(sum(fi_sing_cers) / len(fi_sing_cers), 4)
        return metrics

    def _save_dual_adapter(dst_dir: Path) -> None:
        dst_dir.mkdir(parents=True, exist_ok=True)
        model.decoder.save_pretrained(str(dst_dir))
        lyric_dir = dst_dir / LYRIC_ENCODER_LORA_SUBDIR
        lyric_dir.mkdir(parents=True, exist_ok=True)
        model.encoder.lyric_encoder.save_pretrained(str(lyric_dir))

    def _collate_stage5(samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        B = len(samples)
        max_T = max(s["target_latents"].shape[0] for s in samples)
        max_Ly = max(s["lyric_embeds"].shape[0] for s in samples)
        max_Lt = max(s["text_proj"].shape[0] for s in samples)
        max_Lr = max(s["timbre_embs"].shape[0] for s in samples)
        D_lyr = samples[0]["lyric_embeds"].shape[1]
        D_enc = samples[0]["text_proj"].shape[1]

        x0 = torch.zeros((B, max_T, 64), dtype=dtype)
        ctx = torch.zeros((B, max_T, 128), dtype=dtype)
        attn = torch.zeros((B, max_T), dtype=dtype)
        lyr_emb = torch.zeros((B, max_Ly, D_lyr), dtype=dtype)
        lyr_mask = torch.zeros((B, max_Ly), dtype=torch.long)
        txt_proj = torch.zeros((B, max_Lt, D_enc), dtype=dtype)
        txt_mask = torch.zeros((B, max_Lt), dtype=torch.long)
        tim_emb = torch.zeros((B, max_Lr, D_enc), dtype=dtype)
        tim_mask = torch.zeros((B, max_Lr), dtype=torch.long)

        for i, s in enumerate(samples):
            t_len = s["target_latents"].shape[0]
            ly_len = s["lyric_embeds"].shape[0]
            lt_len = s["text_proj"].shape[0]
            lr_len = s["timbre_embs"].shape[0]
            x0[i, :t_len] = s["target_latents"].to(dtype)
            ctx[i, :t_len] = s["context_latents"].to(dtype)
            attn[i, :t_len] = 1.0
            lyr_emb[i, :ly_len] = s["lyric_embeds"].to(dtype)
            lyr_mask[i, :ly_len] = 1
            txt_proj[i, :lt_len] = s["text_proj"].to(dtype)
            txt_mask[i, :lt_len] = 1
            tim_emb[i, :lr_len] = s["timbre_embs"].to(dtype)
            tim_mask[i, :lr_len] = 1

        return {
            "x0": x0.to(device, non_blocking=True),
            "ctx": ctx.to(device, non_blocking=True),
            "attn": attn.to(device, non_blocking=True),
            "lyr_emb": lyr_emb.to(device, non_blocking=True),
            "lyr_mask": lyr_mask.to(device, non_blocking=True),
            "txt_proj": txt_proj.to(device, non_blocking=True),
            "txt_mask": txt_mask.to(device, non_blocking=True),
            "tim_emb": tim_emb.to(device, non_blocking=True),
            "tim_mask": tim_mask.to(device, non_blocking=True),
        }

    def _batch_loss(samples: list[dict[str, Any]], apply_cfg_drop: bool) -> torch.Tensor:
        b = _collate_stage5(samples)
        B = b["x0"].shape[0]

        with torch.autocast(device_type="cuda", dtype=dtype):
            # 1. LIVE lyric_encoder forward (gradients flow into lyric_encoder LoRA!)
            lyr_hs = model.encoder.lyric_encoder(
                inputs_embeds=b["lyr_emb"],
                attention_mask=b["lyr_mask"],
            ).last_hidden_state

            # 2. Exact AceStepConditionEncoder sequence packing (lyric + timbre + text)
            enc_hs, enc_mask = _pack_sequences_live(lyr_hs, b["tim_emb"], b["lyr_mask"], b["tim_mask"])
            enc_hs, enc_mask = _pack_sequences_live(enc_hs, b["txt_proj"], enc_mask, b["txt_mask"])
            enc_mask_f = enc_mask.to(dtype)

            if apply_cfg_drop and cfg_dropout > 0.0:
                drop_mask = torch.rand((B, 1, 1), device=device) < cfg_dropout
                enc_hs = torch.where(drop_mask, null_emb.expand_as(enc_hs), enc_hs)

            x1 = torch.randn_like(b["x0"])
            t = torch.sigmoid(torch.randn((B,), device=device, dtype=torch.float32)).clamp(1e-3, 1.0 - 1e-3).to(dtype)
            t_ = t.view(B, 1, 1)
            xt = t_ * x1 + (1.0 - t_) * b["x0"]

            pred_v = model.decoder(
                hidden_states=xt,
                timestep=t,
                timestep_r=t,
                attention_mask=b["attn"],
                encoder_hidden_states=enc_hs,
                encoder_attention_mask=enc_mask_f,
                context_latents=b["ctx"],
            )[0]
            target_v = x1 - b["x0"]
            sq_err = (pred_v.float() - target_v.float()) ** 2
            mask3 = b["attn"].float().unsqueeze(-1)
            loss = (sq_err * mask3).sum() / (mask3.sum() * 64.0 + 1e-8)
        return loss

    # Dual-LR optimizer: fresh lyric_encoder LoRA learns at lyric_lr, warm-started decoder adapts gently at decoder_lr
    lyric_params = [p for p in model.encoder.lyric_encoder.parameters() if p.requires_grad]
    decoder_params = [p for p in model.decoder.parameters() if p.requires_grad]
    all_trainable = lyric_params + decoder_params
    optimizer = torch.optim.AdamW(
        [
            {"params": lyric_params, "lr": lyric_lr, "weight_decay": 0.01},
            {"params": decoder_params, "lr": decoder_lr, "weight_decay": 0.01},
        ]
    )
    batches_per_epoch = max(1, math.ceil(epoch_samples / batch_size))
    total_opt_steps = max(1, (batches_per_epoch * epochs) // max(1, grad_accum))
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)

    # Epoch 0 baseline ear-test (stage2_xl_super decoder + zero-init lyric_encoder LoRA)
    eval_history: dict[str, Any] = {}
    print("[stage5] Running epoch_00 baseline ear-test + Finnish Whisper CER...", flush=True)
    eval_history["epoch_00"] = _run_stage5_eval("epoch_00")
    vol.commit()

    best_cer = float(eval_history["epoch_00"].get("mean_fi_sing_cer", 1.0))
    best_epoch = 0
    loss_log: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.encoder.lyric_encoder.train()
        model.decoder.train()
        epoch_indices = build_stage5_vocal_epoch_indices(
            train_inst_codes,
            epoch_size=epoch_samples,
            fi_ratio=fi_ratio,
            seed=seed + epoch,
        )
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for b_idx in range(0, len(epoch_indices), batch_size):
            batch_samples = [train_data[i] for i in epoch_indices[b_idx : b_idx + batch_size]]
            loss = _batch_loss(batch_samples, apply_cfg_drop=True)
            (loss / float(grad_accum)).backward()
            running_loss += float(loss.item())
            n_batches += 1

            if n_batches % grad_accum == 0 or (b_idx + batch_size) >= len(epoch_indices):
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if n_batches % 100 == 0 or n_batches == 1:
                print(
                    f"  [stage5 ep {epoch:02d}/{epochs:02d} b {n_batches:03d}/{batches_per_epoch:03d}] "
                    f"avg_loss={running_loss / n_batches:.4f} ({time.perf_counter()-t_ep0:.1f}s)",
                    flush=True,
                )

        avg_train = running_loss / max(1, n_batches)

        # Validation loss (separately track Finnish vs GTSinger val loss!)
        model.encoder.lyric_encoder.eval()
        model.decoder.eval()
        val_fi = [s for s in val_data if str(s.get("instrument_code", "")).startswith("voc_fi")]
        val_sing = [s for s in val_data if not str(s.get("instrument_code", "")).startswith("voc_fi")]

        def _eval_split(items: list[dict[str, Any]]) -> float:
            if not items:
                return 0.0
            tot, cnt = 0.0, 0
            with torch.no_grad():
                for vb in range(0, len(items), batch_size):
                    tot += float(_batch_loss(items[vb : vb + batch_size], apply_cfg_drop=False).item())
                    cnt += 1
            return tot / max(1, cnt)

        avg_val_fi = _eval_split(val_fi)
        avg_val_sing = _eval_split(val_sing)
        cur_lyr_lr = float(optimizer.param_groups[0]["lr"])
        cur_dec_lr = float(optimizer.param_groups[1]["lr"])
        ep_sec = time.perf_counter() - t_ep0
        loss_log.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train, 5),
                "val_fi_loss": round(avg_val_fi, 5),
                "val_sing_loss": round(avg_val_sing, 5),
                "lyric_lr": cur_lyr_lr,
                "decoder_lr": cur_dec_lr,
                "sec": round(ep_sec, 1),
            }
        )
        print(
            f"[stage5 ep {epoch:02d}/{epochs:02d}] train={avg_train:.4f} val_fi={avg_val_fi:.4f} val_sing={avg_val_sing:.4f} "
            f"lr_lyr={cur_lyr_lr:.2e} lr_dec={cur_dec_lr:.2e} (ep={ep_sec:.1f}s total={time.perf_counter()-t_train0:.0f}s)",
            flush=True,
        )

        if epoch % eval_every == 0 or epoch == epochs:
            ckpt_out = run_dir / f"epoch_{epoch:03d}" / "adapter"
            _save_dual_adapter(ckpt_out)
            ep_eval = _run_stage5_eval(f"epoch_{epoch:03d}")
            eval_history[f"epoch_{epoch:03d}"] = ep_eval
            cur_cer = float(ep_eval.get("mean_fi_sing_cer", 1.0))
            if cur_cer <= best_cer:
                best_cer = cur_cer
                best_epoch = epoch
                _save_dual_adapter(run_dir / "best" / "adapter")
                print(f"  [stage5] ★ New best Finnish singing CER={best_cer:.4f} at epoch {epoch} -> best/adapter", flush=True)
            vol.commit()

    final_adapter = run_dir / "final" / "adapter"
    _save_dual_adapter(final_adapter)
    summary = {
        "run_name": run_name,
        "config_path": config_path,
        "epochs": epochs,
        "lyric_rank": lyric_rank,
        "lyric_alpha": lyric_alpha,
        "decoder_rank": decoder_rank,
        "decoder_alpha": decoder_alpha,
        "lyric_lr": lyric_lr,
        "decoder_lr": decoder_lr,
        "fi_ratio": fi_ratio,
        "epoch_samples": epoch_samples,
        "train_samples": len(train_data),
        "val_samples": len(val_data),
        "raw_distribution": raw_dist,
        "epoch_distribution": bal_dist,
        "best_epoch": best_epoch,
        "best_fi_sing_cer": best_cer,
        "final_adapter": str(final_adapter),
        "best_adapter": str(run_dir / "best" / "adapter"),
        "eval_history": eval_history,
        "loss_log": loss_log,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    vol.commit()
    print(f"[stage5] DONE! Best epoch={best_epoch} (CER={best_cer:.4f}). Final dual adapter -> {final_adapter}", flush=True)
    return summary


@app.local_entrypoint()
def main(
    stage: str = "all",
    run_name: str = "stage0",
    urmp_url: str = "",
    slakh_url: str = SLAKH_HF_URL,
    epochs: int = 20,
    lr: float = 1.5e-4,
    rank: int = 16,
    alpha: int = 32,
    max_pairs: int = 0,
    max_pairs_per_singer: int = 200,
    max_guitar_train: int = 900,
    max_slakh_tracks: int = 240,
    max_pairs_per_slakh_class: int = 320,
    balance_strength: float = 0.75,
    epoch_samples: int = 0,
) -> None:
    if stage in ("setup", "all"):
        print("==> Stage 0 setup_assets", flush=True)
        print(setup_assets.remote(urmp_url=urmp_url))
    if stage in ("preprocess", "all"):
        print("==> Stage 0 preprocess_urmp", flush=True)
        print(preprocess_urmp.remote(run_name=run_name, max_pairs=max_pairs))
    if stage in ("setup_stage1", "stage1"):
        print("==> Stage 1/3: setup_stage1 (GTSinger EN/DE/IT/ES + GuitarSet)", flush=True)
        print(setup_stage1.remote())
    if stage in ("preprocess_stage1", "stage1"):
        eff_run = "stage1_super" if (stage == "stage1" and run_name == "stage0") else run_name
        print(f"==> Stage 2/3: preprocess_stage1 ({eff_run})", flush=True)
        print(
            preprocess_stage1.remote(
                run_name=eff_run,
                max_pairs_per_singer=max_pairs_per_singer,
                max_guitar_train=max_guitar_train,
            )
        )
    if stage in ("setup_stage2", "stage2"):
        print(f"==> Stage 2 (1/3): setup_stage2 (Slakh2100 up to {max_slakh_tracks} clean tracks)", flush=True)
        print(setup_stage2.remote(max_tracks=max_slakh_tracks, slakh_url=slakh_url))
    if stage in ("preprocess_stage2", "stage2"):
        eff_run = "stage2_super" if (stage in ("stage2", "preprocess_stage2") and run_name == "stage0") else run_name
        print(f"==> Stage 2 (2/3): preprocess_stage2 ({eff_run})", flush=True)
        print(
            preprocess_stage2.remote(
                run_name=eff_run,
                max_pairs_per_class=max_pairs_per_slakh_class,
            )
        )
    if stage in ("setup_stage5", "stage5_xl"):
        print("==> Stage 5 XL (1/3): setup_stage5_fi_vocal (24-48 kHz YodaLingua + CommonVoice + CSS10 + NordParl)", flush=True)
        print(setup_stage5_fi_vocal.remote())
    if stage in ("preprocess_stage5", "stage5_xl"):
        eff_run = "stage5_fi_vocal_xl" if run_name == "stage0" else run_name
        print(f"==> Stage 5 XL (2/3): preprocess_stage5_fi_vocal ({eff_run}, live lyric_encoder inputs + GTSinger 48kHz)", flush=True)
        print(preprocess_stage5_fi_vocal.remote(run_name=eff_run))
    if stage in ("train_stage5", "stage5_xl"):
        eff_run = "stage5_fi_vocal_xl" if run_name == "stage0" else run_name
        eff_epochs = 16 if epochs == 20 else epochs
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        print(
            f"==> Stage 5 XL (3/3): train_stage5_fi_vocal_xl ({eff_run}, joint lyric_encoder + decoder LoRA, "
            f"epochs={eff_epochs}, epoch_samples={eff_epoch_samples})",
            flush=True,
        )
        res = train_stage5_fi_vocal_xl.remote(
            run_name=eff_run,
            epochs=eff_epochs,
            epoch_samples=eff_epoch_samples,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2, ensure_ascii=False))
    if stage in ("setup_fi", "stage3_xl", "stage3_turbo", "stage3_all", "stage4_xl"):
        print("==> Stage 3/4 (1/3): setup_stage3_fi (FLEURS fi_fi + CSS10 Finnish)", flush=True)
        print(setup_stage3_fi.remote())
    if stage in ("preprocess_stage4_xl", "stage4_xl"):
        eff_run = "stage4_fi_xl" if run_name == "stage0" else run_name
        print(
            f"==> Stage 4 XL (2/3): preprocess_stage3_fi ({eff_run}, gap-bridged legato Finnish, 2400 pairs)",
            flush=True,
        )
        print(
            preprocess_stage3_fi.remote(
                run_name=eff_run,
                config_path="acestep-v15-xl-base",
                source_run="stage2_xl_super",
                max_fi_train_pairs=2400,
                shared_subdir="stage4_fi_legato_shared",
                legato_notes_fraction=0.65,
                legato_f0_fraction=0.20,
                f0_notes_fraction=0.15,
                neutral_vocal_tag_fraction=0.35,
                seed=104,
            )
        )
    if stage in ("train_stage4_xl", "stage4_xl"):
        eff_run = "stage4_fi_xl" if run_name == "stage0" else run_name
        eff_epochs = 12 if epochs == 20 else epochs
        eff_lr = 5.0e-5 if lr == 1.5e-4 else lr
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        init_p = f"{VOL_MOUNT}/runs/stage3_fi_xl/final/adapter"
        print(
            f"==> Stage 4 XL (3/3): train_lora_xl ({eff_run}, warm-start={init_p}, epochs={eff_epochs}, lr={eff_lr})",
            flush=True,
        )
        res = train_lora_xl.remote(
            run_name=eff_run,
            epochs=eff_epochs,
            lr=eff_lr,
            rank=48,
            alpha=96,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
            init_from_adapter=init_p,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
    if stage in ("preprocess_stage3_xl", "stage3_xl", "stage3_all"):
        eff_run = "stage3_fi_xl" if run_name == "stage0" else run_name
        print(f"==> Stage 3 XL (2/3): preprocess_stage3_fi ({eff_run})", flush=True)
        print(preprocess_stage3_fi.remote(run_name=eff_run, config_path="acestep-v15-xl-base", source_run="stage2_xl_super"))
    if stage in ("train_stage3_xl", "stage3_xl", "stage3_all"):
        eff_run = "stage3_fi_xl" if run_name == "stage0" else run_name
        eff_epochs = 10 if epochs == 20 else epochs
        eff_lr = 6.0e-5 if lr == 1.5e-4 else lr
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        init_p = f"{VOL_MOUNT}/runs/stage2_xl_super/final/adapter"
        print(f"==> Stage 3 XL (3/3): train_lora_xl ({eff_run}, warm-start={init_p}, epochs={eff_epochs}, lr={eff_lr})", flush=True)
        res = train_lora_xl.remote(
            run_name=eff_run,
            epochs=eff_epochs,
            lr=eff_lr,
            rank=48,
            alpha=96,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
            init_from_adapter=init_p,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
    if stage in ("preprocess_stage3_turbo", "stage3_turbo", "stage3_all"):
        eff_run = "stage3_fi_turbo" if run_name == "stage0" else run_name
        print(f"==> Stage 3 Turbo (2/3): preprocess_stage3_fi ({eff_run})", flush=True)
        print(preprocess_stage3_fi.remote(run_name=eff_run, config_path="acestep-v15-turbo", source_run="stage2_turbo_super"))
    if stage in ("train_stage3_turbo", "stage3_turbo", "stage3_all"):
        eff_run = "stage3_fi_turbo" if run_name == "stage0" else run_name
        eff_epochs = 10 if epochs == 20 else epochs
        eff_lr = 8.0e-5 if lr == 1.5e-4 else lr
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        init_p = f"{VOL_MOUNT}/runs/stage2_turbo_super/final/adapter"
        print(f"==> Stage 3 Turbo (3/3): train_lora_turbo ({eff_run}, warm-start={init_p}, epochs={eff_epochs}, lr={eff_lr})", flush=True)
        res = train_lora_turbo.remote(
            run_name=eff_run,
            epochs=eff_epochs,
            lr=eff_lr,
            rank=48,
            alpha=96,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
            init_from_adapter=init_p,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
    if stage in ("setup_turbo", "stage2_turbo"):
        print("==> 2B Turbo (1/3): setup_turbo (ensure acestep-v15-turbo on Volume)", flush=True)
        print(setup_turbo.remote())
    if stage in ("preprocess_stage2_turbo", "stage2_turbo"):
        eff_run = "stage2_turbo_super" if run_name == "stage0" else run_name
        print(f"==> 2B Turbo (2/3): preprocess_stage2_turbo ({eff_run})", flush=True)
        print(preprocess_stage2_turbo.remote(run_name=eff_run))
    if stage in ("train_turbo", "stage2_turbo"):
        eff_run = "stage2_turbo_super" if run_name == "stage0" else run_name
        eff_rank = 48 if rank == 16 else rank
        eff_alpha = 96 if alpha == 32 else alpha
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        print(
            f"==> 2B Turbo (3/3): train_lora_turbo ({eff_run}, r={eff_rank}, a={eff_alpha}, epochs={epochs}, "
            f"lr={lr}, balance={balance_strength}, epoch_samples={eff_epoch_samples})",
            flush=True,
        )
        res = train_lora_turbo.remote(
            run_name=eff_run,
            epochs=epochs,
            lr=lr,
            rank=eff_rank,
            alpha=eff_alpha,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
    if stage in ("setup_xl", "stage2_xl"):
        print("==> 4B XL (1/3): setup_xl (download acestep-v15-xl-base onto Volume)", flush=True)
        print(setup_xl.remote())
    if stage in ("preprocess_stage2_xl", "stage2_xl"):
        eff_run = "stage2_xl_super" if run_name == "stage0" else run_name
        print(f"==> 4B XL (2/3): preprocess_stage2_xl ({eff_run})", flush=True)
        print(preprocess_stage2_xl.remote(run_name=eff_run))
    if stage in ("train_xl", "stage2_xl"):
        eff_run = "stage2_xl_super" if run_name == "stage0" else run_name
        eff_rank = 48 if rank == 16 else rank
        eff_alpha = 96 if alpha == 32 else alpha
        eff_lr = 1.2e-4 if lr == 1.5e-4 else lr
        eff_epoch_samples = 4800 if epoch_samples == 0 else epoch_samples
        print(
            f"==> 4B XL (3/3): train_lora_xl ({eff_run}, r={eff_rank}, a={eff_alpha}, epochs={epochs}, "
            f"lr={eff_lr}, balance={balance_strength}, epoch_samples={eff_epoch_samples})",
            flush=True,
        )
        res = train_lora_xl.remote(
            run_name=eff_run,
            epochs=epochs,
            lr=eff_lr,
            rank=eff_rank,
            alpha=eff_alpha,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
    if stage in ("train", "all", "stage1", "stage2"):
        if stage == "stage2" and run_name == "stage0":
            eff_run = "stage2_super"
        elif stage == "stage1" and run_name == "stage0":
            eff_run = "stage1_super"
        else:
            eff_run = run_name
        if stage == "stage2" and rank == 16:
            eff_rank, eff_alpha = 48, 96
        elif stage == "stage1" and rank == 16:
            eff_rank, eff_alpha = 32, 64
        else:
            eff_rank, eff_alpha = rank, alpha
        eff_epoch_samples = 4800 if (stage == "stage2" and epoch_samples == 0) else epoch_samples
        print(
            f"==> Train LoRA ({eff_run}, r={eff_rank}, a={eff_alpha}, epochs={epochs}, "
            f"balance={balance_strength}, epoch_samples={eff_epoch_samples})",
            flush=True,
        )
        res = train_lora.remote(
            run_name=eff_run,
            epochs=epochs,
            lr=lr,
            rank=eff_rank,
            alpha=eff_alpha,
            balance_strength=balance_strength,
            epoch_samples=eff_epoch_samples,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "loss_log"}, indent=2))
