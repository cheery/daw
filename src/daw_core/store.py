"""Content-addressed immutable artifact store (SHA-256) with canonical 48 kHz stereo audio I/O."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np

from .schema import DEFAULT_SAMPLE_RATE

try:
    import soundfile as _sf  # type: ignore
except ImportError:
    _sf = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def _ensure_stereo_f32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    elif arr.ndim == 2 and arr.shape[1] == 1:
        arr = np.repeat(arr, 2, axis=1)
    elif arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"Expected mono or stereo audio, got shape {arr.shape}")
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32)


def _resample_linear(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(audio) == 0:
        return audio
    ratio = dst_sr / src_sr
    dst_len = max(1, int(round(len(audio) * ratio)))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    out = np.empty((dst_len, audio.shape[1]), dtype=np.float32)
    for ch in range(audio.shape[1]):
        out[:, ch] = np.interp(x_new, x_old, audio[:, ch]).astype(np.float32)
    return out


def _write_wav_pcm24(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    arr = _ensure_stereo_f32(audio)
    scaled = np.clip(np.round(arr.astype(np.float64) * 8388608.0), -8388608, 8388607).astype(np.int32)
    # Pack 24-bit signed little-endian samples
    raw = scaled.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        raw = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((len(raw), 4), dtype=np.uint8)
        padded[:, :3] = raw
        # Sign-extend bit 23 into byte 3
        padded[:, 3] = np.where(raw[:, 2] >= 128, 255, 0)
        arr = padded.view("<i4").reshape(-1).astype(np.float32) / 8388608.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    return _ensure_stereo_f32(arr.reshape(-1, nch)), sr


def read_audio_file(path: Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Read an audio file as stereo float32 ndarray [N, 2]."""
    path = Path(path)
    if _sf is not None:
        data, sr = _sf.read(path, dtype="float32", always_2d=True)
        audio = _ensure_stereo_f32(data)
    elif path.suffix.lower() == ".wav":
        audio, sr = _read_wav_stdlib(path)
    elif shutil.which("ffmpeg"):
        sr = target_sr or DEFAULT_SAMPLE_RATE
        cmd = [
            "ffmpeg", "-v", "error", "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "pipe:1",
        ]
        proc = subprocess.run(cmd, check=True, capture_output=True)
        audio = _ensure_stereo_f32(np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, 2))
    else:
        raise RuntimeError(f"Cannot read {path.suffix}; install soundfile or ffmpeg")
    if target_sr is not None and sr != target_sr:
        audio = _resample_linear(audio, sr, target_sr)
        sr = target_sr
    return audio, sr


def write_audio_file(path: Path, audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
    """Write canonical stereo PCM_24 FLAC or WAV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = _ensure_stereo_f32(audio)
    suffix = path.suffix.lower()
    if suffix not in {".flac", ".wav"}:
        raise ValueError(f"Unsupported audio output format: {suffix}")
    if _sf is not None:
        _sf.write(path, arr, sample_rate, subtype="PCM_24")
    elif suffix == ".wav":
        _write_wav_pcm24(path, arr, sample_rate)
    elif shutil.which("ffmpeg"):
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            _write_wav_pcm24(tmp_path, arr, sample_rate)
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-i", str(tmp_path), "-c:a", "flac", "-sample_fmt", "s32", str(path)],
                check=True,
                capture_output=True,
            )
        finally:
            tmp_path.unlink(missing_ok=True)
    else:
        raise RuntimeError("Cannot write FLAC without soundfile or ffmpeg")


class ArtifactStore:
    """Content-addressed immutable store under `<project>/store/`."""

    def __init__(self, root: Path, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.sample_rate = sample_rate

    def path_for(self, digest: str, ext: str) -> Path:
        ext = ext.lstrip(".")
        return self.root / f"{digest}.{ext}"

    def put_bytes(self, data: bytes, ext: str) -> str:
        digest = sha256_bytes(data)
        dest = self.path_for(digest, ext)
        if not dest.exists():
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            tmp.write_bytes(data)
            tmp.replace(dest)
        return digest

    def put_json(self, obj: Any) -> str:
        return self.put_bytes(canonical_json_bytes(obj), "json")

    def put_text(self, text: str, ext: str = "txt") -> str:
        return self.put_bytes(text.encode("utf-8"), ext)

    def put_audio(self, audio: np.ndarray, sample_rate: int | None = None, *, ext: str | None = None) -> tuple[str, str]:
        sr = sample_rate or self.sample_rate
        arr = _ensure_stereo_f32(audio)
        if sr != self.sample_rate:
            arr = _resample_linear(arr, sr, self.sample_rate)
            sr = self.sample_rate
        chosen_ext = ext or ("flac" if (_sf is not None or shutil.which("ffmpeg")) else "wav")
        with tempfile.NamedTemporaryFile(suffix=f".{chosen_ext}", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            write_audio_file(tmp_path, arr, sr)
            data = tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)
        digest = self.put_bytes(data, chosen_ext)
        return digest, chosen_ext

    def get_bytes(self, digest: str, ext: str) -> bytes:
        path = self.path_for(digest, ext)
        data = path.read_bytes()
        if sha256_bytes(data) != digest:
            raise ValueError(f"Artifact integrity mismatch for {path.name}")
        return data

    def get_json(self, digest: str) -> Any:
        return json.loads(self.get_bytes(digest, "json").decode("utf-8"))

    def get_text(self, digest: str, ext: str = "txt") -> str:
        return self.get_bytes(digest, ext).decode("utf-8")

    def get_audio(self, digest: str, ext: str) -> tuple[np.ndarray, int]:
        path = self.path_for(digest, ext)
        if sha256_bytes(path.read_bytes()) != digest:
            raise ValueError(f"Audio artifact integrity mismatch for {path.name}")
        return read_audio_file(path, target_sr=self.sample_rate)
