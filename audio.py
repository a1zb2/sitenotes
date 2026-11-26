"""Audio helpers shared by every ASR provider.

1. `load_audio` decodes ANY input (WhatsApp .opus/.ogg, .m4a, .mp3, browser .webm, .wav)
   with ffmpeg into 16 kHz mono 16-bit samples, the format speech models expect.
2. `split_on_silence` cuts long recordings into chunks, choosing the quietest moment
   near each boundary so we don't slice a word in half.
3. `to_wav_bytes` wraps samples back into a .wav file in memory, ready to send to a model.
"""
from __future__ import annotations

import io
import os
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

from config import settings

SAMPLE_RATE = 16_000


class AudioError(Exception):
    """Raised with a user-friendly message when audio can't be read."""


def _winget_ffmpeg() -> str | None:
    """winget installs ffmpeg under %LOCALAPPDATA%; terminals opened before the install
    (including VS Code's, until VS Code restarts) don't have it on PATH yet."""
    root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet"
    candidates = [root / "Links" / "ffmpeg.exe", *root.glob("Packages/Gyan.FFmpeg*/*/bin/ffmpeg.exe")]
    return next((str(p) for p in candidates if p.is_file()), None)


def _ffmpeg() -> str:
    exe = settings.ffmpeg_path or shutil.which("ffmpeg") or _winget_ffmpeg()
    if not exe:
        raise AudioError(
            "ffmpeg was not found. Install it with `winget install Gyan.FFmpeg`, then open a new "
            "terminal (or set FFMPEG_PATH in .env)."
        )
    return exe


def load_audio(path: str | Path) -> np.ndarray:
    """Decode any audio file into 16 kHz mono int16 samples."""
    cmd = [
        _ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path),
        "-vn",                      # ignore any video/cover-art stream
        "-ac", "1",                 # mono
        "-ar", str(SAMPLE_RATE),    # 16 kHz
        "-f", "s16le", "-",         # raw 16-bit PCM to stdout
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="ignore").strip().splitlines()
        raise AudioError(
            "Could not read this audio file. Is it a valid recording? "
            f"(ffmpeg: {detail[-1] if detail else 'unknown error'})"
        )
    samples = np.frombuffer(proc.stdout, dtype=np.int16)
    if samples.size < SAMPLE_RATE // 2:
        raise AudioError("The recording is empty or shorter than half a second.")
    return samples


def duration_seconds(samples: np.ndarray) -> float:
    return len(samples) / SAMPLE_RATE


def split_on_silence(
    samples: np.ndarray,
    max_seconds: float,
    search_seconds: float = 10.0,
    window_ms: int = 50,
) -> list[np.ndarray]:
    """Split audio into chunks no longer than `max_seconds`.

    Each cut is placed at the quietest 50 ms window within the last `search_seconds`
    before the limit, which is almost always a pause between words.
    """
    max_len = int(max_seconds * SAMPLE_RATE)
    if len(samples) <= max_len:
        return [samples]

    win = int(SAMPLE_RATE * window_ms / 1000)
    chunks, start = [], 0
    while len(samples) - start > max_len:
        hard_end = start + max_len
        search_start = max(start + max_len // 2, hard_end - int(search_seconds * SAMPLE_RATE))
        region = samples[search_start:hard_end].astype(np.float32)
        n_win = len(region) // win
        if n_win:
            energy = (region[: n_win * win].reshape(n_win, win) ** 2).mean(axis=1)
            cut = search_start + int(energy.argmin()) * win + win // 2
        else:
            cut = hard_end
        chunks.append(samples[start:cut])
        start = cut
    chunks.append(samples[start:])
    return chunks


def to_wav_bytes(samples: np.ndarray) -> bytes:
    """Wrap int16 samples in a WAV container, in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()
