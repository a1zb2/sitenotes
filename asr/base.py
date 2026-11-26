"""The ASR provider interface.

Every provider only has to implement `transcribe_chunk` (one short WAV in, text out).
The shared `transcribe` method does the rest: decode any format with ffmpeg, split long
audio at quiet points, transcribe chunk by chunk (passing the tail of the previous text
for continuity), and time the whole thing.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

from audio import duration_seconds, load_audio, split_on_silence, to_wav_bytes


@dataclass
class TranscriptionResult:
    transcript: str
    duration: float      # length of the audio, seconds
    model_used: str      # e.g. "groq:whisper-large-v3"
    time_taken: float    # wall-clock seconds, including conversion and rate-limit waits
    chunks: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


class ASRProvider(ABC):
    name: str = "base"
    chunk_seconds: float = 30.0   # max audio length per model call

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Human-readable model identifier, reported back to the UI."""

    @abstractmethod
    def transcribe_chunk(self, wav_bytes: bytes, previous_text: str = "") -> tuple[str, str]:
        """Transcribe one 16 kHz mono WAV chunk. `previous_text` is the end of the
        transcript so far (empty for the first chunk). Returns (text, model that answered),
        since a provider may fall back to another model."""

    def transcribe(self, audio_path: str | Path) -> TranscriptionResult:
        start = time.perf_counter()
        samples = load_audio(audio_path)
        pieces = split_on_silence(samples, self.chunk_seconds)

        texts: list[str] = []
        models: list[str] = []
        for piece in pieces:
            tail = " ".join(texts)[-300:]
            text, model = self.transcribe_chunk(to_wav_bytes(piece), previous_text=tail)
            models.append(model)
            if text.strip():
                texts.append(text.strip())

        return TranscriptionResult(
            transcript=" ".join(texts),
            duration=round(duration_seconds(samples), 2),
            # providers report "provider:model"; several only if a fallback answered some chunks
            model_used="+".join(dict.fromkeys(models)) or f"{self.name}:{self.model_id}",
            time_taken=round(time.perf_counter() - start, 2),
            chunks=len(pieces),
        )
