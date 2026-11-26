"""Groq Whisper provider (primary). whisper-large-v3 with whisper-large-v3-turbo as fallback.

Whisper takes two hints:
  * language="hi": forces Hindi decoding (better accuracy and latency than auto-detect).
  * prompt: up to 224 tokens that Whisper treats as "the text before this audio". It copies
    the STYLE of that text, so we start with a short neutral Hinglish example sentence in
    mixed script, then the site vocabulary (spelling hints), then the tail of the previous
    chunk on long notes. With the vocabulary alone, Whisper sometimes wrote a whole clip in
    Devanagari ("सेकंड फ्लोर", "मास्टर पेटरूम"); with the example it keeps English words
    in Latin script ("second floor", "Master bedroom"). The example deliberately shares no
    phrases with the test clips, so it can't leak words into transcripts.
"""
from __future__ import annotations

from asr.base import ASRProvider
from asr.vocab import vocabulary
from config import settings
from groq_client import call

PREVIOUS_TEXT_CHARS = 120   # Devanagari is token-hungry; stay well inside Whisper's 224 tokens
STYLE_EXAMPLE = "हाँ सर, site पे carpenter आ गया है, कल से wardrobe का काम start करेंगे।"


class GroqWhisperASR(ASRProvider):
    name = "groq"

    def __init__(self) -> None:
        self.chunk_seconds = settings.asr_chunk_seconds   # 300 s of 16 kHz WAV ≈ 9.6 MB < 25 MB limit
        self._models = [settings.groq_asr_model, *settings.groq_asr_fallbacks]
        self._vocab_prompt = f"{STYLE_EXAMPLE} {', '.join(vocabulary())}"

    @property
    def model_id(self) -> str:
        return self._models[0]

    def transcribe_chunk(self, wav_bytes: bytes, previous_text: str = "") -> tuple[str, str]:
        prompt = self._vocab_prompt
        if previous_text:
            prompt += ". " + previous_text[-PREVIOUS_TEXT_CHARS:]

        def request(client, model):
            return client.audio.transcriptions.create(
                file=("chunk.wav", wav_bytes),
                model=model,
                language=settings.groq_asr_language or None,
                prompt=prompt,
                response_format="json",
                temperature=0.0,
            )

        result, model = call(self._models, request)
        return (result.text or "").strip(), f"groq:{model}"
