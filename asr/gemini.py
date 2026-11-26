"""Gemini speech-to-text provider (ASR_PROVIDER=gemini).

The audio is sent inline as WAV bytes (chunks of up to GEMINI_ASR_CHUNK_SECONDS stay well
under the ~20 MB inline request limit). The system instruction asks for a faithful,
verbatim Hinglish transcript, because the extraction step needs the supervisor's real
words, including hedges like "shayad", to judge what is vague.
"""
from __future__ import annotations

import re

from google.genai import types

from asr.base import ASRProvider
from asr.vocab import vocabulary
from config import settings
from gemini_client import GeminiError, generate, thinking_config

NO_SPEECH = "[no speech]"

SYSTEM_PROMPT = """You transcribe voice notes recorded by site supervisors on Indian architecture and interior-design projects. They speak casual Hinglish: Hindi and English mixed, often within one sentence, with construction-site jargon.

Transcribe EXACTLY what is spoken:
- Write Hindi words in Devanagari and English words in Latin script, each as it was spoken. Example: "कल तक false ceiling का POP वाला काम complete हो जाएगा, शायद".
- Do not translate, summarise, paraphrase, reorder, or fix grammar. Keep the speaker's own words and word order.
- Keep fillers and hedges that carry meaning: शायद, लगभग, थोड़ा, पक्का, maybe, around, approx, I think. Drop only meaningless sounds (um, uh, hmm) and stutters.
- Keep vague references exactly as said (e.g. "वो वाला काम", "ऊपर वाले कमरे में", "परसों तक"). Never replace them with a guess.
- Write numbers, quantities and measurements in digits without changing their value (e.g. 12 bags, 8 x 4 ft, 3rd floor).
- If a word is unclear, write your best guess followed by [?]. If a stretch is inaudible, write [inaudible].
- If more than one person speaks, start each change of speaker on a new line with "Speaker 1:", "Speaker 2:", and so on.

Spelling hint. These site terms come up often; when you hear one, spell it this way. Do not insert a term that was not actually spoken:
{vocab}

Output only the transcript text: no title, no timestamps, no quotes, no commentary. If the audio has no speech, output exactly """ + NO_SPEECH


class GeminiASR(ASRProvider):
    name = "gemini"

    def __init__(self) -> None:
        self.chunk_seconds = settings.asr_chunk_seconds
        self._model = settings.gemini_asr_model
        self._config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.format(vocab=", ".join(vocabulary())),
            thinking_config=thinking_config(settings.gemini_asr_thinking),
        )

    @property
    def model_id(self) -> str:
        return self._model

    def transcribe_chunk(self, wav_bytes: bytes, previous_text: str = "") -> tuple[str, str]:
        instruction = "Transcribe this voice note."
        if previous_text:
            instruction = (
                "This audio continues a longer voice note. The transcript so far ends with:\n"
                f"\"...{previous_text}\"\n"
                "Transcribe only this new audio; do not repeat the earlier text."
            )
        response, model_used = generate(
            self._model,
            [types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"), instruction],
            self._config,
            fallbacks=settings.gemini_asr_fallbacks,
        )
        text = response.text
        if text is None:
            reason = getattr(response.candidates[0], "finish_reason", None) if response.candidates else None
            raise GeminiError(f"Gemini returned no transcript (finish reason: {reason}).")
        return _clean(text), f"gemini:{model_used}"


def _clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-z]*\n?|\n?```$", "", text).strip()   # stray code fences
    if text.strip("\"'").lower() == NO_SPEECH:
        return ""
    return text
