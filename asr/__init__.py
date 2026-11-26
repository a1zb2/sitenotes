"""ASR providers behind one interface, tried in the order given by ASR_PROVIDERS in .env.

    from asr import get_asr
    result = get_asr().transcribe("note.opus")   # -> TranscriptionResult
    get_asr("gemini")                            # one specific provider, no fallback

get_asr() returns a ChainASR: for every audio chunk it asks the first provider (Groq),
and if that fails with a ProviderError it asks the next one (Gemini). Providers are
imported lazily and cached, so heavy local models would load once per process.
"""
from __future__ import annotations

import importlib
import logging
from functools import lru_cache

from asr.base import ASRProvider, TranscriptionResult
from config import settings
from providers import ProviderError

log = logging.getLogger("sitenotes.asr")

PROVIDERS = {
    "groq": ("asr.groq", "GroqWhisperASR"),
    "gemini": ("asr.gemini", "GeminiASR"),
    "local_hf": ("asr.local_hf", "LocalHFWhisperASR"),   # stub for now
}


class ChainASR(ASRProvider):
    """Tries each provider in order, per chunk."""

    name = "chain"

    def __init__(self, providers: list[ASRProvider]):
        self.providers = providers
        self.chunk_seconds = min(p.chunk_seconds for p in providers)

    @property
    def model_id(self) -> str:
        return " > ".join(f"{p.name}:{p.model_id}" for p in self.providers)

    def transcribe_chunk(self, wav_bytes: bytes, previous_text: str = "") -> tuple[str, str]:
        last: ProviderError | None = None
        for i, provider in enumerate(self.providers):
            try:
                return provider.transcribe_chunk(wav_bytes, previous_text)
            except ProviderError as e:
                last = e
                if i < len(self.providers) - 1:
                    log.warning("ASR %s failed (%s) -> falling back to %s", provider.name, e, self.providers[i + 1].name)
        raise last  # every provider failed; the last message is the most relevant


def _load(name: str) -> ASRProvider:
    if name not in PROVIDERS:
        raise ValueError(f"Unknown ASR provider '{name}'. Options: {', '.join(PROVIDERS)}")
    module, cls = PROVIDERS[name]
    return getattr(importlib.import_module(module), cls)()


@lru_cache(maxsize=None)
def get_asr(name: str | None = None) -> ASRProvider:
    if name:
        return _load(name.lower())
    providers, problems = [], []
    for n in settings.asr_providers:
        try:
            providers.append(_load(n))
        except (NotImplementedError, ValueError, ProviderError) as e:
            problems.append(f"{n}: {e}")
            log.warning("Skipping ASR provider %s: %s", n, e)
    if not providers:
        raise ProviderError("No speech-to-text provider is available. " + " | ".join(problems))
    return providers[0] if len(providers) == 1 else ChainASR(providers)


__all__ = ["get_asr", "ASRProvider", "ChainASR", "TranscriptionResult", "PROVIDERS"]
