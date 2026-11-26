"""STUB: local Whisper provider (ASR_PROVIDER=local_hf). NOT IMPLEMENTED YET.

Kept so Whisper can be added back later without touching the rest of the app: implement
`__init__` and `transcribe_chunk` below, and chunking/format conversion already work via
ASRProvider.transcribe.

Implementation notes (from the Trelis/whisper-hinglish-preview model card, checked 2026-11):
  * Whisper-large-v3 fine-tune, ~6.2 GB download, ~3.1 GB VRAM in bfloat16 (fits an RTX 4050).
  * Load ONCE in __init__ (get_asr() caches the provider):
        proc  = WhisperProcessor.from_pretrained(settings.local_hf_model)
        model = WhisperForConditionalGeneration.from_pretrained(
                    settings.local_hf_model, torch_dtype=torch.bfloat16).to("cuda").eval()
  * Force the decoder prompt via decoder_input_ids (NOT forced_decoder_ids):
        <|startoftranscript|> <|hi|> <|mixedcode|> <|transcribe|> <|notimestamps|>
    <|mixedcode|> is a real added token (id 51866), so convert_tokens_to_ids works.
  * Whisper only sees 30 s at a time, so keep chunk_seconds = 30.
  * Vocabulary hint: prepend <|startofprev|> + tokenised vocabulary/previous_text before the
    prompt above (Whisper's "previous context" mechanism).
  * Needs no extra packages: torch + transformers are already installed globally.
"""
from __future__ import annotations

from asr.base import ASRProvider
from config import settings


class LocalHFWhisperASR(ASRProvider):
    name = "local_hf"
    chunk_seconds = 30.0

    def __init__(self) -> None:
        raise NotImplementedError(
            "ASR_PROVIDER=local_hf is not implemented yet (see asr/local_hf.py). "
            "Set ASR_PROVIDER=gemini in .env."
        )

    @property
    def model_id(self) -> str:
        return settings.local_hf_model

    def transcribe_chunk(self, wav_bytes: bytes, previous_text: str = "") -> tuple[str, str]:
        raise NotImplementedError
