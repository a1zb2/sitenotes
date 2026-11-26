"""All configuration, read once from the .env file (or real environment variables).

Every other module imports `settings` from here, so nothing is hardcoded elsewhere.
This module has no FastAPI dependency, so a future Gradio app.py can reuse it as-is.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _str(name: str, default: str = "") -> str:
    value = os.getenv(name, default).strip()
    # Docker --env-file and hosting dashboards keep quotes literally (python-dotenv strips
    # them), so a key pasted as "gsk_..." would be rejected. Strip one matching pair.
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return value


def _float(name: str, default: float) -> float:
    try:
        return float(_str(name) or default)
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    return int(_float(name, default))


def _list(name: str) -> list[str]:
    return [x.strip() for x in _str(name).split(",") if x.strip()]


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = _str("GROQ_API_KEY")
    gemini_api_key: str = _str("GEMINI_API_KEY")
    access_code: str = _str("ACCESS_CODE")   # shared code for the hosted demo; empty = no gate

    # Speech to text: provider order (the first that works answers).
    asr_providers: list[str] = field(default_factory=lambda: [p.lower() for p in _list("ASR_PROVIDERS")] or ["groq", "gemini"])

    # Extraction and cleanup: ordered "provider:model" chains. The defaults live HERE (not
    # only in .env) so a fresh deploy with just the API keys gets the full fallback chain.
    # Each model has its own free-tier quota; a model that hits a limit is skipped until
    # it resets (providers.cool_down). Cleanup starts on gpt-oss-20b to leave the main
    # extraction model's quota alone.
    extract_chain: list[str] = field(default_factory=lambda: _list("EXTRACT_CHAIN") or [
        "groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b", "groq:qwen/qwen3.8-27b",
        "gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite"])
    cleanup_chain: list[str] = field(default_factory=lambda: _list("CLEANUP_CHAIN") or [
        "groq:openai/gpt-oss-20b", "groq:qwen/qwen3.8-27b",
        "gemini:gemini-3.5-flash-lite", "gemini:gemini-3.1-flash-lite"])

    groq_asr_model: str = _str("GROQ_ASR_MODEL", "whisper-large-v3")
    groq_asr_fallbacks: list[str] = field(default_factory=lambda: _list("GROQ_ASR_FALLBACK_MODELS") or ["whisper-large-v3-turbo"])
    groq_asr_language: str = _str("GROQ_ASR_LANGUAGE", "hi")
    groq_reasoning_effort: str = _str("GROQ_REASONING_EFFORT", "medium").lower()   # gpt-oss only
    groq_timeout: float = _float("GROQ_TIMEOUT_SECONDS", 60)

    # Transcript cleanup (fix obvious mishearings between transcription and extraction)
    cleanup_enabled: bool = _str("CLEANUP_ENABLED", "true").lower() in ("1", "true", "yes")
    cleanup_reasoning_effort: str = _str("CLEANUP_REASONING_EFFORT", "low").lower()

    # Long audio is split at a quiet point before this many seconds (all providers)
    asr_chunk_seconds: float = _float("ASR_CHUNK_SECONDS", _float("GEMINI_ASR_CHUNK_SECONDS", 300))
    force_ipv4: bool = _str("FORCE_IPV4", _str("GEMINI_FORCE_IPV4", "true")).lower() in ("1", "true", "yes")

    gemini_asr_model: str = _str("GEMINI_ASR_MODEL", "gemini-3.6-flash")
    gemini_asr_fallbacks: list[str] = field(default_factory=lambda: _list("GEMINI_ASR_FALLBACK_MODELS") or [
        "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"])
    gemini_asr_thinking: str = _str("GEMINI_ASR_THINKING", "low").lower()
    gemini_extract_thinking: str = _str("GEMINI_EXTRACT_THINKING", "medium").lower()

    gemini_min_interval: float = _float("GEMINI_MIN_INTERVAL_SECONDS", 4)
    gemini_max_retries: int = _int("GEMINI_MAX_RETRIES", 4)
    gemini_timeout: float = _float("GEMINI_TIMEOUT_SECONDS", 90)

    extra_vocabulary: list[str] = field(default_factory=lambda: _list("EXTRA_VOCABULARY"))

    local_hf_model: str = _str("LOCAL_HF_MODEL", "Trelis/whisper-hinglish-preview")
    ollama_url: str = _str("OLLAMA_URL", "http://localhost:11434")   # used by "ollama:<model>" chain entries

    ffmpeg_path: str = _str("FFMPEG_PATH")

    host: str = _str("HOST", "127.0.0.1")
    port: int = _int("PORT", 8000)
    max_upload_mb: int = _int("MAX_UPLOAD_MB", 50)


settings = Settings()
