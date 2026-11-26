"""One shared Gemini client, used by both the ASR provider and the extraction step.

Free-tier friendliness lives here so every caller gets it automatically:
  * Pacing: calls are spaced at least GEMINI_MIN_INTERVAL_SECONDS apart (thread-safe,
    so concurrent web requests queue up instead of tripping the per-minute limit).
  * Retry: 5xx/network errors are retried with backoff. A 429 on the LAST model in the
    chain is retried too, waiting exactly as long as Google says (RetryInfo.retryDelay),
    unless it's the daily quota, which won't recover for hours.
  * Fallback: if a model is out of quota (any 429: free-tier limits are per model),
    stays overloaded (503 after a couple of retries), hangs past GEMINI_TIMEOUT_SECONDS,
    or doesn't exist, we move on
    to the next model in the caller's fallback list (GEMINI_ASR_FALLBACK_MODELS /
    GEMINI_EXTRACT_FALLBACK_MODELS). Callers get back which model actually answered.
All failures surface as GeminiError (a ProviderError) with a message that is safe to show
in the UI. Gemini is now the fallback provider; Groq is tried first (see .env).
"""
from __future__ import annotations

import logging
import random
import re
import threading
import time

import httpx
from google import genai
from google.genai import errors, types

from config import settings
from providers import (Deadline, ProviderError, available, call_with_deadline, cool_down,
                       ipv4_transport, seconds_until_midnight)

log = logging.getLogger("sitenotes.gemini")
# The SDK logs every HTTP request and an "AFC is enabled" line at INFO; keep the console readable.
for _noisy in ("httpx", "google_genai", "google_genai.models"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

RETRYABLE_CODES = {429, 500, 502, 503, 504}
SERVER_RETRIES_BEFORE_FALLBACK = 2   # 5xx retries on one model before trying the next

_client: genai.Client | None = None
_client_lock = threading.Lock()
_pace_lock = threading.Lock()
_last_call = 0.0


class GeminiError(ProviderError):
    """A Gemini failure with a user-facing message."""


def get_client() -> genai.Client:
    global _client
    with _client_lock:
        if _client is None:
            if not settings.gemini_api_key:
                raise GeminiError(
                    "GEMINI_API_KEY is not set. Add it to the .env file "
                    "(free key: https://aistudio.google.com/apikey)."
                )
            transport = ipv4_transport()   # see providers.py: broken IPv6 routes hang httpx
            client_args = {"transport": transport} if transport else None
            _client = genai.Client(
                api_key=settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=int(settings.gemini_timeout * 1000), client_args=client_args
                ),
            )
        return _client


def thinking_config(level: str) -> types.ThinkingConfig | None:
    """Map 'low' / 'medium' / 'high' from .env to the SDK enum; empty means 'don't send'."""
    if not level:
        return None
    try:
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel[level.upper()])
    except KeyError:
        log.warning("Unknown thinking level %r, ignoring it", level)
        return None


def _wait_turn() -> None:
    """Block until at least GEMINI_MIN_INTERVAL_SECONDS have passed since the last call."""
    global _last_call
    with _pace_lock:
        wait = settings.gemini_min_interval - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()


def _suggested_delay(blob: str) -> float | None:
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", blob)
    return float(m.group(1)) + 1 if m else None


def _friendly(code: int | None, blob: str, model: str) -> str:
    if code == 429:
        if "PerDay" in blob:
            return (f"Gemini's free daily quota for '{model}' is used up. It resets at midnight "
                    "Pacific time; try later or set a different model in .env.")
        return "Gemini is rate-limiting requests right now (free tier). Wait a minute and try again."
    if code == 400 and "API key" in blob:
        return "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
    if code in (401, 403):
        return "Gemini refused the request (permission denied). Check that the API key is valid."
    if code == 404:
        return f"Gemini model '{model}' was not found. Check the model name in .env."
    if code and code >= 500:
        return "Gemini is temporarily unavailable. Please try again in a moment."
    return f"Gemini request failed ({code}): {blob[:200]}"


class _TryNextModel(Exception):
    """Internal: this model can't serve the request right now, but another one might."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


def generate(
    model: str,
    contents,
    config: types.GenerateContentConfig,
    fallbacks: list[str] | None = None,
    fail_fast: bool = False,
) -> tuple[types.GenerateContentResponse, str]:
    """generate_content with pacing, retries and model fallback.

    `fallbacks` are tried in order if `model` can't answer. Models resting after a 429 are
    skipped. fail_fast=True means the caller has more options after this call (a longer
    chain), so give up quickly instead of retrying with long waits.
    Returns (response, model_that_answered). Raises GeminiError when every model fails.
    """
    chain = [m for m in dict.fromkeys([model, *(fallbacks or [])]) if available(f"gemini:{m}")]
    last_message = "Gemini models are resting after hitting their quota; try again later."
    for i, name in enumerate(chain):
        is_last = i == len(chain) - 1
        try:
            return _generate_one(name, contents, config, has_fallback=fail_fast or not is_last), name
        except _TryNextModel as e:
            last_message = e.message
            if not is_last:
                log.warning("%s unavailable (%s) -> falling back to %s", name, e.message, chain[i + 1])
    raise GeminiError(last_message)


def _generate_one(model: str, contents, config, has_fallback: bool) -> types.GenerateContentResponse:
    client = get_client()
    if model.startswith("gemini-2") and config.thinking_config is not None:
        config = config.model_copy(update={"thinking_config": None})  # 2.x has no thinking_level
    attempts = settings.gemini_max_retries + 1
    server_errors = 0
    for attempt in range(1, attempts + 1):
        _wait_turn()
        try:
            return call_with_deadline(
                lambda: client.models.generate_content(model=model, contents=contents, config=config),
                settings.gemini_timeout,
            )
        except Deadline as e:
            message = f"{model} took longer than {settings.gemini_timeout:.0f}s"
            if has_fallback:
                raise _TryNextModel(message) from e
            if attempt == attempts:
                raise GeminiError("Gemini is responding very slowly right now. Please try again.") from e
            code, delay = "timeout", 2.0
        except errors.APIError as e:
            code, blob = e.code, f"{e.message} {e.details}"
            message = _friendly(code, blob, model)
            daily = code == 429 and "PerDay" in blob
            if daily:   # free quota is per model and resets at midnight Pacific: rest until then
                cool_down(f"gemini:{model}", seconds_until_midnight(-8), "daily quota used up")
            elif code == 429:
                cool_down(f"gemini:{model}", _suggested_delay(blob) or 60, "rate limit")
            server_errors += code >= 500
            timed_out = code == 504   # a hung model wastes minutes per try; don't retry it
            # Free-tier quotas are per model, so any 429 means "this model is out for now":
            # move straight to the next model rather than waiting on this one.
            if has_fallback and (code == 429 or code == 404 or timed_out
                                 or server_errors > SERVER_RETRIES_BEFORE_FALLBACK):
                raise _TryNextModel(message) from e
            if code not in RETRYABLE_CODES or daily or attempt == attempts:
                raise GeminiError(message) from e
            delay = _suggested_delay(blob) or min(60.0, 2.0 * 2 ** attempt) + random.uniform(0, 1)
        except httpx.TransportError as e:  # timeouts, dropped connections
            if has_fallback and isinstance(e, httpx.TimeoutException):
                raise _TryNextModel(f"{model} timed out") from e
            if attempt == attempts:
                raise GeminiError("Could not reach Gemini (network problem or timeout).") from e
            code, delay = "network", min(60.0, 2.0 * 2 ** attempt)
        log.warning("%s: %s error, retry %d/%d in %.0fs", model, code, attempt, attempts - 1, delay)
        time.sleep(delay)
    raise GeminiError("Gemini request failed after retries.")  # unreachable, keeps type-checkers happy
