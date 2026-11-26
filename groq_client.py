"""Shared Groq client (primary provider for both stages), via the `groq` SDK, which
talks to Groq's OpenAI-compatible API.

Deliberately simple resilience, because Groq is fast and its limits are generous:
  * 5xx / timeout / connection error -> retry the same model ONCE, then next model
  * 429 (rate limit), 4xx            -> next model immediately; a 429 also puts the model
                                        to rest until Groq says it's usable again (until
                                        midnight UTC for a daily limit), so later notes skip it
  * when the caller's model list is exhausted -> GroqError, and the provider chain
    falls back to the next provider (Gemini)
"""
from __future__ import annotations

import logging
import threading

import groq

from config import settings
from providers import (Deadline, ProviderError, available, call_with_deadline, cool_down,
                       http_client, parse_wait, seconds_until_midnight)

log = logging.getLogger("sitenotes.groq")

_client: groq.Groq | None = None
_lock = threading.Lock()


class GroqError(ProviderError):
    pass


def get_client() -> groq.Groq:
    global _client
    with _lock:
        if _client is None:
            if not settings.groq_api_key:
                raise GroqError("GROQ_API_KEY is not set in .env (free key: https://console.groq.com/keys).")
            _client = groq.Groq(
                api_key=settings.groq_api_key,
                max_retries=0,                       # we handle retries ourselves
                timeout=settings.groq_timeout,
                http_client=http_client(settings.groq_timeout),
            )
        return _client


def _friendly(e: Exception, model: str) -> str:
    if isinstance(e, Deadline):
        return f"Groq {model} took longer than {settings.groq_timeout:.0f}s."
    if isinstance(e, groq.AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in .env."
    if isinstance(e, groq.RateLimitError):
        return f"Groq rate limit reached for {model}. Wait a minute and try again."
    if isinstance(e, groq.NotFoundError):
        return f"Groq model '{model}' was not found. Check the model name in .env."
    if isinstance(e, (groq.APIConnectionError, groq.APITimeoutError)):
        return "Could not reach Groq (network problem or timeout)."
    if isinstance(e, groq.APIStatusError):
        if e.status_code >= 500:
            return "Groq is temporarily unavailable."
        return f"Groq request failed ({e.status_code}): {str(e)[:200]}"
    return f"Groq request failed: {e}"


def _rest(model: str, e: groq.RateLimitError) -> None:
    """Remember a 429 so this model is skipped until Groq says it's usable again.
    Daily limits (RPD/TPD) without a stated wait rest until midnight UTC."""
    text = str(e)
    daily = "per day" in text.lower() or "(rpd)" in text.lower() or "(tpd)" in text.lower()
    wait = parse_wait(text)
    try:
        wait = wait or float(e.response.headers.get("retry-after", ""))
    except (TypeError, ValueError):
        pass
    if daily:
        cool_down(f"groq:{model}", wait or seconds_until_midnight(0), "daily limit reached")
    else:
        cool_down(f"groq:{model}", wait or 30, "per-minute limit reached")


def _retryable(e: Exception) -> bool:
    if isinstance(e, (Deadline, groq.APIConnectionError, groq.APITimeoutError)):
        return True
    return isinstance(e, groq.APIStatusError) and e.status_code >= 500


def call(models: list[str], fn):
    """Run fn(client, model) on each model in turn until one succeeds.

    Returns (result, model_that_answered). Raises GroqError if every model fails.
    """
    client = get_client()
    models = [m for m in dict.fromkeys(models) if available(f"groq:{m}")]
    last = "Groq models are resting after hitting their rate limits; using the next provider."
    for i, model in enumerate(models):
        for attempt in (1, 2):
            try:
                return call_with_deadline(lambda: fn(client, model), settings.groq_timeout), model
            except (groq.APIError, Deadline) as e:
                if isinstance(e, groq.AuthenticationError):
                    raise GroqError(_friendly(e, model)) from e   # no point trying other models
                if isinstance(e, groq.RateLimitError):
                    _rest(model, e)
                last = _friendly(e, model)
                if attempt == 1 and _retryable(e):
                    log.warning("%s: %s, retrying once", model, last)
                    continue
                if i < len(models) - 1:
                    log.warning("%s: %s -> trying next Groq model", model, last)
                break
    raise GroqError(last)
