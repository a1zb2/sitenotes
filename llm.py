"""Structured-JSON LLM calls across providers, shared by extraction and cleanup.

A chain is an ordered list of "provider:model" entries (EXTRACT_CHAIN / CLEANUP_CHAIN in
config.py). Callers try each entry in turn; models that recently hit a rate limit are
skipped automatically (see providers.cool_down), so a used-up daily quota isn't retried
on every note.
"""
from __future__ import annotations

import httpx
from google.genai import types

import groq_client
from config import settings
from gemini_client import generate, thinking_config
from providers import ProviderError

PROVIDERS = ("groq", "gemini", "ollama")


def parse_chain(entries: list[str]) -> list[tuple[str, str]]:
    """["groq:openai/gpt-oss-120b", "ollama:qwen3:8b"] -> [("groq", "openai/gpt-oss-120b"), ...]
    (split at the FIRST colon: Ollama model names contain colons themselves)."""
    chain = []
    for entry in entries:
        provider, _, model = entry.partition(":")
        provider = provider.strip().lower()
        if provider not in PROVIDERS or not model.strip():
            raise ValueError(f"Bad chain entry '{entry}': use provider:model with provider in {PROVIDERS}")
        chain.append((provider, model.strip()))
    return chain


def json_call(
    provider: str,
    model: str,
    system: str,
    user: str,
    schema: dict,
    *,
    schema_name: str,
    max_tokens: int,
    groq_reasoning: str = "",
    gemini_thinking: str = "",
    fail_fast: bool = True,
) -> tuple[str, str]:
    """One schema-constrained call. Returns (raw JSON text, "provider:model").
    Raises ProviderError when this model can't answer (the caller moves on)."""
    if provider == "groq":
        def request(client, m):
            extra = {"reasoning_effort": groq_reasoning} if groq_reasoning and m.startswith("openai/gpt-oss") else {}
            return client.chat.completions.create(
                model=m,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}},
                max_completion_tokens=max_tokens,
                **extra,
            )
        response, used = groq_client.call([model], request)
        text = response.choices[0].message.content

    elif provider == "gemini":
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=schema,
            thinking_config=thinking_config(gemini_thinking),
        )
        response, used = generate(model, user, config, fail_fast=fail_fast)
        text = response.text

    else:  # ollama: fully local, no quota
        try:
            r = httpx.post(
                f"{settings.ollama_url.rstrip('/')}/api/chat",
                json={"model": model, "stream": False, "format": schema, "options": {"temperature": 0.2},
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                timeout=httpx.Timeout(300, connect=5),
            )
            r.raise_for_status()
        except httpx.ConnectError as e:
            raise ProviderError(f"Ollama is not running at {settings.ollama_url}.") from e
        except httpx.HTTPError as e:
            raise ProviderError(f"Ollama request failed: {e}") from e
        text, used = r.json()["message"]["content"], model

    if not text:
        raise ProviderError(f"{provider}:{used} returned an empty answer.")
    return text, f"{provider}:{used}"
