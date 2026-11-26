"""Plumbing shared by every cloud provider (Groq, Gemini).

  * ProviderError: any provider failure with a user-facing message. Provider chains
    (asr.ChainASR, extract.extract) catch it and move on to the next provider.
  * call_with_deadline: a hard wall-clock limit per call. SDK timeouts only bound each
    network read, and an overloaded API can keep a call open for minutes.
  * http_client: an httpx client that can be forced onto IPv4 (FORCE_IPV4), because
    httpx doesn't fall back to IPv4 when a network's IPv6 route is broken; it just hangs.
"""
from __future__ import annotations

import logging
import re
import threading
import time

import httpx

from config import settings

log = logging.getLogger("sitenotes.providers")


class ProviderError(RuntimeError):
    """A provider couldn't serve the request; the message is safe to show in the UI."""


class Deadline(Exception):
    """A call exceeded its wall-clock limit."""


def call_with_deadline(fn, seconds: float):
    """Run fn() but give up after `seconds`. The abandoned call keeps running in a
    daemon thread and its result is ignored (it can't block the process from exiting)."""
    box: dict = {}

    def run():
        try:
            box["result"] = fn()
        except BaseException as e:  # noqa: BLE001 - re-raised in the caller's thread
            box["error"] = e

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    if worker.is_alive():
        raise Deadline()
    if "error" in box:
        raise box["error"]
    return box["result"]


def ipv4_transport() -> httpx.HTTPTransport | None:
    """Binding the local side to 0.0.0.0 forces IPv4 connections."""
    return httpx.HTTPTransport(local_address="0.0.0.0") if settings.force_ipv4 else None


def http_client(timeout: float) -> httpx.Client:
    return httpx.Client(transport=ipv4_transport(), timeout=timeout)


# --------------------------------------------------------------------------- rate-limit memory
# "provider:model" -> unix time when it may be used again. When a model answers 429 we skip
# it until then, instead of hitting the same exhausted quota on every note. In memory only:
# a restart (or Render waking up) forgets it, which costs at most one extra 429 per model.
_cooldowns: dict[str, float] = {}
_cool_lock = threading.Lock()


def cool_down(key: str, seconds: float, reason: str) -> None:
    seconds = max(1.0, seconds)
    with _cool_lock:
        _cooldowns[key] = max(_cooldowns.get(key, 0.0), time.time() + seconds)
    log.warning("Skipping %s for %s (%s)", key, _human(seconds), reason)


def available(key: str) -> bool:
    with _cool_lock:
        return time.time() >= _cooldowns.get(key, 0.0)


def _human(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def seconds_until_midnight(utc_offset_hours: float) -> float:
    """Seconds until the next midnight in a fixed UTC offset. Gemini free quotas reset at
    midnight Pacific (UTC-8; at most an hour off in summer, slim images have no tz data),
    Groq's daily limits at midnight UTC."""
    local = time.time() + utc_offset_hours * 3600
    return 86400 - local % 86400


def parse_wait(text: str) -> float | None:
    """"Please try again in 1h2m3.5s" / "7m12.5s" / "2.5s" / "350ms" -> seconds."""
    m = re.search(r"try again in\s+((?:[\d.]+(?:ms|h|m|s))+)", text)
    if not m:
        return None
    units = {"h": 3600, "m": 60, "s": 1, "ms": 0.001}
    return sum(float(n) * units[u] for n, u in re.findall(r"([\d.]+)(ms|h|m|s)", m.group(1)))
