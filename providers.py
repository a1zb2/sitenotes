"""Plumbing shared by every cloud provider (Groq, Gemini).

  * ProviderError: any provider failure with a user-facing message. Provider chains
    (asr.ChainASR, extract.extract) catch it and move on to the next provider.
  * call_with_deadline: a hard wall-clock limit per call. SDK timeouts only bound each
    network read, and an overloaded API can keep a call open for minutes.
  * http_client: an httpx client that can be forced onto IPv4 (FORCE_IPV4), because
    httpx doesn't fall back to IPv4 when a network's IPv6 route is broken; it just hangs.
"""
from __future__ import annotations

import threading

import httpx

from config import settings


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
