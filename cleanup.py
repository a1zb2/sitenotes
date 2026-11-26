"""Stage 1.5: fix obvious speech-recognition mishearings before extraction.

Whisper sometimes hears a site word as a similar-sounding one: "wrong shade" -> "wrong site",
"मंडे" -> "पंडे", "railing" -> "driving". A cheap call spots these using the site vocabulary,
weekdays and names from the project context. It walks CLEANUP_CHAIN (config.py), which starts
on Groq gpt-oss-20b so the main extraction model's quota is left alone.

Safety rails, so nothing changes silently or gets rephrased:
  * The model returns only a list of {heard, corrected, reason}; it never rewrites the text.
    Python applies the fixes.
  * A fix is applied only if `heard` appears EXACTLY ONCE in the transcript (so "site" in
    "site पे" can't be swapped by accident), is at most 4 words, and doesn't overlap another fix.
  * Every applied fix is returned with its position, so the UI highlights the corrected
    word and shows the original on hover.
  * Best effort: if every model in the chain is unavailable, the original transcript is
    used unchanged.

No FastAPI imports: usable from a Gradio app as well.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from asr.vocab import vocabulary
from config import settings
from llm import json_call, parse_chain
from providers import ProviderError

log = logging.getLogger("sitenotes.cleanup")

MAX_FIXES = 15
MAX_HEARD_WORDS = 4


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fix(_Strict):
    heard: str = Field(description="Words copied EXACTLY from the transcript, 1-4 words, unique in the transcript (include a neighbouring word if needed).")
    corrected: str = Field(description="What was most likely said instead of exactly those words.")
    reason: str = Field(description="Very short reason in English, e.g. 'weekday misheard', 'laminate shade, not site'.")


class Fixes(_Strict):
    corrections: list[Fix]


SCHEMA = Fixes.model_json_schema()

PROMPT = """You proofread speech-recognition transcripts of Hinglish voice notes from Indian construction and interior-design sites. Find words that were clearly MISHEARD and give what was most likely said.

Fix a word only when it clearly doesn't fit the site context AND a similar-sounding site word fits much better. Typical cases:
- Weekdays inside a time phrase: "पंडे तक" / "मंडे" -> "Monday", "संडे" -> "Sunday".
- Fixtures and materials: "laminate wrong site का" -> "laminate wrong shade का"; "balcony पे driving" -> "balcony पे railing"; also switchboard, skirting, hinges, handle, grill, sanitary, fitting, shade.
- People: a garbled version of a name listed in the project context -> that name.

Rules:
- Return only corrections. Never rewrite, rephrase, translate, re-punctuate or "improve" the text.
- heard: copied character for character from the transcript, 1-4 words, and it must occur only once in the transcript; if the word occurs more than once, include a neighbouring word to make it unique. corrected: the replacement for exactly those words (keep the neighbouring word).
- Leave alone: words that make sense, Hindi spelling variants, grammar, fillers, numbers, the speaker's style.
- Never invent names, surnames or details. If unsure, don't fix it.
- Write English words in Latin script, as the transcript does.
- Nothing to fix -> empty list.

Site vocabulary: {vocab}"""


@dataclass
class Correction:
    original: str   # what Whisper heard
    corrected: str  # what we put in the transcript
    reason: str
    start: int      # span of `corrected` in the cleaned transcript
    end: int


@dataclass
class CleanupResult:
    text: str
    corrections: list[Correction] = field(default_factory=list)
    model_used: str | None = None

    def corrections_dicts(self) -> list[dict]:
        return [asdict(c) for c in self.corrections]


def cleanup(transcript: str, context: str = "") -> CleanupResult:
    if not settings.cleanup_enabled or not transcript.strip():
        return CleanupResult(transcript)

    system = PROMPT.format(vocab=", ".join(vocabulary()))
    user = f"<project_context>\n{context.strip() or '(none given)'}\n</project_context>\n\n<transcript>\n{transcript}\n</transcript>"

    try:
        chain = parse_chain(settings.cleanup_chain)
    except ValueError as e:
        log.warning("Transcript cleanup skipped: CLEANUP_CHAIN is misconfigured (%s)", e)
        return CleanupResult(transcript)

    for i, (provider, model) in enumerate(chain):
        try:
            raw, used = json_call(
                provider, model, system, user, SCHEMA,
                schema_name="corrections", max_tokens=2048,
                groq_reasoning=settings.cleanup_reasoning_effort, gemini_thinking="low",
                fail_fast=True,   # best effort: never wait on retries for cleanup
            )
            fixes = Fixes.model_validate_json(raw).corrections
        except (ProviderError, ValidationError) as e:
            log.warning("Cleanup via %s:%s failed (%s)%s", provider, model, str(e)[:120],
                        " -> trying next model" if i < len(chain) - 1 else "")
            continue
        text, corrections = apply_fixes(transcript, fixes)
        if corrections:
            log.info("Cleanup (%s): %s", used, "; ".join(f"{c.original} -> {c.corrected}" for c in corrections))
        return CleanupResult(text, corrections, used)

    log.warning("Transcript cleanup skipped: no model in the chain was available")
    return CleanupResult(transcript)


_LETTER = r"[\wऀ-ॣ०-ॿ]"   # word characters incl. Devanagari vowel signs


def _occurrences(text: str, words: str) -> list[tuple[int, int]]:
    pattern = rf"(?<!{_LETTER}){re.escape(words)}(?!{_LETTER})"
    return [m.span() for m in re.finditer(pattern, text)]


def _changed_part(heard: str, corrected: str) -> tuple[int, int, int, int]:
    """Trim words shared at both ends ("wrong site" vs "wrong shade" -> only "site"/"shade"
    changed), so the highlight covers just the corrected word. Returns character offsets
    (heard_start, heard_end, corrected_start, corrected_end)."""
    h, c = heard.split(" "), corrected.split(" ")
    pre = 0
    while pre < min(len(h), len(c)) - 1 and h[pre] == c[pre]:
        pre += 1
    suf = 0
    while suf < min(len(h), len(c)) - pre - 1 and h[-1 - suf] == c[-1 - suf]:
        suf += 1
    def offsets(words: list[str]) -> tuple[int, int]:
        start = sum(len(w) + 1 for w in words[:pre])
        end = len(" ".join(words)) - sum(len(w) + 1 for w in words[len(words) - suf:])
        return start, end
    return (*offsets(h), *offsets(c))


def apply_fixes(text: str, fixes: list[Fix]) -> tuple[str, list[Correction]]:
    edits = []   # (start, end, heard, corrected, reason) in the ORIGINAL text
    for f in fixes[:MAX_FIXES]:
        heard, new = f.heard.strip(), f.corrected.strip()
        if not heard or not new or heard == new or len(heard.split()) > MAX_HEARD_WORDS:
            continue
        spans = _occurrences(text, heard)
        if len(spans) != 1:
            log.info("Cleanup: skipped '%s' (found %d times)", heard, len(spans))
            continue
        s, e = spans[0]
        if any(s < e2 and s2 < e for s2, e2, *_ in edits):
            continue
        edits.append((s, e, heard, new, f.reason.strip()))

    out, corrections, pos, length = [], [], 0, 0
    for s, e, heard, new, reason in sorted(edits):
        out.append(text[pos:s]); length += s - pos
        hs, he, cs, ce = _changed_part(heard, new)
        corrections.append(Correction(heard[hs:he], new[cs:ce], reason, length + cs, length + ce))
        out.append(new); length += len(new)
        pos = e
    out.append(text[pos:])
    return "".join(out), corrections
