"""Site vocabulary used as a spelling hint for transcription (and context for extraction).

Add project-specific words via EXTRA_VOCABULARY in .env instead of editing this list.
"""
from config import settings

SITE_VOCABULARY = [
    "POP", "false ceiling", "gypsum", "plywood", "laminate", "veneer", "tiling", "grouting",
    "shuttering", "putty", "primer", "modular kitchen", "wardrobe", "electrical conduit",
    "plumbing", "waterproofing", "site", "contractor", "carpenter", "mistri",
]


def vocabulary() -> list[str]:
    seen, out = set(), []
    for term in SITE_VOCABULARY + settings.extra_vocabulary:
        if term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out
