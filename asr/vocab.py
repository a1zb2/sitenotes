"""Site vocabulary: a spelling hint for transcription, and context for the cleanup step.

Add project-specific words via EXTRA_VOCABULARY in .env instead of editing these lists.
"""
from config import settings

SITE_VOCABULARY = [
    "POP", "false ceiling", "gypsum", "plywood", "laminate", "veneer", "tiling", "grouting",
    "shuttering", "putty", "primer", "modular kitchen", "wardrobe", "electrical conduit",
    "plumbing", "waterproofing", "site", "contractor", "carpenter", "mistri",
    "railing", "shade", "grill", "skirting", "hinges", "handle", "sanitary", "fitting", "switchboard",
]

# Deadlines are spoken as weekdays ("Monday tak", "सोमवार को"); Whisper mishears them
# easily ("मंडे" -> "पंडे"), so both forms go into the hint.
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
WEEKDAYS_HI = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]


def vocabulary() -> list[str]:
    seen, out = set(), []
    for term in SITE_VOCABULARY + WEEKDAYS_EN + WEEKDAYS_HI + settings.extra_vocabulary:
        if term.lower() not in seen:
            seen.add(term.lower())
            out.append(term)
    return out
