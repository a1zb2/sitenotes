"""Turn a normalized deadline phrase into real dates, in plain Python.

The LLM never does date arithmetic (it got "मंडे" wrong). It only translates what the
supervisor said into one of the small set of forms below; this module does the maths
against the recording date.

    resolve("next monday", date(2026, 11, 26))  -> ("2026-11-30", None)
    resolve("next week",   date(2026, 11, 26))  -> (None, ["2026-11-30", "2026-12-06"])

Supported forms (case-insensitive):
    "+N days" / "-N days"    aaj = +0, kal = +1 (future) or -1 (past), parso = +2, narso = +3
    "+N..+M days"            a span, e.g. "2-3 din mein" = "+2..+3 days"
    "next <weekday>"         the first such weekday AFTER the recording date ("Monday tak", "मंडे को")
    "<weekday> next week"    that weekday in the following Mon-Sun week ("agle hafte Friday")
    "day N"                  next date with that day of the month ("5 tarikh tak")
    "<month> N"              a calendar date ("dec 5"), this year or next if already past
    "this week" | "next week" | "this month" | "next month"   ranges
Anything else resolves to nothing, and the UI just shows the supervisor's own words.
"""
from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = {m.lower(): i for i, m in enumerate(calendar.month_abbr) if m}
ALIASES = {"today": "+0 days", "tomorrow": "+1 days", "yesterday": "-1 days",
           "day after tomorrow": "+2 days"}
_WD = "|".join(WEEKDAYS)


def _iso(d: date) -> str:
    return d.isoformat()


def _month_end(d: date) -> date:
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def resolve(normalized: str | None, rec: date) -> tuple[str | None, list[str] | None]:
    """Returns (resolved_date, resolved_range); at most one is set."""
    if not normalized:
        return None, None
    n = re.sub(r"\s+", " ", normalized.strip().lower())
    n = ALIASES.get(n, n)

    if m := re.fullmatch(r"([+-]?\d{1,3}) days?", n):
        return _iso(rec + timedelta(days=int(m.group(1)))), None

    if m := re.fullmatch(r"\+?(\d{1,3}) ?\.\. ?\+?(\d{1,3}) days?", n):
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return None, [_iso(rec + timedelta(days=a)), _iso(rec + timedelta(days=b))]

    if m := re.fullmatch(rf"(?:next |this |coming )?({_WD})", n):
        ahead = (WEEKDAYS.index(m.group(1)) - rec.weekday()) % 7 or 7   # strictly after
        return _iso(rec + timedelta(days=ahead)), None

    if m := re.fullmatch(rf"({_WD}) next week", n):
        next_monday = rec - timedelta(days=rec.weekday()) + timedelta(days=7)
        return _iso(next_monday + timedelta(days=WEEKDAYS.index(m.group(1)))), None

    if m := re.fullmatch(r"day (\d{1,2})", n):
        day, y, mo = int(m.group(1)), rec.year, rec.month
        for _ in range(3):                         # this month, else the next one that has that day
            try:
                d = date(y, mo, day)
                if d >= rec:
                    return _iso(d), None
            except ValueError:
                pass
            y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
        return None, None

    if m := re.fullmatch(r"([a-z]{3})[a-z]* (\d{1,2})", n):
        if m.group(1) in MONTHS:
            try:
                d = date(rec.year, MONTHS[m.group(1)], int(m.group(2)))
            except ValueError:
                return None, None
            if d < rec:
                d = d.replace(year=rec.year + 1)
            return _iso(d), None

    if n == "this week":
        return None, [_iso(rec), _iso(rec + timedelta(days=6 - rec.weekday()))]
    if n == "next week":
        start = rec - timedelta(days=rec.weekday()) + timedelta(days=7)
        return None, [_iso(start), _iso(start + timedelta(days=6))]
    if n == "this month":
        return None, [_iso(rec), _iso(_month_end(rec))]
    if n == "next month":
        first = _month_end(rec) + timedelta(days=1)
        return None, [_iso(first), _iso(_month_end(first))]

    return None, None
