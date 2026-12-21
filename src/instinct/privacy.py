"""Default PII and sensitive-domain filter for corpus rows before external scoring.

When optional hosted-API evaluation is explicitly enabled, this filter runs ON
by default:

- **drop** any row carrying sensitive personal, HR, or compensation details
  (titled personal names, professional degrees, compensation figures, HR terms,
  plus any optional site-specific terms loaded from ``data/privacy_terms.txt``);
- **redact** any email address or phone number left in rows that stay.

A row is dropped when its text contains a strong sensitive term (e.g. titled
names, degrees, compensation figures, HR/compensation terms, or a strong
site-specific term). Ambiguous words that also have ordinary engineering
meanings ("candidate", "client", "interview", "offer", "shortlist", plus any
weak site-specific terms) drop a row only in combination: two of them, or one
next to an email, phone number, or compensation figure.

Optional site-specific terms live in the gitignored ``data/privacy_terms.txt``
file (sections ``[strong]`` and ``[weak]``; plain terms match as whole words,
lines prefixed with ``re:`` are compiled as case-insensitive regex fragments).

It errs toward dropping. The result carries reason codes, never text, so
callers can count without printing. Screen every field that holds user text
before a row leaves the machine.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar, cast

FILTER_VERSION: Final = "pii-filter/1"
DEFAULT_TERMS_PATH: Final = Path("data/privacy_terms.txt")
R = TypeVar("R", bound=Mapping[str, Any])

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
PHONE = re.compile(
    r"(?<![\w.])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?![\w.])"
)
COMP_FIGURE = re.compile(
    r"\$\s?\d{2,3}(?:,\d{3})+(?:\.\d+)?"  # $350,000
    r"|\$\s?\d{2,3}(?:\.\d)?\s?[kK]\b"  # $325k
    r"|\b\d{2,3}\s?[kK]\s+(?:base|salary|guarantee|sign[- ]on)\b",
    re.IGNORECASE,
)
TITLED_NAME = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Mx)\.?\s+[A-Z][a-z]+")
DEGREE = re.compile(r"\b(?:M\.D\.|D\.O\.|Ph\.D\.|J\.D\.)|,\s*(?:MD|DO|PhD|JD)\b")
STRONG = re.compile(
    r"\b(?:salary|salaries|compensation|sign[- ]on bonus|signing bonus|"
    r"stipend|offer letter|hiring manager)\b",
    re.IGNORECASE,
)
WEAK = re.compile(
    r"\b(?:candidates?|clients?|interview(?:s|ed|ing)?|offer|shortlist)\b",
    re.IGNORECASE,
)

_TERMS_CACHE: dict[
    tuple[Path, int, int],
    tuple[re.Pattern[str] | None, re.Pattern[str] | None],
] = {}


def _compile_section(entries: Sequence[str]) -> re.Pattern[str] | None:
    fragments: list[str] = []
    for entry in entries:
        if entry.startswith("re:"):
            frag = entry[3:].strip()
            if frag:
                fragments.append(f"(?:{frag})")
        else:
            fragments.append(rf"\b{re.escape(entry)}\b")
    if not fragments:
        return None
    return re.compile("|".join(fragments), re.IGNORECASE)


def load_extra_terms(
    terms_path: Path | None = None,
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Load optional site-specific ``[strong]`` and ``[weak]`` patterns.

    Returns ``(None, None)`` when the file does not exist.
    """
    path = DEFAULT_TERMS_PATH if terms_path is None else terms_path
    if not path.is_file():
        return None, None
    resolved = path.resolve()
    stat = resolved.stat()
    key = (resolved, stat.st_mtime_ns, stat.st_size)
    cached = _TERMS_CACHE.get(key)
    if cached is not None:
        return cached

    strong_entries: list[str] = []
    weak_entries: list[str] = []
    section = "strong"
    for raw in resolved.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        low = line.lower()
        if low == "[strong]":
            section = "strong"
            continue
        if low == "[weak]":
            section = "weak"
            continue
        if section == "weak":
            weak_entries.append(line)
        else:
            strong_entries.append(line)

    compiled = (_compile_section(strong_entries), _compile_section(weak_entries))
    _TERMS_CACHE[key] = compiled
    return compiled


@dataclass(frozen=True, slots=True)
class Screened:
    keep: bool
    #: The text to send (emails and phones redacted). Empty when dropped.
    text: str
    #: Why: short codes only, never the text.
    reasons: frozenset[str]


def screen(text: str, *, terms_path: Path | None = None) -> Screened:
    extra_strong, extra_weak = load_extra_terms(terms_path)
    reasons: set[str] = set()
    if STRONG.search(text) or (extra_strong is not None and extra_strong.search(text)):
        reasons.add("sensitive_term")
    if TITLED_NAME.search(text):
        reasons.add("titled_name")
    if DEGREE.search(text):
        reasons.add("degree")
    if COMP_FIGURE.search(text):
        reasons.add("comp_figure")
    weak = {m.group(0).lower().rstrip("s") for m in WEAK.finditer(text)}
    if extra_weak is not None:
        weak.update(m.group(0).lower().rstrip("s") for m in extra_weak.finditer(text))
    contact = bool(EMAIL.search(text) or PHONE.search(text))
    if len(weak) >= 2 or (weak and (contact or "comp_figure" in reasons)):
        reasons.add("sensitive_context")
    if reasons:
        return Screened(False, "", frozenset(reasons))
    redacted = PHONE.sub("[phone]", EMAIL.sub("[email]", text))
    return Screened(True, redacted, frozenset({"redacted"} if redacted != text else set()))


def filter_rows(
    rows: Sequence[R],
    *,
    terms_path: Path | None = None,
) -> tuple[list[R], dict[str, Any]]:
    """The rows whose goal the filter keeps, goals redacted, and counts by split.

    New dicts for the rows it keeps; the input rows are never changed. The
    stats are counts only, never text.
    """
    kept: list[R] = []
    dropped: Counter[str] = Counter()
    redacted: Counter[str] = Counter()
    for row in rows:
        screened = screen(str(row.get("goal") or ""), terms_path=terms_path)
        if not screened.keep:
            dropped[str(row.get("split"))] += 1
            continue
        if "redacted" in screened.reasons:
            redacted[str(row.get("split"))] += 1
            row = cast(R, {**row, "goal": screened.text})
        kept.append(row)
    return kept, {"dropped": dict(dropped), "redacted": dict(redacted), "filter": FILTER_VERSION}
