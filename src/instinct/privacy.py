"""Default PII and sensitive-domain filter for corpus rows before external scoring.

When optional hosted-API evaluation is explicitly enabled, this filter runs ON
by default:

- **drop** any row carrying sensitive personal, HR, or compensation details
  (titled personal names, professional degrees, compensation figures, HR terms,
  plus site-specific terms loaded from ``data/privacy_terms.txt``);
- **redact** any email address or phone number left in rows that stay.

Path resolution is independent of the current working directory:
1. explicit ``terms_path`` argument, if provided;
2. the ``<PACKAGE>_PRIVACY_TERMS`` environment variable, if set and non-empty;
3. ``<repo_root>/data/privacy_terms.txt`` relative to the package checkout.

**Fail-closed for off-machine sends.** Any path that sends rows or goals off
the machine must pass ``require_terms=True`` (or call
:func:`require_site_terms`), which raises :class:`PrivacyTermsMissing` if the
site terms file does not exist. Local-only scoring may run with
``require_terms=False``, and metadata always records ``site_terms_loaded`` and
``site_terms_sha256`` (never the file's contents).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TypeVar, cast

from ._name import PACKAGE

FILTER_VERSION: Final = "pii-filter/1"
TERMS_ENV: Final[str] = f"{PACKAGE.upper()}_PRIVACY_TERMS"
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[2]
DEFAULT_TERMS_PATH: Final[Path] = _REPO_ROOT / "data" / "privacy_terms.txt"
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


class PrivacyTermsMissing(FileNotFoundError):
    """Required site-specific privacy terms file is missing for an off-machine send."""


class PrivacyTermsInvalid(ValueError):
    """Site-specific privacy terms file is malformed, unreadable, or has no patterns."""


@dataclass(frozen=True, slots=True)
class LoadedTerms:
    """Compiled optional site-specific terms and content-free provenance."""

    strong: re.Pattern[str] | None
    weak: re.Pattern[str] | None
    loaded: bool
    sha256: str | None


_EMPTY_TERMS: Final = LoadedTerms(strong=None, weak=None, loaded=False, sha256=None)
_TERMS_CACHE: dict[tuple[Path, int, int], LoadedTerms] = {}


def resolve_terms_path(terms_path: Path | str | None = None) -> Path:
    """Resolve the site privacy terms file without relying on the working directory."""
    if terms_path is not None:
        return Path(terms_path).expanduser()
    env_val = os.environ.get(TERMS_ENV, "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return DEFAULT_TERMS_PATH


def _compile_section(entries: Sequence[str]) -> re.Pattern[str] | None:
    fragments: list[str] = []
    for entry in entries:
        if entry.startswith("re:"):
            frag = entry[3:].strip()
            if frag:
                try:
                    re.compile(frag, re.IGNORECASE)
                except re.error:
                    raise PrivacyTermsInvalid("invalid regex in site privacy terms file") from None
                fragments.append(f"(?:{frag})")
        else:
            fragments.append(rf"\b{re.escape(entry)}\b")
    if not fragments:
        return None
    try:
        return re.compile("|".join(fragments), re.IGNORECASE)
    except re.error:
        raise PrivacyTermsInvalid("invalid regex in site privacy terms file") from None


def _missing_error(path: Path) -> PrivacyTermsMissing:
    return PrivacyTermsMissing(
        f"site privacy terms file not found at {path}; "
        f"set {TERMS_ENV} or create data/privacy_terms.txt before sending data off-machine"
    )


def load_site_terms(
    terms_path: Path | str | None = None,
    *,
    required: bool = False,
) -> LoadedTerms:
    """Load site-specific ``[strong]`` and ``[weak]`` patterns plus file SHA-256.

    When ``required=True`` and the resolved file does not exist, raises
    :class:`PrivacyTermsMissing`. Malformed regexes, non-UTF-8 bytes,
    unrecognized section headers, or (under ``required=True``) files with
    zero compiled patterns raise :class:`PrivacyTermsInvalid` without ever
    exposing the file's contents.
    """
    path = resolve_terms_path(terms_path)
    try:
        if not path.is_file():
            if required:
                raise _missing_error(path)
            return _EMPTY_TERMS
        resolved = path.resolve()
        stat = resolved.stat()
    except (FileNotFoundError, IsADirectoryError):
        if required:
            raise _missing_error(path) from None
        return _EMPTY_TERMS

    key = (resolved, stat.st_mtime_ns, stat.st_size)
    cached = _TERMS_CACHE.get(key)
    if cached is not None:
        if required and cached.strong is None and cached.weak is None:
            raise PrivacyTermsInvalid(f"site privacy terms file at {path} contains no patterns")
        return cached

    try:
        raw_bytes = resolved.read_bytes()
    except (FileNotFoundError, IsADirectoryError):
        if required:
            raise _missing_error(path) from None
        return _EMPTY_TERMS

    digest = hashlib.sha256(raw_bytes).hexdigest()
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raise PrivacyTermsInvalid("site privacy terms file is not valid UTF-8") from None

    strong_entries: list[str] = []
    weak_entries: list[str] = []
    section = "strong"
    for raw in decoded.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            low = line.lower()
            if low == "[strong]":
                section = "strong"
                continue
            if low == "[weak]":
                section = "weak"
                continue
            raise PrivacyTermsInvalid("unrecognized section header in site privacy terms file")
        if section == "weak":
            weak_entries.append(line)
        else:
            strong_entries.append(line)

    strong_pat = _compile_section(strong_entries)
    weak_pat = _compile_section(weak_entries)
    has_patterns = strong_pat is not None or weak_pat is not None
    compiled = LoadedTerms(
        strong=strong_pat,
        weak=weak_pat,
        loaded=has_patterns,
        sha256=digest,
    )
    _TERMS_CACHE[key] = compiled
    if required and not has_patterns:
        raise PrivacyTermsInvalid(f"site privacy terms file at {path} contains no patterns")
    return compiled


def load_extra_terms(
    terms_path: Path | None = None,
    *,
    required: bool = False,
) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """Compatibility helper returning ``(strong_pattern, weak_pattern)``."""
    terms = load_site_terms(terms_path, required=required)
    return terms.strong, terms.weak


def require_site_terms(terms_path: Path | None = None) -> dict[str, Any]:
    """Require the site privacy terms file and return content-free metadata."""
    terms = load_site_terms(terms_path, required=True)
    return {
        "site_terms_loaded": terms.loaded,
        "site_terms_sha256": terms.sha256,
    }


def site_terms_metadata(terms_path: Path | None = None) -> dict[str, Any]:
    """Return content-free site-terms provenance without failing if absent."""
    terms = load_site_terms(terms_path, required=False)
    return {
        "site_terms_loaded": terms.loaded,
        "site_terms_sha256": terms.sha256,
    }


@dataclass(frozen=True, slots=True)
class Screened:
    keep: bool
    #: The text to send (emails and phones redacted). Empty when dropped.
    text: str
    #: Why: short codes only, never the text.
    reasons: frozenset[str]


def _screen_with_terms(text: str, terms: LoadedTerms) -> Screened:
    reasons: set[str] = set()
    if STRONG.search(text) or (terms.strong is not None and terms.strong.search(text)):
        reasons.add("sensitive_term")
    if TITLED_NAME.search(text):
        reasons.add("titled_name")
    if DEGREE.search(text):
        reasons.add("degree")
    if COMP_FIGURE.search(text):
        reasons.add("comp_figure")
    weak = {m.group(0).lower().rstrip("s") for m in WEAK.finditer(text)}
    if terms.weak is not None:
        weak.update(m.group(0).lower().rstrip("s") for m in terms.weak.finditer(text))
    contact = bool(EMAIL.search(text) or PHONE.search(text))
    if len(weak) >= 2 or (weak and (contact or "comp_figure" in reasons)):
        reasons.add("sensitive_context")
    if reasons:
        return Screened(False, "", frozenset(reasons))
    redacted = PHONE.sub("[phone]", EMAIL.sub("[email]", text))
    return Screened(True, redacted, frozenset({"redacted"} if redacted != text else set()))


def screen(
    text: str,
    *,
    terms_path: Path | None = None,
    require_terms: bool = False,
) -> Screened:
    terms = load_site_terms(terms_path, required=require_terms)
    return _screen_with_terms(text, terms)


def filter_rows(
    rows: Sequence[R],
    *,
    terms_path: Path | None = None,
    require_terms: bool = False,
) -> tuple[list[R], dict[str, Any]]:
    """The rows whose goal the filter keeps, goals redacted, and counts by split.

    New dicts for the rows it keeps; the input rows are never changed. The
    stats are counts and site-terms provenance only, never text.
    """
    terms = load_site_terms(terms_path, required=require_terms)
    kept: list[R] = []
    dropped: Counter[str] = Counter()
    redacted: Counter[str] = Counter()
    for row in rows:
        screened = _screen_with_terms(str(row.get("goal") or ""), terms)
        if not screened.keep:
            dropped[str(row.get("split"))] += 1
            continue
        if "redacted" in screened.reasons:
            redacted[str(row.get("split"))] += 1
            row = cast(R, {**row, "goal": screened.text})
        kept.append(row)
    return kept, {
        "dropped": dict(dropped),
        "redacted": dict(redacted),
        "filter": FILTER_VERSION,
        "site_terms_loaded": terms.loaded,
        "site_terms_sha256": terms.sha256,
    }
