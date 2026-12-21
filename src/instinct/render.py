"""How backends put an earlier call's facts into words. One place, so they agree."""

from __future__ import annotations

from .types import CallFact

#: (upper bound, word) for result sizes. Backends that render facts hash this.
SIZE_WORDS: tuple[tuple[int, str], ...] = (
    (1, "empty"),
    (200, "short"),
    (2_000, "medium"),
    (20_000, "long"),
)


def size_word(chars: int) -> str:
    """Result size as a word: text models read words better than digits."""
    for bound, word in SIZE_WORDS:
        if chars < bound:
            return word
    return "huge"


def call_text(call: CallFact) -> str:
    """``bash err exit!=0 long result truncated``: facts only, never result text."""
    parts = [call.tool, "ok" if call.ok else "err" if call.ok is False else "unknown"]
    if call.exit_nonzero is not None:
        parts.append("exit!=0" if call.exit_nonzero else "exit=0")
    if call.result_chars is not None:
        parts.append(f"{size_word(call.result_chars)} result")
    if call.truncated:
        parts.append("truncated")
    return " ".join(parts)
