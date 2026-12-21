"""The deterministic rules backend: answers first, abstains when unsure.

Rules are ordered; the first one that answers decides, and when none does
the backend abstains with ``rules.no_match``. A rule never guesses: an
abstain that says "nothing matched" is a usable signal, a lowest-scoring
pick dressed as a decision is not (``computer/chooser.py``).

Two rules ship:

- :class:`NamedOption`: the goal names exactly one option, as a whole word
  (``read_file`` also matches "read file"; a ``tool:<name>`` id, the
  ``tool_choice`` spelling, is matched by its name). High precision by design.
- :class:`DescriptionOverlap`: a port of Prometheus's ``RuleChooser``
  scoring, kept faithful so the baseline measures what open code's own
  chooser would do.

The confidences rules declare are declared, not measured. The eval harness
measures them; nothing may threshold them until a calibrator has.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any, Protocol

from ._name import PACKAGE, VERSION
from .types import Answer, DecisionPoint, DecisionRequest, ModelId


class Rule(Protocol):
    name: str

    def spec(self) -> dict[str, Any]:
        """Everything that changes what the rule answers. Feeds the version."""
        ...

    def apply(self, request: DecisionRequest) -> Answer | None:
        """An answer, or None to pass to the next rule."""
        ...


#: hooks/1.0 section 6.3 spells tool_choice options ``tool:<name>``.
TOOL_PREFIX = "tool:"


def _mention_pattern(option_id: str) -> re.Pattern[str]:
    name = option_id.removeprefix(TOOL_PREFIX)
    variants = {name, name.replace("_", " ")}
    alternatives = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<![A-Za-z0-9_])(?:{alternatives})(?![A-Za-z0-9_])", re.IGNORECASE)


class NamedOption:
    """The goal names exactly one option id. Two or more is ambiguous: pass."""

    name = "named"

    def __init__(self, confidence: float = 1.0) -> None:
        self._confidence = confidence

    def spec(self) -> dict[str, Any]:
        return {"confidence": self._confidence, "strip": TOOL_PREFIX}

    def apply(self, request: DecisionRequest) -> Answer | None:
        named = [o.id for o in request.options if _mention_pattern(o.id).search(request.goal)]
        if len(named) != 1:
            return None
        return Answer(named[0], self._confidence, "rules.named")


class DescriptionOverlap:
    """Prometheus's ``RuleChooser`` scoring, ported unchanged.

    Score = explicit preferences (10, 9, ... in the order given, matched as
    substrings of the description) + one point per distinct goal word longer
    than two characters that appears in the description (also a substring
    test). Best score wins; ties go to the first option in table order;
    a best score of zero passes. Confidence = min(1, score / 10).
    """

    name = "overlap"

    def __init__(self, prefer: Sequence[str] = ()) -> None:
        self._prefer = tuple(p.lower() for p in prefer)

    def spec(self) -> dict[str, Any]:
        return {"prefer": list(self._prefer)}

    def apply(self, request: DecisionRequest) -> Answer | None:
        goal_words = {w for w in request.goal.lower().split() if len(w) > 2}
        best_id, best_score = None, 0.0
        for option in request.options:
            score = self._score(option.description, goal_words)
            if score > best_score:
                best_id, best_score = option.id, score
        if best_id is None:
            return None
        return Answer(best_id, min(1.0, best_score / 10.0), "rules.overlap")

    def _score(self, description: str, goal_words: set[str]) -> float:
        text = description.lower()
        score = 0.0
        for i, token in enumerate(self._prefer):
            if token in text:
                score += 10.0 - i
        score += sum(1.0 for w in goal_words if w in text)
        return score


class RulesBackend:
    def __init__(
        self,
        rules: Sequence[Rule],
        *,
        points: frozenset[DecisionPoint] = frozenset(DecisionPoint),
    ) -> None:
        self._rules = tuple(rules)
        self.points = points
        spec = [{"rule": r.name, **r.spec()} for r in self._rules]
        digest = hashlib.sha256(
            json.dumps({"rules": spec, "points": sorted(points)}, sort_keys=True).encode()
        ).hexdigest()[:12]
        self._model = ModelId(f"{PACKAGE}.rules", f"{VERSION}+{digest}")

    @property
    def model(self) -> ModelId:
        return self._model

    def answer(self, request: DecisionRequest) -> Answer:
        if not request.options:
            return Answer.abstain("rules.empty_table")
        for rule in self._rules:
            answer = rule.apply(request)
            if answer is not None:
                return answer
        return Answer.abstain("rules.no_match")
