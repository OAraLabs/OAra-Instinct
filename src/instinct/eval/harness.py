"""The eval harness: scores any backend on a held-out slice.

Every backend runs through the same :class:`~..engine.Engine` the daemon
adapter will use, so latency is measured by the engine, not self-reported,
and an id outside the table can't score.

What it reports, per backend, and always split three ways: all rows, rows
where some candidate was right (``has_correct``), and rows where **none**
was (``none_correct``):

- accuracy on answered rows, the abstain rate, right and wrong answers;
- decision accuracy: right answers plus abstains on none-correct rows,
  over every row;
- abstain correctness: precision (abstains that fell on none-correct rows)
  and recall (none-correct rows that were abstained on);
- calibration on answered rows: a 10-bin reliability table and ECE;
- per-call latency: p50, p95, p99, max.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ..backend import Backend
from ..calibration import ece, reliability
from ..corpus.export import Prior, Row
from ..engine import Engine
from ..rules import TOOL_PREFIX
from ..types import ABSTAIN, CallFact, Decision, DecisionPoint, DecisionRequest, Option


@dataclass(frozen=True, slots=True)
class Item:
    row_id: str
    request: DecisionRequest
    #: Option ids that were right. Empty when none was.
    correct: frozenset[str]
    none_correct: bool
    #: One label for training: the first correct option, or ``abstain``.
    label: str


@dataclass(frozen=True, slots=True)
class Scored:
    row_id: str
    none_correct: bool
    choice: str
    confidence: float | None
    calibrated: bool
    #: None when the backend abstained.
    right: bool | None
    latency_ms: float
    reason: str = ""


@dataclass
class ScoreResult:
    scored: list[Scored]
    models: list[dict[str, str]]
    consulted: list[tuple[Decision, ...]] = field(default_factory=list)


def catalog_options(catalog: Sequence[dict[str, str]]) -> tuple[Option, ...]:
    return tuple(Option(TOOL_PREFIX + c["id"], c.get("description", "")) for c in catalog)


def _table_id(options: tuple[Option, ...]) -> str:
    blob = json.dumps([[o.id, o.description] for o in options])
    return "catalog:" + hashlib.sha256(blob.encode()).hexdigest()[:12]


def _history(prior: Sequence[Prior]) -> tuple[str, ...]:
    return tuple(
        f"{p['tool']}:{'ok' if p['ok'] is True else 'err' if p['ok'] is False else 'unknown'}"
        for p in prior
    )


def _calls(prior: Sequence[Prior], facts: bool) -> tuple[CallFact, ...]:
    """Earlier calls as typed facts. ``facts=False`` keeps only tool and ok/err,
    which is what WP-3.3 had, for the with/without comparison."""
    return tuple(
        CallFact(
            tool=p["tool"],
            ok=p["ok"],
            exit_nonzero=p.get("exit_nonzero") if facts else None,
            result_chars=p.get("result_chars") if facts else None,
            truncated=p.get("truncated") if facts else None,
        )
        for p in prior
    )


def items_from_rows(
    rows: Sequence[Row], catalog: Sequence[dict[str, str]], split: str, *, facts: bool = True
) -> list[Item]:
    """The labeled rows of one split, as requests against one fixed table."""
    options = catalog_options(catalog)
    table_id = _table_id(options)
    ids = {o.id for o in options}
    items = []
    for row in rows:
        if row["split"] != split or not row["labeled"]:
            continue
        ordered = [TOOL_PREFIX + t for t in row["correct"] if TOOL_PREFIX + t in ids]
        none_correct = row["none_correct"] or not ordered
        request = DecisionRequest(
            point=DecisionPoint.TOOL_CHOICE,
            table_id=table_id,
            options=options,
            goal=row["goal"],
            history=_history(row["prior"]),
            calls=_calls(row["prior"], facts),
            facts={
                "round": row["round"],
                "surface": row["surface"],
                "trigger": row["trigger"],
                "model": row["model"],
                "goal_empty": not row["goal"],
            },
        )
        items.append(
            Item(
                row_id=row["id"],
                request=request,
                correct=frozenset(ordered),
                none_correct=none_correct,
                label=ABSTAIN if none_correct else ordered[0],
            )
        )
    return items


def score(backends: Sequence[Backend], items: Sequence[Item]) -> ScoreResult:
    """Run every item through an engine over ``backends``, in order."""
    engine = Engine(backends)
    scored: list[Scored] = []
    consulted: list[tuple[Decision, ...]] = []
    for item in items:
        outcome = engine.decide(item.request)
        decision = outcome.decision
        scored.append(
            Scored(
                row_id=item.row_id,
                none_correct=item.none_correct,
                choice=decision.choice,
                confidence=decision.confidence,
                calibrated=decision.calibrated,
                right=None if decision.abstain else decision.choice in item.correct,
                latency_ms=outcome.latency_ms,
                reason=decision.reason,
            )
        )
        consulted.append(outcome.consulted)
    return ScoreResult(scored, [b.model.to_dict() for b in backends], consulted)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(q * len(ordered)))
    return ordered[rank - 1]


def _subset(scored: Sequence[Scored]) -> dict[str, Any]:
    n = len(scored)
    answered = [s for s in scored if s.right is not None]
    right = sum(1 for s in answered if s.right)
    right_abstains = sum(1 for s in scored if s.right is None and s.none_correct)
    return {
        "n": n,
        "answered": len(answered),
        "abstained": n - len(answered),
        "abstain_rate": (n - len(answered)) / n if n else None,
        "right": right,
        "wrong": len(answered) - right,
        "accuracy_answered": right / len(answered) if answered else None,
        "decision_accuracy": (right + right_abstains) / n if n else None,
    }


#: Abstain reasons that mean the backend failed, not that it decided to abstain.
ERROR_REASONS = frozenset({"backend_error", "invalid_answer", "invalid_choice"})


def summarize(scored: Sequence[Scored]) -> dict[str, Any]:
    abstains = [s for s in scored if s.right is None]
    none_rows = [s for s in scored if s.none_correct]
    answered = [s for s in scored if s.right is not None]
    pairs = [(s.confidence, bool(s.right)) for s in answered if s.confidence is not None]
    latencies = [s.latency_ms for s in scored]
    return {
        "all": _subset(scored),
        "has_correct": _subset([s for s in scored if not s.none_correct]),
        "none_correct": _subset(none_rows),
        "errors": sum(1 for s in scored if s.reason in ERROR_REASONS),
        "abstain": {
            "reasons": dict(Counter(s.reason for s in abstains).most_common()),
            "precision": (
                sum(1 for s in abstains if s.none_correct) / len(abstains) if abstains else None
            ),
            "recall": (
                sum(1 for s in none_rows if s.right is None) / len(none_rows) if none_rows else None
            ),
        },
        "calibration": {
            "n": len(pairs),
            "calibrated": bool(answered) and all(s.calibrated for s in answered),
            "ece": ece(pairs),
            "bins": [asdict(b) for b in reliability(pairs)],
        },
        "latency_ms": {
            "n": len(latencies),
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
            "max": max(latencies) if latencies else None,
        },
    }


def shadow_breakdown(result: ScoreResult, items: Sequence[Item]) -> dict[str, Any]:
    """In a two-backend cascade: what the second one did, in shadow and served."""
    answered = abstained = 0
    rules_right = shadow_answered = shadow_right = agree = 0
    served_answered = served_right = 0
    for item, consulted in zip(items, result.consulted, strict=True):
        first, second = consulted[0], consulted[1]
        if not first.abstain:
            answered += 1
            rules_right += first.choice in item.correct
            if not second.abstain:
                shadow_answered += 1
                shadow_right += second.choice in item.correct
                agree += second.choice == first.choice
        else:
            abstained += 1
            if not second.abstain:
                served_answered += 1
                served_right += second.choice in item.correct
    return {
        "rules_answered": answered,
        "rules_right": rules_right,
        "classifier_in_shadow_answered": shadow_answered,
        "classifier_in_shadow_right": shadow_right,
        "classifier_in_shadow_agreed_with_rules": agree,
        "rules_abstained": abstained,
        "classifier_served_answered": served_answered,
        "classifier_served_right": served_right,
    }
