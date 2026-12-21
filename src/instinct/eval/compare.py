"""WP-3.4b: every registered candidate, on the same rows, in one report.

    uv run --extra embed --extra laya python -m <package>.eval.compare \\
        --candidates majority,rules,knn,laya,jev,stub

Protocol, fixed before any Jev number was seen:

- **Rows.** The corpus bundle after the privacy filter (``pii-filter/1``:
  sensitive rows dropped, emails and phones redacted), for every candidate
  alike. ``train`` fits, ``tune`` (the time-ordered ``val`` split, before
  ``test``) shapes criteria, fits calibration and picks thresholds, and
  ``test`` is scored once. Nothing is fitted or tuned on test.
- **Calibration.** Isotonic on tune's answered rows, or Platt when either
  outcome has fewer than 20. The threshold maximises right minus wrong on
  tune, ties high (``calibration.choose_threshold``).
- **On test,** per candidate:
  - the raw scores, then calibrated, then calibrated plus the threshold;
  - accuracy against coverage at fixed calibrated thresholds;
  - the cascade the Engine runs: the rules first, then the thresholded
    candidate, abstaining below the threshold.
- **Done-signal.** A candidate that scores "can it reply now?" is ranked
  against the none-correct label on test, next to the structure+facts
  logistic probe fitted on the same train rows.

A candidate's results are written to ``<out>/candidates/<name>.json`` with a
digest of the rows it was scored on. The report gathers every candidate file
with the current digest, so candidates scored in separate runs share one
report, and one scored on other rows is left out and named. Aggregates only:
no row, goal or response is written or printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .._name import PACKAGE, VERSION
from ..backend import Backend
from ..calibration import (
    Calibrated,
    IsotonicCalibrator,
    Thresholded,
    choose_threshold,
    ece,
    fit_calibrator,
)
from ..candidates import Candidate, Context, load, sends_off_machine
from ..corpus.export import read_bundle
from ..privacy import filter_rows
from ..rules import TOOL_PREFIX, NamedOption, RulesBackend
from ..types import Answer, DecisionRequest, ModelId
from .harness import Item, Scored, items_from_rows, percentile, score, shadow_breakdown, summarize

THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.95)
#: A tool is flagged when a candidate gets at most this share of its tune rows.
NEAR_ZERO = 0.05


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


# -- metrics ------------------------------------------------------------------------------------


def _pairs(scored: Sequence[Scored]) -> list[tuple[float, bool]]:
    return [
        (s.confidence, bool(s.right))
        for s in scored
        if s.right is not None and s.confidence is not None
    ]


def per_tool(items: Sequence[Item], scored: Sequence[Scored]) -> dict[str, dict[str, int]]:
    """Per first-correct tool, over rows with a correct tool: rows and right answers."""
    tools: dict[str, dict[str, int]] = {}
    for item, s in zip(items, scored, strict=True):
        if item.none_correct:
            continue
        entry = tools.setdefault(item.label.removeprefix(TOOL_PREFIX), {"n": 0, "right": 0})
        entry["n"] += 1
        entry["right"] += bool(s.right)
    return dict(sorted(tools.items(), key=lambda kv: (-kv[1]["n"], kv[0])))


def top1_and_macro(
    items: Sequence[Item], scored: Sequence[Scored]
) -> tuple[float | None, float | None]:
    """On rows with a correct tool, an abstain counting as a miss: overall and per-tool mean."""
    tools = per_tool(items, scored)
    n = sum(t["n"] for t in tools.values())
    if not n:
        return None, None
    top1 = sum(t["right"] for t in tools.values()) / n
    macro = sum(t["right"] / t["n"] for t in tools.values()) / len(tools)
    return top1, macro


def coverage_curve(
    scored: Sequence[Scored], thresholds: Sequence[float] = THRESHOLDS
) -> dict[str, dict[str, Any]]:
    """Answer only at or above each threshold: the share of rows answered, and accuracy."""
    n = len(scored)
    curve = {}
    for t in thresholds:
        answered = [
            s
            for s in scored
            if s.right is not None and s.confidence is not None and s.confidence >= t
        ]
        right = sum(1 for s in answered if s.right)
        curve[str(t)] = {
            "answered": len(answered),
            "coverage": len(answered) / n if n else None,
            "accuracy": right / len(answered) if answered else None,
        }
    return curve


def accuracy_at_coverage(
    rows: Sequence[tuple[str, float, bool]], *, n: int, coverage: float
) -> float | None:
    """Answer only the ``coverage * n`` most confident rows: their accuracy.

    ``rows`` are the answered ones, as (row id, calibrated confidence, right).
    None when there aren't that many answers to take.
    """
    k = round(coverage * n)
    if k == 0 or k > len(rows):
        return None
    top = sorted(rows, key=lambda r: -r[1])[:k]
    return sum(1 for r in top if r[2]) / k


def paired_margin(
    b: Mapping[str, bool],
    a: Mapping[str, bool],
    turn_of: Mapping[str, str],
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """b's accuracy minus a's on the same rows, with a 95% bootstrap interval.

    Rows of one turn share a goal and a run, so they aren't independent: the
    bootstrap resamples whole turns.
    """
    import random

    ids = sorted(set(a) & set(b))
    turns: dict[str, list[str]] = {}
    for row_id in ids:
        turns.setdefault(turn_of.get(row_id, row_id), []).append(row_id)
    clusters = [(sum(b[r] for r in rs) - sum(a[r] for r in rs), len(rs)) for rs in turns.values()]
    margin = sum(d for d, _ in clusters) / sum(n for _, n in clusters)
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        draws.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
    draws.sort()
    return margin, draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]


#: The ship bar (docs/CANDIDATES.md).
SHIP_MAX_JEV_GAP = 0.03
SHIP_MAX_ECE = 0.05
SHIP_MAX_P95_MS = 150.0
#: Line 1's groups: a tool with at least this many test rows (with a correct
#: tool) is its own group; rarer tools pool into "other".
MIN_GROUP_ROWS = 20
#: Candidates that are the yardsticks, not the ones being judged.
REFERENCES = frozenset({"knn", "jev", "majority", "rules"})
#: Line 1's baselines: the stronger of the two on macro accuracy.
FLOOR, EMBEDDINGS = "majority", "knn"


def tool_groups(label_of: Mapping[str, str], min_rows: int = MIN_GROUP_ROWS) -> dict[str, str]:
    """Each first-correct tool's group: itself with >= ``min_rows`` rows, else "other"."""
    counts = Counter(label_of.values())
    return {tool: tool if n >= min_rows else "other" for tool, n in counts.items()}


def grouped_recall(
    right: Mapping[str, bool], label_of: Mapping[str, str], groups: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """Rows and right answers per group, over the rows ``right`` covers."""
    out: dict[str, dict[str, int]] = {}
    for row_id, ok in right.items():
        group = groups.get(label_of.get(row_id, ""), "other")
        entry = out.setdefault(group, {"n": 0, "right": 0})
        entry["n"] += 1
        entry["right"] += bool(ok)
    return dict(sorted(out.items(), key=lambda kv: (kv[0] == "other", -kv[1]["n"], kv[0])))


def macro_of(recall: Mapping[str, Mapping[str, int]]) -> float | None:
    """Mean recall over the groups: line 1's primary metric."""
    rates = [g["right"] / g["n"] for g in recall.values() if g["n"]]
    return sum(rates) / len(rates) if rates else None


def paired_macro_margin(
    b: Mapping[str, bool],
    a: Mapping[str, bool],
    label_of: Mapping[str, str],
    groups: Mapping[str, str],
    turn_of: Mapping[str, str],
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """b's macro accuracy minus a's on the same rows, with a 95% interval by turn."""
    import random

    ids = sorted(set(a) & set(b))
    turns: dict[str, list[str]] = {}
    for row_id in ids:
        turns.setdefault(turn_of.get(row_id, row_id), []).append(row_id)
    clusters = list(turns.values())

    def diff(rows: Sequence[str]) -> float:
        tally: dict[str, list[int]] = {}
        for r in rows:
            t = tally.setdefault(groups.get(label_of.get(r, ""), "other"), [0, 0, 0])
            t[0] += 1
            t[1] += b[r]
            t[2] += a[r]
        present = [t for t in tally.values() if t[0]]
        return sum((t[1] - t[2]) / t[0] for t in present) / len(present)

    margin = diff(ids)
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sample = [r for _ in clusters for r in clusters[rng.randrange(len(clusters))]]
        draws.append(diff(sample))
    draws.sort()
    return margin, draws[int(0.025 * resamples)], draws[int(0.975 * resamples) - 1]


def line_one(
    *, macro_margin: tuple[float, float, float] | None, top1: float | None, floor_top1: float | None
) -> str:
    """Beats the stronger baseline on macro (interval above zero), top-1 not below the floor."""
    if macro_margin is None or top1 is None or floor_top1 is None:
        return "pending"
    return "pass" if macro_margin[1] > 0 and top1 >= floor_top1 else "fail"


def non_bash_accuracy(
    right: Mapping[str, bool], correct_of: Mapping[str, frozenset[str] | set[str]]
) -> dict[str, Any]:
    """On rows with a correct tool where ``bash`` isn't one: what always-bash can't get."""
    rows = [r for r in right if correct_of.get(r) and TOOL_PREFIX + "bash" not in correct_of[r]]
    n, ok = len(rows), sum(1 for r in rows if right[r])
    return {"n": n, "right": ok, "accuracy": ok / n if n else None}


def _variants(c: Mapping[str, Any]) -> dict[str, dict[str, bool]]:
    """Right/wrong per row with a correct tool, for each way the candidate can be served.

    "calibrated": the raw choices (calibration only rescales confidence).
    "gated": calibrated plus the tune-chosen threshold, below it an abstain (a miss).
    """
    per_row = c.get("per_row") or {}
    raw: dict[str, bool] = per_row.get("top1") or {}
    out = {"calibrated": dict(raw)}
    cal, threshold = per_row.get("calibrated"), (c.get("calibration") or {}).get("threshold")
    if cal is not None and threshold is not None:
        served = {row_id: ok and conf >= threshold for row_id, conf, ok in cal}
        out["gated"] = {row_id: served.get(row_id, False) for row_id in raw}
    return out


def line_one_table(
    candidates: Mapping[str, Any],
    label_of: Mapping[str, str],
    correct_of: Mapping[str, frozenset[str]],
    turn_of: Mapping[str, str],
) -> dict[str, Any]:
    """Line 1's numbers for every candidate, references included."""
    groups = tool_groups(label_of)
    stats: dict[str, dict[str, dict[str, Any]]] = {}
    for name, c in candidates.items():
        for variant, right in _variants(c).items():
            if not right:
                continue
            recall = grouped_recall(right, label_of, groups)
            stats.setdefault(name, {})[variant] = {
                "top1": sum(right.values()) / len(right),
                "macro": macro_of(recall),
                "groups": recall,
                "non_bash": non_bash_accuracy(right, correct_of),
            }
    floor = stats.get(FLOOR, {}).get("calibrated")
    embeddings = stats.get(EMBEDDINGS, {}).get("calibrated")
    comparator = None
    if floor and embeddings:
        comparator = FLOOR if (floor["macro"] or 0) >= (embeddings["macro"] or 0) else EMBEDDINGS
    for name, variants in stats.items():
        for variant, entry in variants.items():
            if comparator is None or name in (FLOOR, EMBEDDINGS):
                entry["vs"], entry["macro_margin"], entry["line1"] = None, None, "pending"
                continue
            them = _variants(candidates[comparator])["calibrated"]
            margin = paired_macro_margin(
                _variants(candidates[name])[variant], them, label_of, groups, turn_of
            )
            entry["vs"], entry["macro_margin"] = comparator, margin
            entry["line1"] = line_one(
                macro_margin=margin, top1=entry["top1"], floor_top1=floor["top1"] if floor else None
            )
    return {
        "groups": {
            g: sorted(t for t, gg in groups.items() if gg == g)
            for g in sorted(set(groups.values()))
        },
        "min_group_rows": MIN_GROUP_ROWS,
        "comparator": comparator,
        "floor_top1": floor["top1"] if floor else None,
        "candidates": stats,
    }


def ship_bar_line(
    *,
    line1: str,
    jev_gap: float | None,
    ece: float | None,
    p95_ms: float | None,
    provenance: str,
) -> dict[str, str]:
    """Pass, fail or pending for each line of the ship bar."""

    def verdict(value: Any, ok: bool) -> str:
        return "pending" if value is None else "pass" if ok else "fail"

    return {
        "beats_floor_and_embeddings_on_macro": line1,
        "within_3_of_jev": verdict(jev_gap, jev_gap is not None and jev_gap >= -SHIP_MAX_JEV_GAP),
        "ece_le_0.05": verdict(ece, ece is not None and ece <= SHIP_MAX_ECE),
        "p95_le_150ms": verdict(p95_ms, p95_ms is not None and p95_ms <= SHIP_MAX_P95_MS),
        "provenance_known": "pass" if provenance.startswith("known") else "fail",
    }


def ship_bar(candidates: Mapping[str, Any], line1: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Every judged candidate against the references, from the per-row results."""
    jev = candidates.get("jev")
    out: dict[str, dict[str, Any]] = {}
    for name, c in candidates.items():
        if name in REFERENCES:
            continue
        per_row = c.get("per_row")
        if per_row is None:
            out[name] = {"note": "scored before per-row results were kept: rescore it"}
            continue
        own = line1["candidates"].get(name, {}).get("calibrated") or {}
        jev_gap = None
        at = None
        if jev and jev["test"]["gated"] is not None and per_row["calibrated"] is not None:
            n = jev["test"]["gated"]["all"]["n"]
            at = jev["test"]["gated"]["all"]["answered"] / n
            mine = accuracy_at_coverage([tuple(r) for r in per_row["calibrated"]], n=n, coverage=at)
            theirs = jev["test"]["gated"]["all"]["accuracy_answered"]
            if mine is not None and theirs is not None:
                jev_gap = mine - theirs
        calibrated = c["test"]["calibrated"]
        ece_value = calibrated["calibration"]["ece"] if calibrated else None
        p95 = c["test"]["latency"]["p95"]
        provenance = str(c["meta"].get("training_data", "unknown"))
        out[name] = {
            "lines": ship_bar_line(
                line1=own.get("line1", "pending"),
                jev_gap=jev_gap,
                ece=ece_value,
                p95_ms=p95,
                provenance=provenance,
            ),
            "macro_margin": own.get("macro_margin"),
            "vs": own.get("vs"),
            "top1": own.get("top1"),
            "jev_gap": jev_gap,
            "at_jev_coverage": at,
            "ece": ece_value,
            "p95_ms": p95,
            "latency_label": c["test"]["latency"]["label"],
            "provenance": provenance,
        }
    return out


def _latency(values: Sequence[float], label: str) -> dict[str, Any]:
    return {
        "label": label,
        "n": len(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def _done_signal(fn: Callable[[Any], float | None], items: Sequence[Item]) -> dict[str, Any]:
    from .probe import auroc, average_precision

    pairs = [(fn(i.request), int(i.none_correct)) for i in items]
    kept = [(s, y) for s, y in pairs if s is not None]
    scores, labels = [s for s, _ in kept], [y for _, y in kept]
    both = 0 < sum(labels) < len(labels)
    return {
        "n": len(kept),
        "unscored": len(pairs) - len(kept),
        "base_rate": sum(labels) / len(labels) if labels else None,
        "auroc": auroc(scores, labels) if both else None,
        "average_precision": average_precision(scores, labels) if both else None,
    }


def _flags(tools: Mapping[str, Mapping[str, int]], min_rows: int = 3) -> list[str]:
    return [
        name for name, t in tools.items() if t["n"] >= min_rows and t["right"] / t["n"] <= NEAR_ZERO
    ]


# -- one candidate ------------------------------------------------------------------------------


class _Memo:
    """Each request answered once. The calibrated, gated and cascade runs replay the
    raw answer, so a slow model runs once per row; latency comes from the raw runs."""

    def __init__(self, inner: Backend) -> None:
        self._inner = inner
        self.points = inner.points
        self._answers: dict[int, Answer] = {}

    @property
    def model(self) -> ModelId:
        return self._inner.model

    def answer(self, request: DecisionRequest) -> Answer:
        key = id(request)  # the items outlive the evaluation, so ids stay unique
        if key not in self._answers:
            self._answers[key] = self._inner.answer(request)
        return self._answers[key]


def evaluate(candidate: Candidate, ctx: Context, digest: str) -> dict[str, Any]:
    started = time.perf_counter()
    prepared = dict(candidate.prepare([*ctx.tune, *ctx.test])) if candidate.prepare else {}
    backend = _Memo(candidate.backend)
    rules = RulesBackend([NamedOption()])

    tune_raw = score([backend], ctx.tune)
    test_raw = score([backend], ctx.test)
    tools_tune = per_tool(ctx.tune, tune_raw.scored)
    tools_test = per_tool(ctx.test, test_raw.scored)
    top1, macro = top1_and_macro(ctx.test, test_raw.scored)
    out: dict[str, Any] = {
        "name": candidate.name,
        "rows_digest": digest,
        "scored_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": candidate.meta,
        "prepare": prepared,
        "tune": {
            "raw": summarize(tune_raw.scored),
            "per_tool": tools_tune,
            "near_zero_tools": _flags(tools_tune),
        },
        "test": {
            "raw": summarize(test_raw.scored),
            "per_tool": tools_test,
            "top1": top1,
            "macro": macro,
            "calibrated": None,
            "gated": None,
            "coverage": None,
            "cascade": None,
        },
    }
    # Per test row, for the ship bar's paired interval: ids and right/wrong only.
    out["per_row"] = {
        "top1": {
            i.row_id: bool(s.right)
            for i, s in zip(ctx.test, test_raw.scored, strict=True)
            if not i.none_correct
        },
        "calibrated": None,
    }
    pairs = _pairs(tune_raw.scored)
    if candidate.calibrate and pairs:
        calibrator = fit_calibrator(pairs)
        cal_pairs = [(calibrator(c), ok) for c, ok in pairs]
        threshold = choose_threshold(cal_pairs)
        calibrated = Calibrated(backend, calibrator)
        gated = Thresholded(calibrated, threshold)
        test_cal = score([calibrated], ctx.test)
        test_gated = score([gated], ctx.test)
        test_cascade = score([rules, gated], ctx.test)
        g_top1, g_macro = top1_and_macro(ctx.test, test_gated.scored)
        out["per_row"]["calibrated"] = [
            [s.row_id, s.confidence, bool(s.right)]
            for s in test_cal.scored
            if s.right is not None and s.confidence is not None
        ]
        out["calibration"] = {
            "method": "isotonic" if isinstance(calibrator, IsotonicCalibrator) else "platt",
            "fitted_on": "tune",
            "n": len(pairs),
            "right": sum(ok for _, ok in pairs),
            "tune_ece_raw": ece(pairs),
            "tune_ece_calibrated": ece(cal_pairs),
            "threshold": threshold,
            "threshold_rule": "maximise right - wrong on tune; ties to the higher threshold",
        }
        out["test"].update(
            calibrated=summarize(test_cal.scored),
            gated={**summarize(test_gated.scored), "top1": g_top1, "macro": g_macro},
            coverage=coverage_curve(test_cal.scored),
            cascade={
                **summarize(test_cascade.scored),
                "shadow": shadow_breakdown(test_cascade, ctx.test),
            },
        )
    elif candidate.calibrate:
        out["calibration"] = {"skipped": "no answered tune rows to fit on"}

    if candidate.call_latency_ms is not None:
        values = [v for i in ctx.test if (v := candidate.call_latency_ms(i.request)) is not None]
        out["test"]["latency"] = _latency(values, candidate.latency_label)
    else:
        out["test"]["latency"] = _latency(
            [s.latency_ms for s in test_raw.scored], candidate.latency_label
        )
    if candidate.call_cost_usd is not None:
        costs = {
            split: [v for i in items if (v := candidate.call_cost_usd(i.request)) is not None]
            for split, items in (("tune", ctx.tune), ("test", ctx.test))
        }
        out["cost"] = {
            "per_1000_decisions_usd": (
                1000 * sum(costs["test"]) / len(costs["test"]) if costs["test"] else None
            ),
            "tune_usd": sum(costs["tune"]),
            "test_usd": sum(costs["test"]),
        }
    else:
        out["cost"] = {"per_1000_decisions_usd": 0.0, "local": True}
    if candidate.done_score is not None:
        out["done_signal"] = {
            "tune": _done_signal(candidate.done_score, ctx.tune),
            "test": _done_signal(candidate.done_score, ctx.test),
        }
    # Read after scoring: a hosted model's served version is known only then.
    out["model"] = backend.model.to_dict()
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def evaluate_tune(
    candidate: Candidate,
    ctx: Context,
    *,
    privacy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Tune rows only, for iterating on criteria: nothing from test is prepared or scored."""
    started = time.perf_counter()
    prepared = dict(candidate.prepare(list(ctx.tune))) if candidate.prepare else {}
    backend = _Memo(candidate.backend)
    raw = score([backend], ctx.tune)
    tools = per_tool(ctx.tune, raw.scored)
    top1, macro = top1_and_macro(ctx.tune, raw.scored)
    # Line 1 on tune (groups from tune's own counts), against always-bash on tune.
    label_of = {i.row_id: i.label.removeprefix(TOOL_PREFIX) for i in ctx.tune if not i.none_correct}
    right = {s.row_id: bool(s.right) for s in raw.scored if s.row_id in label_of}
    groups = tool_groups(label_of)
    floor_right = {
        i.row_id: TOOL_PREFIX + "bash" in i.correct for i in ctx.tune if i.row_id in label_of
    }
    recall = grouped_recall(right, label_of, groups)
    floor_recall = grouped_recall(floor_right, label_of, groups)
    # Which tool it picked, per first-correct tool (or "none" rows): aggregates by name only.
    confusion: dict[str, Counter[str]] = {}
    for item, s in zip(ctx.tune, raw.scored, strict=True):
        truth = "(none correct)" if item.none_correct else item.label.removeprefix(TOOL_PREFIX)
        confusion.setdefault(truth, Counter())[s.choice.removeprefix(TOOL_PREFIX)] += 1
    out: dict[str, Any] = {
        "name": candidate.name,
        "scored_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "meta": candidate.meta,
        "prepare": prepared,
        "privacy": dict(privacy) if privacy is not None else {},
        "tune": {
            "raw": summarize(raw.scored),
            "per_tool": tools,
            "near_zero_tools": _flags(tools),
            "top1": top1,
            "macro": macro,
            "line1": {
                "groups": recall,
                "macro": macro_of(recall),
                "floor_groups": floor_recall,
                "floor_macro": macro_of(floor_recall),
                "floor_top1": sum(floor_right.values()) / len(floor_right) if floor_right else None,
                "non_bash": non_bash_accuracy(
                    right, {i.row_id: i.correct for i in ctx.tune if i.row_id in label_of}
                ),
            },
            "confusion": {
                k: dict(v.most_common())
                for k, v in sorted(confusion.items(), key=lambda kv: -sum(kv[1].values()))
            },
        },
    }
    pairs = _pairs(raw.scored)
    if candidate.calibrate and pairs:
        calibrator = fit_calibrator(pairs)
        cal_pairs = [(calibrator(c), ok) for c, ok in pairs]
        out["calibration"] = {
            "method": "isotonic" if isinstance(calibrator, IsotonicCalibrator) else "platt",
            "n": len(pairs),
            "tune_ece_raw": ece(pairs),
            "tune_ece_calibrated": ece(cal_pairs),
            "threshold": choose_threshold(cal_pairs),
        }
    if candidate.done_score is not None:
        out["done_signal"] = {"tune": _done_signal(candidate.done_score, ctx.tune)}
    out["model"] = backend.model.to_dict()
    out["seconds"] = round(time.perf_counter() - started, 1)
    return out


def render_tune(result: Mapping[str, Any]) -> str:
    t = result["tune"]
    lines = [
        f"## {result['name']} on tune only ({result['model']['version']})",
        "",
        f"Top-1 {_pct(t['top1'])}, macro {_pct(t['macro'])}, answered "
        f"{t['raw']['all']['answered']}/{t['raw']['all']['n']}.",
    ]
    priv = result.get("privacy")
    if isinstance(priv, Mapping) and "filter" in priv:
        st_sha = priv.get("site_terms_sha256")
        st_note = (
            f"site terms loaded (`{st_sha[:12]}`)"
            if priv.get("site_terms_loaded") and isinstance(st_sha, str)
            else "site terms not loaded"
        )
        lines.append(f"Privacy filter `{priv['filter']}` ({st_note}).")
    cal = result.get("calibration")
    if cal:
        lines.append(
            f"Calibration ({cal['method']}): ECE {cal['tune_ece_raw']:.3f} → "
            f"{cal['tune_ece_calibrated']:.3f}; threshold {cal['threshold']:.3f}."
        )
    done = result.get("done_signal")
    if done and done["tune"]["auroc"] is not None:
        lines.append(f"Done-signal AUROC on tune: {done['tune']['auroc']:.3f}.")
    l1 = t["line1"]
    lines += [
        f"Line 1 on tune: macro {_pct(l1['macro'])} (always-bash {_pct(l1['floor_macro'])}); "
        f"top-1 {_pct(t['top1'])} (always-bash {_pct(l1['floor_top1'])}); non-bash rows "
        f"{l1['non_bash']['right']}/{l1['non_bash']['n']}.",
        "",
        "| Group | right / rows | always-bash |",
        "|---|---:|---:|",
    ]
    lines += [
        f"| {g} | {v['right']}/{v['n']} | {l1['floor_groups'][g]['right']}/{v['n']} |"
        for g, v in l1["groups"].items()
    ]
    lines += ["", "| Tool | right / rows |", "|---|---:|"]
    lines += [f"| {k} | {v['right']}/{v['n']} |" for k, v in t["per_tool"].items()]
    lines += ["", "Confusion on tune (first-correct tool → picks):", ""]
    for truth, picks in t["confusion"].items():
        top = ", ".join(f"{k} {v}" for k, v in list(picks.items())[:6])
        lines.append(f"- {truth} ({sum(picks.values())}): {top}")
    if t["near_zero_tools"]:
        lines += ["", "Near zero on tune: " + ", ".join(t["near_zero_tools"])]
    return "\n".join(lines) + "\n"


# -- the report ---------------------------------------------------------------------------------


def _pct(value: Any) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def _ms(value: Any) -> str:
    return "—" if value is None else f"{value:,.0f}" if value >= 10 else f"{value:.1f}"


def _usd(value: Any) -> str:
    return "—" if value is None else "local" if value == 0 else f"${value:.4f}"


def _ece(summary: Mapping[str, Any] | None) -> str:
    value = None if summary is None else summary["calibration"]["ece"]
    return "—" if value is None else f"{value:.3f}"


def render(report: Mapping[str, Any]) -> str:
    meta = report["meta"]
    cands: Mapping[str, Any] = report["candidates"]
    priv = meta["privacy"]
    st_sha = priv.get("site_terms_sha256")
    st_note = (
        f"site terms loaded (`{st_sha[:12]}`)"
        if priv.get("site_terms_loaded") and isinstance(st_sha, str)
        else "site terms not loaded"
    )
    lines = [
        "## WP-3.4b comparison",
        "",
        f"Rows after `{priv['filter']}` ({st_note}): train {meta['rows']['train']}, "
        f"tune {meta['rows']['tune']}, test {meta['rows']['test']} "
        f"({meta['none_correct']['test']} none-correct). "
        f"Labeled rows the filter dropped: {priv['labeled_dropped']} "
        f"(all rows: {priv['dropped']}); goals redacted: "
        f"{priv['redacted']}. Rows digest `{meta['rows_digest'][:12]}`.",
        "",
        "### Test: tool choice",
        "",
        "Top-1 and macro are on rows with a correct tool, an abstain counting as a miss. "
        "Abstain recall is on none-correct rows.",
        "",
        "| Candidate | Answered | Top-1 | Macro | Acc. answered | Abstain recall | ECE "
        "| p50 ms | p95 ms | $/1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, c in cands.items():
        t = c["test"]
        lat, cost = t["latency"], c["cost"]["per_1000_decisions_usd"]
        rows = [(f"{name} (raw)", t["raw"], t["top1"], t["macro"])]
        if t["gated"] is not None:
            th = c["calibration"]["threshold"]
            rows.append(
                (
                    f"{name} (calibrated, t={th:.3f})",
                    t["gated"],
                    t["gated"]["top1"],
                    t["gated"]["macro"],
                )
            )
        for label, s, top1, macro in rows:
            ece_cell = _ece(t["raw"]) if s is t["raw"] else _ece(t["gated"])
            lines.append(
                f"| {label} | {s['all']['answered']}/{s['all']['n']} | {_pct(top1)} "
                f"| {_pct(macro)} | {_pct(s['all']['accuracy_answered'])} "
                f"| {_pct(s['abstain']['recall'])} | {ece_cell} | {_ms(lat['p50'])} "
                f"| {_ms(lat['p95'])} | {_usd(cost)} |"
            )
    lines += [
        "",
        "Latency: " + "; ".join(f"{n}: {c['test']['latency']['label']}" for n, c in cands.items()),
        "",
        "### Test: accuracy against coverage (calibrated confidence ≥ t)",
        "",
        "| Candidate | " + " | ".join(f"t={t}" for t in THRESHOLDS) + " |",
        "|---|" + "---:|" * len(THRESHOLDS),
    ]
    for name, c in cands.items():
        curve = c["test"]["coverage"]
        if curve is None:
            continue
        cells = [
            f"{_pct(curve[str(t)]['coverage'])} @ {_pct(curve[str(t)]['accuracy'])}"
            for t in THRESHOLDS
        ]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Each cell: coverage @ accuracy on the rows answered.",
        "",
        "### Test: the cascade (rules, then the calibrated candidate above its threshold)",
        "",
        "| Cascade | Coverage | Acc. answered | Abstain rate | Rules answered (right) "
        "| Candidate served (right) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, c in cands.items():
        cascade = c["test"]["cascade"]
        if cascade is None:
            continue
        sh = cascade["shadow"]
        a = cascade["all"]
        lines.append(
            f"| rules → {name} | {_pct(1 - a['abstain_rate'])} | {_pct(a['accuracy_answered'])} "
            f"| {_pct(a['abstain_rate'])} | {sh['rules_answered']} ({sh['rules_right']}) "
            f"| {sh['classifier_served_answered']} ({sh['classifier_served_right']}) |"
        )
    base = meta["done_signal_baseline"]
    lines += [
        "",
        "### Test: done-signal (rank the none-correct rows)",
        "",
        "| Scorer | n | AUROC | Average precision |",
        "|---|---:|---:|---:|",
        f"| structure + facts logistic probe (fitted on train) | {base['n']} "
        f"| {base['auroc']:.3f} | {base['average_precision']:.3f} |",
    ]
    for name, c in cands.items():
        done = c.get("done_signal")
        if done:
            d = done["test"]
            auroc = "—" if d["auroc"] is None else f"{d['auroc']:.3f}"
            ap = "—" if d["average_precision"] is None else f"{d['average_precision']:.3f}"
            lines.append(f"| {name} score | {d['n']} | {auroc} | {ap} |")
    lines += [
        "",
        "### Calibration (fitted on tune)",
        "",
        "| Candidate | Method | Tune n (right) | Threshold | ECE tune raw → cal "
        "| ECE test raw → cal |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, c in cands.items():
        cal = c.get("calibration")
        if not cal or "method" not in cal:
            continue
        lines.append(
            f"| {name} | {cal['method']} | {cal['n']} ({cal['right']}) | {cal['threshold']:.3f} "
            f"| {cal['tune_ece_raw']:.3f} → {cal['tune_ece_calibrated']:.3f} "
            f"| {_ece(c['test']['raw'])} → {_ece(c['test']['calibrated'])} |"
        )
    for name, c in cands.items():
        if c["test"]["calibrated"] is None:
            continue
        lines += [
            "",
            f"Reliability on test, {name}: raw | calibrated",
            "",
            "| Bin | n | conf → acc (raw) | n | conf → acc (cal) |",
            "|---|---:|---:|---:|---:|",
        ]
        raw_bins = c["test"]["raw"]["calibration"]["bins"]
        cal_bins = c["test"]["calibrated"]["calibration"]["bins"]
        for rb, cb in zip(raw_bins, cal_bins, strict=True):
            if not rb["n"] and not cb["n"]:
                continue

            def cell(b: Mapping[str, Any]) -> str:
                if not b["n"]:
                    return "—"
                return f"{b['mean_confidence']:.2f} → {b['accuracy']:.2f}"

            lines.append(
                f"| {rb['lo']:.1f}-{rb['hi']:.1f} | {rb['n']} | {cell(rb)} | {cb['n']} "
                f"| {cell(cb)} |"
            )
    line1 = report.get("line1") or {}
    if line1.get("candidates"):
        groups = line1["groups"]
        lines += [
            "",
            "### Line 1: macro accuracy (the ship bar's primary metric)",
            "",
            f"Mean recall over tool groups, on rows with a correct tool (an abstain is a miss). "
            f"A tool with at least {line1['min_group_rows']} test rows is its own group; "
            f"rarer ones pool into other ({', '.join(groups.get('other', [])) or 'none'}). "
            f"Line 1: beat the stronger of always-bash and kNN on macro "
            f"(**{line1['comparator']}** here), the 95% interval by turn above zero, with "
            f"top-1 not below the floor ({_pct(line1['floor_top1'])}).",
            "",
            "| Candidate | Served as | Top-1 | Macro | "
            + " | ".join(g for g in groups if g != "other")
            + " | other | Non-bash rows | Macro margin [95% CI] | Line 1 |",
            "|---|---|---:|---:|" + "---:|" * (len(groups) + 1) + "---|---|",
        ]
        order = [g for g in groups if g != "other"] + (["other"] if "other" in groups else [])
        for name, variants in line1["candidates"].items():
            for variant, e in variants.items():
                cells = []
                for g in order:
                    rec = e["groups"].get(g)
                    cells.append("—" if not rec else f"{100 * rec['right'] / rec['n']:.1f}%")
                nb = e["non_bash"]
                m = e["macro_margin"]
                margin = (
                    "—"
                    if m is None
                    else f"{100 * m[0]:+.1f} [{100 * m[1]:+.1f}, {100 * m[2]:+.1f}] vs {e['vs']}"
                )
                lines.append(
                    f"| {name} | {variant} | {_pct(e['top1'])} | {_pct(e['macro'])} | "
                    + " | ".join(cells)
                    + f" | {nb['right']}/{nb['n']} ({_pct(nb['accuracy'])}) | {margin} "
                    f"| {e['line1']} |"
                )
    bar = report.get("ship_bar") or {}
    if bar:
        lines += [
            "",
            "### Ship bar (docs/CANDIDATES.md)",
            "",
            "| Candidate | Line 1: macro margin [95% CI] (calibrated) | Within 3 pts of Jev "
            "at its coverage | ECE ≤ 0.05 | p95 ≤ 150 ms | Provenance known |",
            "|---|---|---|---|---|---|",
        ]
        for name, entry in bar.items():
            if "lines" not in entry:
                lines.append(f"| {name} | {entry['note']} | | | | |")
                continue
            v, m = entry["lines"], entry["macro_margin"]
            margin = (
                "—"
                if m is None
                else f"{100 * m[0]:+.1f} [{100 * m[1]:+.1f}, {100 * m[2]:+.1f}] vs {entry['vs']}"
            )
            gap = "—" if entry["jev_gap"] is None else f"{100 * entry['jev_gap']:+.1f} pts"
            ece_cell = "—" if entry["ece"] is None else f"{entry['ece']:.3f}"
            p95 = "—" if entry["p95_ms"] is None else f"{entry['p95_ms']:,.0f} ms"
            lines.append(
                f"| {name} | {v['beats_floor_and_embeddings_on_macro']}: {margin} "
                f"| {v['within_3_of_jev']}: {gap} "
                f"| {v['ece_le_0.05']}: {ece_cell} | {v['p95_le_150ms']}: {p95} "
                f"| {v['provenance_known']}: {entry['provenance']} |"
            )
    tools = sorted(
        {t for c in cands.values() for t in c["test"]["per_tool"]},
        key=lambda t: -max(c["test"]["per_tool"].get(t, {"n": 0})["n"] for c in cands.values()),
    )
    lines += [
        "",
        "### Test: per tool (raw; right / rows with that first-correct tool)",
        "",
        "| Tool | " + " | ".join(cands) + " |",
        "|---|" + "---:|" * len(cands),
    ]
    for tool in tools:
        cells = []
        for c in cands.values():
            t = c["test"]["per_tool"].get(tool)
            cells.append("—" if t is None else f"{t['right']}/{t['n']}")
        lines.append(f"| {tool} | " + " | ".join(cells) + " |")
    flagged = {
        n: c["tune"]["near_zero_tools"]
        for n, c in cands.items()
        if c["tune"]["near_zero_tools"] and "criteria" in c["meta"]
    }
    if flagged:
        lines += [
            "",
            f"Criteria tools near zero on tune (≤{NEAR_ZERO:.0%} of at least 3 rows): "
            + "; ".join(f"{n}: {', '.join(v)}" for n, v in flagged.items()),
        ]
    if meta.get("left_out_other_rows"):
        lines += ["", "Left out (scored on other rows): " + ", ".join(meta["left_out_other_rows"])]
    return "\n".join(lines) + "\n"


# -- main ---------------------------------------------------------------------------------------


def rows_digest(header: Mapping[str, Any], items: Sequence[Item], stats: Mapping[str, Any]) -> str:
    blob = json.dumps(
        [
            header["created_at"],
            header.get("format"),
            stats["filter"],
            stats.get("site_terms_sha256"),
            [(i.row_id, i.label) for i in items],
        ],
    )
    return hashlib.sha256(blob.encode()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=f"{PACKAGE}.eval.compare", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/corpus/tool_choice.jsonl"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/results/wp34b"))
    parser.add_argument(
        "--candidates", default="majority,rules,stub", help="comma-separated registry names"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="hosted or served candidates answer from their caches only",
    )
    parser.add_argument(
        "--tune-only",
        action="store_true",
        help="score tune only, for iterating on criteria; test is never prepared or scored",
    )
    parser.add_argument(
        "--set",
        dest="settings",
        action="append",
        default=[],
        metavar="NAME.KEY=VALUE",
        help="an adapter setting, e.g. jev.criteria=v2",
    )
    args = parser.parse_args(argv)

    from .probe import done_signal_probe

    candidate_names = [n.strip() for n in args.candidates.split(",") if n.strip()]
    needs_site_terms = (not args.offline) and any(sends_off_machine(n) for n in candidate_names)

    header, raw_rows = read_bundle(args.corpus)
    rows, privacy = filter_rows(raw_rows, require_terms=needs_site_terms)
    before = Counter(str(r["split"]) for r in raw_rows if r["labeled"])
    after = Counter(str(r["split"]) for r in rows if r["labeled"])
    privacy["labeled_dropped"] = {s: before[s] - after[s] for s in before if before[s] - after[s]}
    catalog = header["catalog"]
    train, tune, test = (items_from_rows(rows, catalog, s) for s in ("train", "val", "test"))
    digest = rows_digest(header, [*train, *tune, *test], privacy)
    settings = dict(s.split("=", 1) for s in args.settings)
    ctx = Context(
        train=train,
        tune=tune,
        test=test,
        catalog=catalog,
        data_dir=args.data_dir,
        offline=args.offline,
        settings=settings,
        log=log,
    )
    if args.tune_only:
        tune_dir = args.out_dir / "tune"
        tune_dir.mkdir(parents=True, exist_ok=True)
        for name in candidate_names:
            candidate = load(name)(ctx)
            result = evaluate_tune(candidate, ctx, privacy=privacy)
            tag = str(candidate.meta.get("criteria", "tune"))
            (tune_dir / f"{name}.{tag}.json").write_text(
                json.dumps(result, indent=1, sort_keys=True, default=str) + "\n"
            )
            print(render_tune(result))
        return 0
    cand_dir = args.out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    for name in candidate_names:
        log(f"{name}: building")
        candidate = load(name)(ctx)
        result = evaluate(candidate, ctx, digest)
        (cand_dir / f"{name}.json").write_text(
            json.dumps(result, indent=1, sort_keys=True, default=str) + "\n"
        )
        log(f"{name}: scored in {result['seconds']}s")

    candidates: dict[str, Any] = {}
    left_out = []
    for path in sorted(cand_dir.glob("*.json")):
        data = json.loads(path.read_text())
        if data.get("rows_digest") == digest:
            candidates[path.stem] = data
        else:
            left_out.append(path.stem)
    report = {
        "meta": {
            "run_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "package_version": VERSION,
            "corpus_created_at": header["created_at"],
            "rows": {"train": len(train), "tune": len(tune), "test": len(test)},
            "none_correct": {
                "train": sum(i.none_correct for i in train),
                "tune": sum(i.none_correct for i in tune),
                "test": sum(i.none_correct for i in test),
            },
            "labels_test": dict(Counter(i.label for i in test).most_common()),
            "privacy": privacy,
            "rows_digest": digest,
            "thresholds": list(THRESHOLDS),
            "done_signal_baseline": done_signal_probe(train, test, facts=True),
            "left_out_other_rows": left_out,
            "machine": platform.platform(),
            "python": platform.python_version(),
        },
        "candidates": candidates,
    }
    label_of = {i.row_id: i.label.removeprefix(TOOL_PREFIX) for i in test if not i.none_correct}
    correct_of = {i.row_id: i.correct for i in test if not i.none_correct}
    line1 = line_one_table(candidates, label_of, correct_of, {r["id"]: r["turn"] for r in rows})
    report["line1"] = line1
    report["ship_bar"] = ship_bar(candidates, line1)
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=1, sort_keys=True, default=str) + "\n"
    )
    markdown = render(report)
    (args.out_dir / "report.md").write_text(markdown)
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
