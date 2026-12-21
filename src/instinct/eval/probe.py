"""The done-signal probe: what the tool-result facts say about "no tool now".

"None correct" rows are rounds where the model answered in text and ended
the run. Whether a run is done usually shows in the last tool result, and a
decision request never carries result text, only facts. This probe asks how
much those facts are worth, independent of any backend. A logistic
regression on structured features predicts "none correct", with and without
the result facts, and is scored on test by AUROC and average precision.
Both are threshold-free, so no threshold is chosen anywhere.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..act import features as act_features
from .harness import Item


def features(item: Item, *, facts: bool) -> list[float]:
    """The act-or-abstain detector's features: daemon facts only, never text."""
    return act_features(item.request, use_facts=facts)


def fit_logistic(
    x: NDArray[np.float64], y: NDArray[np.float64], *, l2: float = 1.0, iters: int = 50
) -> NDArray[np.float64]:
    """Newton's method with an L2 penalty (the intercept, column 0, unpenalised)."""
    w = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        grad = x.T @ (p - y) + penalty * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-9)
        step = np.linalg.solve(hess, grad)
        w -= step
        if float(np.abs(step).max()) < 1e-8:
            break
    return w


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Probability a random positive outranks a random negative (ties count half)."""
    pos = [s for s, y in zip(scores, labels, strict=True) if y]
    neg = [s for s, y in zip(scores, labels, strict=True) if not y]
    if not pos or not neg:
        return math.nan
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def average_precision(scores: Sequence[float], labels: Sequence[int]) -> float:
    ranked = sorted(zip(scores, labels, strict=True), key=lambda t: -t[0])
    hits, total = 0, 0.0
    for rank, (_, y) in enumerate(ranked, 1):
        if y:
            hits += 1
            total += hits / rank
    return total / hits if hits else math.nan


def done_signal_probe(
    train: Sequence[Item], test: Sequence[Item], *, facts: bool
) -> dict[str, Any]:
    x = np.array([features(i, facts=facts) for i in train], dtype=np.float64)
    y = np.array([float(i.none_correct) for i in train])
    w = fit_logistic(x, y)
    xt = np.array([features(i, facts=facts) for i in test], dtype=np.float64)
    scores = [float(s) for s in 1 / (1 + np.exp(-(xt @ w)))]
    labels = [int(i.none_correct) for i in test]
    return {
        "facts": facts,
        "n": len(test),
        "base_rate": sum(labels) / len(labels) if labels else None,
        "auroc": auroc(scores, labels),
        "average_precision": average_precision(scores, labels),
    }
