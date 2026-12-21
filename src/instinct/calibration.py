"""Calibration, and the only gates allowed to threshold a confidence.

A threshold on an uncalibrated number is a false gate: "0.8" means nothing
until someone has checked that answers said with 0.8 are right about 80% of
the time. So:

- :func:`reliability` and :func:`ece` measure how far a confidence is from
  the accuracy it claims;
- :class:`PlattCalibrator` maps a raw confidence to a calibrated one. It is
  fitted on a validation slice, never on test;
- :class:`Calibrated` wraps a backend with a fitted calibrator and marks its
  answers ``calibrated``;
- :class:`Thresholded` accepts only a :class:`Calibrated` backend. Handing
  it anything else is a ``TypeError``, so the false gate can't be built;
- :func:`choose_threshold` picks the threshold on validation pairs.

Pure Python: the harness and the gates need no numpy.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .backend import Backend
from .types import Answer, DecisionPoint, DecisionRequest, ModelId

#: (confidence, was the answer right)
Pair = tuple[float, bool]

_EPS = 1e-6


@dataclass(frozen=True, slots=True)
class Bin:
    lo: float
    hi: float
    n: int
    mean_confidence: float | None
    accuracy: float | None


def reliability(pairs: Sequence[Pair], n_bins: int = 10) -> list[Bin]:
    """Equal-width bins over [0, 1]: what was claimed against what was right."""
    sums = [[0, 0.0, 0] for _ in range(n_bins)]  # n, sum of confidence, right
    for confidence, right in pairs:
        i = min(int(confidence * n_bins), n_bins - 1)
        sums[i][0] += 1
        sums[i][1] += confidence
        sums[i][2] += int(right)
    return [
        Bin(
            lo=i / n_bins,
            hi=(i + 1) / n_bins,
            n=int(n),
            mean_confidence=conf / n if n else None,
            accuracy=right / n if n else None,
        )
        for i, (n, conf, right) in enumerate(sums)
    ]


def ece(pairs: Sequence[Pair], n_bins: int = 10) -> float | None:
    """Expected calibration error: the count-weighted gap per bin."""
    if not pairs:
        return None
    total = len(pairs)
    return sum(
        (b.n / total) * abs(b.accuracy - b.mean_confidence)
        for b in reliability(pairs, n_bins)
        if b.n and b.accuracy is not None and b.mean_confidence is not None
    )


def _logit(p: float) -> float:
    p = min(max(p, _EPS), 1 - _EPS)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


@dataclass(frozen=True, slots=True)
class PlattCalibrator:
    """p = sigmoid(a * logit(confidence) + b), with a >= 0 so it stays monotone.

    Fitted with Platt's smoothed targets, which keep a one-class validation
    slice from producing a certainty of exactly 0 or 1, plus a small ridge
    pull towards the identity map (a=1, b=0).
    """

    a: float
    b: float
    n: int

    def __call__(self, confidence: float) -> float:
        return _sigmoid(self.a * _logit(confidence) + self.b)

    @property
    def digest(self) -> str:
        blob = json.dumps({"a": round(self.a, 9), "b": round(self.b, 9), "n": self.n})
        return hashlib.sha256(blob.encode()).hexdigest()[:8]

    @classmethod
    def fit(cls, pairs: Sequence[Pair], *, ridge: float = 1e-3) -> PlattCalibrator:
        if not pairs:
            raise ValueError("can't calibrate on an empty slice")
        positives = sum(right for _, right in pairs)
        negatives = len(pairs) - positives
        hi = (positives + 1) / (positives + 2)
        lo = 1 / (negatives + 2)
        xs = [_logit(c) for c, _ in pairs]
        ts = [hi if right else lo for _, right in pairs]
        a, b = 1.0, 0.0

        def loss(a: float, b: float) -> float:
            total = ridge * ((a - 1) ** 2 + b**2)
            for x, t in zip(xs, ts, strict=True):
                p = min(max(_sigmoid(a * x + b), 1e-12), 1 - 1e-12)
                total -= t * math.log(p) + (1 - t) * math.log(1 - p)
            return total

        current = loss(a, b)
        for _ in range(100):
            ga, gb = 2 * ridge * (a - 1), 2 * ridge * b
            haa, hab, hbb = 2 * ridge, 0.0, 2 * ridge
            for x, t in zip(xs, ts, strict=True):
                p = _sigmoid(a * x + b)
                w = p * (1 - p)
                ga += (p - t) * x
                gb += p - t
                haa += w * x * x
                hab += w * x
                hbb += w
            det = haa * hbb - hab * hab
            if det <= 0:
                break
            da = (hbb * ga - hab * gb) / det
            db = (haa * gb - hab * ga) / det
            step = 1.0
            while step > 1e-6:
                na, nb = max(a - step * da, 0.0), b - step * db
                candidate = loss(na, nb)
                if candidate <= current:
                    break
                step /= 2
            else:
                break
            converged = abs(na - a) < 1e-9 and abs(nb - b) < 1e-9
            a, b, current = na, nb, candidate
            if converged:
                break
        return cls(a=a, b=b, n=len(pairs))


@dataclass(frozen=True, slots=True)
class IsotonicCalibrator:
    """Monotone, non-parametric: pool-adjacent-violators over (confidence, right).

    Each fitted block covers a range of raw confidence and maps it to that
    block's observed accuracy. Between block centres the map is linear;
    outside them it is flat. Unlike Platt's two parameters it can follow a
    staircase, such as a model that is sharp at the top and useless below.
    Its cost: it needs enough of both outcomes to fit.
    """

    xs: tuple[float, ...]
    ys: tuple[float, ...]
    n: int

    def __call__(self, confidence: float) -> float:
        xs, ys = self.xs, self.ys
        if confidence <= xs[0]:
            return ys[0]
        if confidence >= xs[-1]:
            return ys[-1]
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= confidence:
                lo = mid
            else:
                hi = mid
        span = xs[hi] - xs[lo]
        t = 0.0 if span <= 0 else (confidence - xs[lo]) / span
        return ys[lo] + t * (ys[hi] - ys[lo])

    @property
    def digest(self) -> str:
        blob = json.dumps(
            {"x": [round(x, 9) for x in self.xs], "y": [round(y, 9) for y in self.ys], "n": self.n}
        )
        return "iso." + hashlib.sha256(blob.encode()).hexdigest()[:8]

    @classmethod
    def fit(cls, pairs: Sequence[Pair]) -> IsotonicCalibrator:
        if not pairs:
            raise ValueError("can't calibrate on an empty slice")
        blocks: list[list[float]] = []  # [sum_right, count, sum_confidence]
        for confidence, right in sorted(pairs, key=lambda p: p[0]):
            blocks.append([float(right), 1.0, confidence])
            while len(blocks) > 1 and (
                blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]
            ):
                right_sum, count, conf_sum = blocks.pop()
                blocks[-1][0] += right_sum
                blocks[-1][1] += count
                blocks[-1][2] += conf_sum
        xs = tuple(b[2] / b[1] for b in blocks)
        ys = tuple(b[0] / b[1] for b in blocks)
        return cls(xs=xs, ys=ys, n=len(pairs))


class Calibrator(Protocol):
    @property
    def digest(self) -> str: ...

    def __call__(self, confidence: float) -> float: ...


def fit_calibrator(pairs: Sequence[Pair], *, min_per_class: int = 20) -> Calibrator:
    """Isotonic when both outcomes have ``min_per_class`` examples, else Platt."""
    right = sum(1 for _, ok in pairs if ok)
    if min(right, len(pairs) - right) >= min_per_class:
        return IsotonicCalibrator.fit(pairs)
    return PlattCalibrator.fit(pairs)


class Calibrated:
    """A backend whose non-abstain confidences go through a fitted calibrator."""

    def __init__(self, inner: Backend, calibrator: Calibrator) -> None:
        self._inner = inner
        self._calibrator = calibrator
        self.points: frozenset[DecisionPoint] = inner.points
        model = inner.model
        self._model = ModelId(model.name, f"{model.version}+cal.{calibrator.digest}")

    @property
    def model(self) -> ModelId:
        return self._model

    @property
    def calibrator(self) -> Calibrator:
        return self._calibrator

    def answer(self, request: DecisionRequest) -> Answer:
        raw = self._inner.answer(request)
        if raw.is_abstain or raw.confidence is None:
            return raw
        return Answer(raw.choice, self._calibrator(raw.confidence), raw.reason, calibrated=True)


class Thresholded:
    """Abstains below a threshold. Only over a :class:`Calibrated` backend."""

    def __init__(self, inner: Calibrated, threshold: float) -> None:
        if not isinstance(inner, Calibrated):
            raise TypeError(
                "a threshold needs a calibrated backend: wrap it in Calibrated with a "
                "calibrator fitted on a validation slice"
            )
        if not threshold >= 0:
            raise ValueError("threshold must be a number >= 0")
        self._inner = inner
        self.threshold = threshold
        self.points: frozenset[DecisionPoint] = inner.points
        model = inner.model
        self._model = ModelId(model.name, f"{model.version}+t{threshold:g}")

    @property
    def model(self) -> ModelId:
        return self._model

    def answer(self, request: DecisionRequest) -> Answer:
        answer = self._inner.answer(request)
        if answer.is_abstain:
            return answer
        if not answer.calibrated or answer.confidence is None:
            return Answer.abstain("gate.uncalibrated")
        if answer.confidence < self.threshold:
            return Answer.abstain("gate.below_threshold", answer.confidence, calibrated=True)
        return answer


def choose_threshold(pairs: Sequence[Pair]) -> float:
    """The threshold maximising right answers minus wrong ones.

    Abstaining scores zero: it leaves the turn on Prometheus's own default,
    which is today's behaviour. A forced wrong tool scores -1, a right one
    +1. Ties go to the higher threshold. With nothing worth answering, the
    result sits above every confidence seen, so everything abstains.
    """
    if not pairs:
        return math.inf
    ordered = sorted(pairs, key=lambda p: p[0], reverse=True)
    best_net, best_t = 0, math.nextafter(ordered[0][0], math.inf)
    net = 0
    i = 0
    while i < len(ordered):
        threshold = ordered[i][0]
        while i < len(ordered) and ordered[i][0] == threshold:
            net += 1 if ordered[i][1] else -1
            i += 1
        if net > best_net:
            best_net, best_t = net, threshold
    return best_t
