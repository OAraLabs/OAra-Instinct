"""Act or abstain: a calibrated "no tool now" detector over daemon-computed facts.

At ``tool_choice``, some rounds need no tool: the model should answer. A
backend that forces a tool there is wrong whatever tool it picks. This
detector puts it first in the cascade:

- **"no tool now"** is a *decisive* abstain. The engine serves it, and the
  backends after it run only in shadow;
- **"defer"** is an ordinary abstain. The rules, and then the others, decide
  as before.

**Inputs are facts only, never content.** It reads:
- ``facts``: ``round``, ``trigger`` (who started the run) and ``goal_empty``;
- ``calls``: per earlier call in the run, tool, ok, exit, result size and
  truncated.

It never reads the goal text or the history. So it works unchanged for an
ephemeral session, whose content the daemon sends empty; that is why the
goal's emptiness must arrive as a fact.

It is a logistic regression: one weight per feature, fitted on train. A
Platt calibrator fitted on validation makes the probability honest. Only a
calibrated detector gets a threshold, and the threshold is chosen on
validation. Inference is a dot product in pure Python; numpy is needed only
to fit.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any

from ._name import PACKAGE, VERSION
from .calibration import Pair, PlattCalibrator
from .types import Answer, CallFact, DecisionPoint, DecisionRequest, ModelId

FEATURE_VERSION = "act-features/1"
#: The tools whose "it was the last call" gets its own weight.
TOOLS = ("bash", "edit_file", "read_file", "write_file", "task_create", "memory")
#: Result-size bucket edges, in characters.
SIZE_EDGES = (0, 200, 2_000, 20_000)


def _tri(value: bool | None) -> list[float]:
    return [float(value is True), float(value is False), float(value is None)]


def _size(chars: int | None) -> list[float]:
    if chars is None:
        return [0.0] * (len(SIZE_EDGES) + 1) + [1.0]
    bucket = sum(chars > edge for edge in SIZE_EDGES)
    return [float(i == bucket) for i in range(len(SIZE_EDGES) + 1)] + [0.0]


def features(request: DecisionRequest, *, use_facts: bool = True) -> list[float]:
    """Structure and result facts only. Never ``request.goal`` or ``history``."""
    calls = request.calls
    last = calls[-1] if calls else None
    round_ = request.facts.get("round")
    rounds = float(round_) if isinstance(round_, int) and not isinstance(round_, bool) else 0.0
    trigger = request.facts.get("trigger")
    out = [
        1.0,
        math.log1p(max(rounds, 0.0)),
        math.log1p(len(calls)),
        float(request.facts.get("goal_empty") is True),
        float(isinstance(trigger, str) and trigger != "user"),
        float(last is None),
        *[float(last is not None and last.tool == t) for t in TOOLS],
        *_tri(last.ok if last else None),
    ]
    if use_facts:
        fact = last or CallFact("none")
        out += [*_tri(fact.exit_nonzero), *_size(fact.result_chars), *_tri(fact.truncated)]
    return out


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


class ActOrAbstain:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    def __init__(
        self,
        weights: Sequence[float],
        *,
        use_facts: bool = True,
        calibrator: PlattCalibrator | None = None,
        threshold: float | None = None,
    ) -> None:
        if threshold is not None and calibrator is None:
            raise ValueError(
                "a threshold needs a calibrator fitted on validation: a threshold on an "
                "uncalibrated number is a false gate"
            )
        expected = len(features(_EMPTY, use_facts=use_facts))
        if len(weights) != expected:
            raise ValueError(f"expected {expected} weights, got {len(weights)}")
        self.weights = tuple(float(w) for w in weights)
        self.use_facts = use_facts
        self.calibrator = calibrator
        self.threshold = threshold
        spec = json.dumps(
            {
                "w": [round(w, 9) for w in self.weights],
                "facts": use_facts,
                "features": FEATURE_VERSION,
            },
            sort_keys=True,
        )
        version = f"{VERSION}+{FEATURE_VERSION}+w.{hashlib.sha256(spec.encode()).hexdigest()[:10]}"
        if calibrator is not None:
            version += f"+cal.{calibrator.digest}"
        if threshold is not None:
            version += f"+t{threshold:g}"
        self._model = ModelId(f"{PACKAGE}.act-or-abstain", version)

    @property
    def model(self) -> ModelId:
        return self._model

    def raw_probability(self, request: DecisionRequest) -> float:
        x = features(request, use_facts=self.use_facts)
        return _sigmoid(sum(w * v for w, v in zip(self.weights, x, strict=True)))

    def probability(self, request: DecisionRequest) -> float:
        """P(no tool is right now); calibrated when a calibrator is set."""
        p = self.raw_probability(request)
        return self.calibrator(p) if self.calibrator is not None else p

    def answer(self, request: DecisionRequest) -> Answer:
        if self.threshold is None:
            return Answer.abstain("act.defer")
        p = self.probability(request)
        if p >= self.threshold:
            return Answer.abstain("act.no_tool_now", p, calibrated=True, decisive=True)
        return Answer.abstain("act.defer")

    def with_calibration(self, calibrator: PlattCalibrator, threshold: float) -> ActOrAbstain:
        return ActOrAbstain(
            self.weights, use_facts=self.use_facts, calibrator=calibrator, threshold=threshold
        )

    @classmethod
    def fit(
        cls,
        requests: Sequence[DecisionRequest],
        none_correct: Sequence[bool],
        *,
        use_facts: bool = True,
        l2: float = 1.0,
    ) -> ActOrAbstain:
        """Logistic regression by Newton's method; the intercept is not penalised."""
        import numpy as np

        x = np.array([features(r, use_facts=use_facts) for r in requests], dtype=np.float64)
        y = np.array([float(v) for v in none_correct])
        w = np.zeros(x.shape[1])
        penalty = np.full(x.shape[1], l2)
        penalty[0] = 0.0
        for _ in range(50):
            p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
            grad = x.T @ (p - y) + penalty * w
            hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-9)
            step = np.linalg.solve(hess, grad)
            w -= step
            if float(np.abs(step).max()) < 1e-8:
                break
        return cls([float(v) for v in w], use_facts=use_facts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": FEATURE_VERSION,
            "weights": list(self.weights),
            "use_facts": self.use_facts,
            "calibrator": None
            if self.calibrator is None
            else {"a": self.calibrator.a, "b": self.calibrator.b, "n": self.calibrator.n},
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ActOrAbstain:
        if data.get("features") != FEATURE_VERSION:
            raise ValueError(f"saved for {data.get('features')!r}, this is {FEATURE_VERSION}")
        cal = data.get("calibrator")
        return cls(
            data["weights"],
            use_facts=bool(data["use_facts"]),
            calibrator=None if cal is None else PlattCalibrator(cal["a"], cal["b"], cal["n"]),
            threshold=data.get("threshold"),
        )


_EMPTY = DecisionRequest(point=DecisionPoint.TOOL_CHOICE, table_id="-", options=())


def standalone_pairs(
    detector: ActOrAbstain,
    requests: Sequence[DecisionRequest],
    none_correct: Sequence[bool],
    *,
    calibrated: bool = True,
) -> list[Pair]:
    """(p, right): the detector judged as a "no tool now" call on its own.

    Abstaining where some tool was right counts as wrong. This is the
    conservative rule: it assumes whatever comes after would have been right.
    """
    get = detector.probability if calibrated else detector.raw_probability
    return [(get(r), bool(y)) for r, y in zip(requests, none_correct, strict=True)]


def cascade_pairs(
    detector: ActOrAbstain,
    requests: Sequence[DecisionRequest],
    downstream_right: Sequence[bool | None],
    *,
    calibrated: bool = True,
) -> list[Pair]:
    """(p, gain): abstaining is worth +1 where the downstream would be wrong.

    It is worth -1 where the downstream would be right, and nothing where the
    downstream would abstain anyway, so those rows are left out.
    ``choose_threshold`` on these pairs maximises the cascade's right minus
    wrong.
    """
    get = detector.probability if calibrated else detector.raw_probability
    return [
        (get(r), not right)
        for r, right in zip(requests, downstream_right, strict=True)
        if right is not None
    ]
