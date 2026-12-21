"""The engine: additive by construction, with shadow measurement on every call.

Backends run in a fixed order. The first one that answers decides; the rest
act only where every backend before them abstained. A *decisive* abstain
("no option is right here") also decides: it is served, and the search stops. That is the same rule
the daemon applies to this pillar itself (hooks/1.0 section 6.2), one level
down: deterministic rules first, the classifier only where they abstain.

Every backend is consulted on every call, including the ones after the
answer. Those later calls are **shadow**: measured and recorded, never used.
That is how a classifier's quality is known everywhere, not just in the
region the rules leave to it.

``Outcome.latency_ms`` covers only the path to the served decision. The
shadow tail runs after it here; in the daemon adapter it must run after the
reply has been sent, so it never costs the turn anything.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ._name import PACKAGE
from .backend import Backend
from .types import ABSTAIN, Answer, Decision, DecisionRequest, InvalidAnswer

log = logging.getLogger(f"{PACKAGE}.engine")

Clock = Callable[[], int]


@dataclass(frozen=True, slots=True)
class Outcome:
    """The served decision, plus every backend's own decision in order."""

    decision: Decision
    consulted: tuple[Decision, ...]
    #: Time to the served decision, shadow tail excluded, in milliseconds.
    latency_ms: float

    def record(self, request: DecisionRequest) -> dict[str, Any]:
        """A content-free row. No goal, no history, no option descriptions."""
        return {
            "point": request.point.value,
            "table_id": request.table_id,
            "n_options": len(request.options),
            "latency_ms": self.latency_ms,
            "decision": self.decision.record(),
            "consulted": [d.record() for d in self.consulted],
        }


class Recorder(Protocol):
    def record(self, row: dict[str, Any]) -> None: ...


class MemoryRecorder:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def record(self, row: dict[str, Any]) -> None:
        self.rows.append(row)


class JsonlRecorder:
    """Appends one JSON line per call. The rows carry no conversation content."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def record(self, row: dict[str, Any]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")


class Engine:
    def __init__(
        self,
        backends: Sequence[Backend],
        *,
        recorder: Recorder | None = None,
        clock: Clock = time.perf_counter_ns,
    ) -> None:
        if not backends:
            raise ValueError("an engine needs at least one backend")
        self._backends = tuple(backends)
        self._recorder = recorder
        self._clock = clock

    @property
    def backends(self) -> tuple[Backend, ...]:
        return self._backends

    def decide(self, request: DecisionRequest) -> Outcome:
        started = self._clock()
        consulted: list[Decision] = []
        served: Decision | None = None
        served_at = started
        for backend in self._backends:
            decision = self._consult(backend, request)
            consulted.append(decision)
            if served is None and (not decision.abstain or decision.decisive):
                served, served_at = decision, self._clock()
        if served is None:
            # Everyone abstained. The last reason says why the final say was no.
            served, served_at = consulted[-1], self._clock()
        outcome = Outcome(served, tuple(consulted), _ms(served_at - started))
        if self._recorder is not None:
            try:
                self._recorder.record(outcome.record(request))
            except Exception:
                log.warning("decision recorder failed", exc_info=True)
        return outcome

    def _consult(self, backend: Backend, request: DecisionRequest) -> Decision:
        start = self._clock()
        if request.point not in backend.points:
            answer = Answer.abstain("unsupported_point")
        else:
            answer = self._answer(backend, request)
        return Decision(
            point=request.point,
            table_id=request.table_id,
            choice=answer.choice,
            confidence=answer.confidence,
            reason=answer.reason,
            model=backend.model,
            latency_ms=_ms(self._clock() - start),
            calibrated=answer.calibrated,
            decisive=answer.decisive,
        )

    @staticmethod
    def _answer(backend: Backend, request: DecisionRequest) -> Answer:
        name = backend.model.name
        try:
            answer = backend.answer(request)
        except InvalidAnswer:
            log.warning("backend %s produced an invalid answer", name)
            return Answer.abstain("invalid_answer")
        except Exception as exc:
            # Type only: an exception message can quote the goal.
            log.warning("backend %s raised %s", name, type(exc).__name__)
            return Answer.abstain("backend_error")
        if not isinstance(answer, Answer):
            log.warning("backend %s returned %s, not an Answer", name, type(answer).__name__)
            return Answer.abstain("invalid_answer")
        if answer.choice != ABSTAIN and not request.accepts(answer.choice):
            # The daemon would reject it as a protocol violation (hooks/1.0
            # section 6.1). Never pass one on; abstain and let the next try.
            log.warning("backend %s chose an id outside the table", name)
            return Answer.abstain("invalid_choice")
        return answer


def _ms(ns: int) -> float:
    return ns / 1_000_000
