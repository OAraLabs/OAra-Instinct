"""The decision interface: a typed request in, a decision out.

The shape is Prometheus's ``hooks/1.0`` section 6.1, which is the ``Chooser``
shape of ``computer/chooser.py`` and ``computer/types.py``:

- open code builds the option table; a request carries ids and descriptions,
  never anything that could become an action;
- the answer is an option id or the reserved ``abstain``, a confidence in
  [0, 1] or null, and the name and version of what decided;
- abstaining is always a legal answer, at every decision point, because
  "none of these" is always a possible right answer.

Two types for the answer, on purpose. A backend returns an :class:`Answer`
(choice, confidence, reason code). The engine turns it into a
:class:`Decision`, stamping the point, the table id, the backend's name and
version and the measured latency. So a backend can't misreport which table
it answered, who it is, or how long it took.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final

#: The reserved "none of these" answer. Same spelling as Prometheus's
#: ``CANDIDATE_ABSTAIN``; the daemon maps it to the default's own fallback.
ABSTAIN: Final[str] = "abstain"
RESERVED_IDS: Final[frozenset[str]] = frozenset({ABSTAIN})

#: ``hook_calls.reason_code`` is "a short code, not free text" (hooks/1.0
#: section 13). A reason that could carry conversation content can't be one.
_REASON_CODE: Final = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")


class DecisionPoint(StrEnum):
    """The bounded decision points a fast-class pillar can answer."""

    #: ``turn_start``: pick a route where ``ModelRouter.route`` abstains.
    ROUTE = "route"
    #: ``before_model_call``: set one round's tool directive where the
    #: directive is ``auto`` and came from ``mode``.
    TOOL_CHOICE = "tool_choice"
    #: ``turn_start``: pick a relevant skill from the catalog or abstain.
    SKILL_SURFACE = "skill_surface"
    #: ``turn_start``: pick a relevant deferred tool from the catalog or abstain.
    TOOL_SURFACE = "tool_surface"
    #: ``pre_tool_use``: advisory indirect prompt-injection / tool guard.
    PRE_TOOL_GUARD = "pre_tool_guard"


#: A value the daemon computed from its own state (hooks/1.0 ``facts``).
Fact = str | int | float | bool | None


class InvalidRequest(ValueError):
    """The request doesn't have the decision shape."""


class InvalidAnswer(ValueError):
    """A backend produced something that isn't a legal answer."""


@dataclass(frozen=True, slots=True)
class Option:
    """One row of the option table open code built. Id and description only."""

    id: str
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise InvalidRequest("an option needs a non-empty id")
        if self.id in RESERVED_IDS:
            raise InvalidRequest(f"{self.id!r} is reserved and can't be an option id")


@dataclass(frozen=True, slots=True)
class CallFact:
    """One earlier call in this run, as FACTS open code computed.

    Never the result's text: that is untrusted content. A request carries, per
    earlier call, the tool, ok/error, the exit code where there is one, the
    result's size and whether it was truncated. A fact nobody recorded is None,
    never a guess.
    """

    tool: str
    ok: bool | None = None
    #: Zero vs non-zero only. In the corpus the value itself was never
    #: persisted (it lives in ToolResult.metadata); only bash has one.
    exit_nonzero: bool | None = None
    #: Characters of the result as the model received it, after open code's
    #: own truncation.
    result_chars: int | None = None
    #: Whether open code cut the result.
    truncated: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.tool, str) or not self.tool:
            raise InvalidRequest("a call fact needs a tool name")
        for name in ("ok", "exit_nonzero", "truncated"):
            if getattr(self, name) is not None and not isinstance(getattr(self, name), bool):
                raise InvalidRequest(f"{name} must be a bool or None")
        chars = self.result_chars
        if chars is not None and (
            isinstance(chars, bool) or not isinstance(chars, int) or chars < 0
        ):
            raise InvalidRequest("result_chars must be an int >= 0 or None")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> CallFact:
        """Known keys only. Anything else, result text included, is dropped."""
        return cls(
            tool=str(raw.get("tool") or ""),
            ok=raw.get("ok"),
            exit_nonzero=raw.get("exit_nonzero"),
            result_chars=raw.get("result_chars"),
            truncated=raw.get("truncated"),
        )


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """What a backend is asked. Built by open code, never from raw model output.

    ``goal`` and ``history`` are conversation content (untrusted, hooks/1.0
    section 4.2). ``facts`` are values the daemon computed itself.
    """

    point: DecisionPoint
    table_id: str
    options: tuple[Option, ...]
    goal: str = ""
    history: tuple[str, ...] = ()
    #: Earlier calls in this run, as daemon-computed facts (not content).
    calls: tuple[CallFact, ...] = ()
    facts: Mapping[str, Fact] = field(default_factory=dict, hash=False)
    #: Why the default abstained, as the daemon reported it.
    default_reason: str | None = None

    def __post_init__(self) -> None:
        try:
            point = DecisionPoint(self.point)
        except ValueError:
            raise InvalidRequest(f"unknown decision point {self.point!r}") from None
        object.__setattr__(self, "point", point)
        if not isinstance(self.table_id, str) or not self.table_id:
            raise InvalidRequest("a request needs a table_id")
        object.__setattr__(self, "options", tuple(self.options))
        object.__setattr__(self, "history", tuple(self.history))
        object.__setattr__(self, "calls", tuple(self.calls))
        ids = [option.id for option in self.options]
        if len(set(ids)) != len(ids):
            raise InvalidRequest("duplicate option ids in the table")

    @property
    def option_ids(self) -> frozenset[str]:
        return frozenset(option.id for option in self.options)

    def accepts(self, choice: str) -> bool:
        """True for an id in this table, or ``abstain``. Nothing else is legal."""
        return choice == ABSTAIN or choice in self.option_ids

    @classmethod
    def from_hooks(
        cls, payload: Mapping[str, Any], *, facts: Mapping[str, Fact] | None = None
    ) -> DecisionRequest:
        """Read a hooks/1.0 ``decision_request``.

        Unknown keys are ignored, not refused: section 12 makes an additive
        change a minor version, and a pillar that rejected new keys would
        break on the first one.
        """
        try:
            point = payload["point"]
            table_id = payload["table_id"]
            raw_options = payload["options"]
        except KeyError as missing:
            raise InvalidRequest(f"decision_request has no {missing.args[0]!r}") from None
        if not isinstance(raw_options, list):
            raise InvalidRequest("options must be a list")
        options = []
        for raw in raw_options:
            if not isinstance(raw, Mapping) or not isinstance(raw.get("id"), str):
                raise InvalidRequest("each option needs a string id")
            options.append(Option(raw["id"], str(raw.get("description") or "")))
        default = payload.get("default")
        default_reason = default.get("reason") if isinstance(default, Mapping) else None
        return cls(
            point=point,
            table_id=table_id,
            options=tuple(options),
            goal=str(payload.get("goal") or ""),
            history=tuple(str(item) for item in payload.get("history") or ()),
            calls=tuple(
                CallFact.from_dict(c) for c in payload.get("calls") or () if isinstance(c, Mapping)
            ),
            facts=dict(facts or {}),
            default_reason=default_reason if isinstance(default_reason, str) else None,
        )


def _check_confidence(confidence: float | None) -> None:
    if confidence is None:
        return
    if isinstance(confidence, bool) or not isinstance(confidence, int | float):
        raise InvalidAnswer(f"confidence must be a number or None, got {type(confidence)}")
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise InvalidAnswer("confidence must be a finite number in [0, 1]")


def _check_reason(reason: str) -> None:
    if not isinstance(reason, str) or not _REASON_CODE.fullmatch(reason):
        raise InvalidAnswer("reason must be a short code: [a-z0-9][a-z0-9_.:-]{0,63}")


@dataclass(frozen=True, slots=True)
class Answer:
    """What a backend returns. The engine makes it a :class:`Decision`.

    ``calibrated`` is True only when ``confidence`` went through a calibrator
    fitted on held-out data. A threshold on an uncalibrated number is a false
    gate, so nothing that thresholds accepts an answer without it.
    """

    choice: str
    confidence: float | None
    reason: str
    calibrated: bool = False
    #: For an abstain only. False: "no opinion, ask the next backend".
    #: True: "no option is right here". The engine serves it and stops looking;
    #: later backends still run, in shadow.
    decisive: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.choice, str) or not self.choice:
            raise InvalidAnswer("an answer needs a choice (an option id or 'abstain')")
        _check_confidence(self.confidence)
        _check_reason(self.reason)
        if self.decisive and self.choice != ABSTAIN:
            raise InvalidAnswer("only an abstain can be decisive")

    @property
    def is_abstain(self) -> bool:
        return self.choice == ABSTAIN

    @classmethod
    def abstain(
        cls,
        reason: str,
        confidence: float | None = None,
        *,
        calibrated: bool = False,
        decisive: bool = False,
    ) -> Answer:
        """The explicit "none of these" answer, with why."""
        return cls(ABSTAIN, confidence, reason, calibrated, decisive)


@dataclass(frozen=True, slots=True)
class ModelId:
    """Which model decided: recorded on every decision."""

    name: str
    version: str

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "version": self.version}


@dataclass(frozen=True, slots=True)
class Decision:
    """An answer, stamped by the engine with where it came from."""

    point: DecisionPoint
    table_id: str
    choice: str
    confidence: float | None
    reason: str
    model: ModelId
    #: Measured by the engine around the backend call, in milliseconds.
    latency_ms: float
    calibrated: bool = False
    decisive: bool = False

    @property
    def abstain(self) -> bool:
        return self.choice == ABSTAIN

    def to_hooks(self) -> dict[str, Any]:
        """The hooks/1.0 ``decision`` object. No text: section 4.4."""
        return {
            "point": self.point.value,
            "table_id": self.table_id,
            "choice": self.choice,
            "confidence": self.confidence,
            "backend": self.model.to_dict(),
        }

    def record(self) -> dict[str, Any]:
        """A content-free log row: what decided, what it said, how fast."""
        return {
            "point": self.point.value,
            "table_id": self.table_id,
            "choice": self.choice,
            "abstain": self.abstain,
            "confidence": self.confidence,
            "calibrated": self.calibrated,
            "decisive": self.decisive,
            "reason": self.reason,
            "model": self.model.to_dict(),
            "latency_ms": self.latency_ms,
        }
