"""A stub candidate: the proof that one file plus one registry line is enough.

It answers the first tool in the table with confidence 1/n. It is never
meant to be good; it shows the path a real adapter takes into the report.
"""

from __future__ import annotations

from typing import Final

from .._name import PACKAGE
from ..types import Answer, DecisionPoint, DecisionRequest, ModelId
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = False


class FirstOption:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    @property
    def model(self) -> ModelId:
        return ModelId(f"{PACKAGE}.stub", "1")

    def answer(self, request: DecisionRequest) -> Answer:
        if not request.options:
            return Answer.abstain("stub.empty")
        return Answer(request.options[0].id, 1 / len(request.options), "stub")


def build(ctx: Context) -> Candidate:
    return Candidate(
        "stub",
        FirstOption(),
        meta={"what": "first option in the table, 1/n", "training_data": "unknown: a stub"},
    )
