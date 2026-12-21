"""Reference backends that exist only to put the baselines' numbers in context."""

from __future__ import annotations

from .._name import PACKAGE
from ..types import Answer, DecisionPoint, DecisionRequest, ModelId


class Constant:
    """Always the same option, with its training-set share as the confidence.

    The majority-class floor. On a corpus where one tool is most of the
    rows, it scores well on accuracy and is useless, which is why every
    table is split by none-correct.
    """

    points = frozenset(DecisionPoint)

    def __init__(self, choice: str, confidence: float) -> None:
        self._choice = choice
        self._confidence = confidence
        self._model = ModelId(f"{PACKAGE}.majority", f"{choice}@{confidence:.4f}")

    @property
    def model(self) -> ModelId:
        return self._model

    def answer(self, request: DecisionRequest) -> Answer:
        if not request.accepts(self._choice):
            return Answer.abstain("majority.not_in_table")
        return Answer(self._choice, self._confidence, "majority")
