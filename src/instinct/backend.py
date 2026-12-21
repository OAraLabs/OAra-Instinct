"""The adapter seam: one Protocol, so backends are interchangeable.

Rules, the embeddings baseline and a future Laya adapter all sit behind
:class:`Backend`. The engine never needs to know which one it is talking to;
it only needs a name and version to record, the points the backend answers,
and an :class:`~.types.Answer`.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .types import Answer, DecisionPoint, DecisionRequest, ModelId


@runtime_checkable
class Backend(Protocol):
    """Picks one option id from a bounded table, or abstains.

    Contract, in the order the engine relies on it:

    - ``model`` names the backend and pins its version. The version must
      change whenever what it would answer can change (rules, weights,
      fitted index), because every decision is recorded against it.
    - ``points`` lists the decision points it answers. It is never called
      for any other; the engine abstains on its behalf.
    - ``answer`` returns an id from ``request.options`` or ``abstain``. It
      must not raise for ordinary inputs, but the engine does not trust
      that: an exception or an id outside the table becomes an abstain.
    """

    points: frozenset[DecisionPoint]

    @property
    def model(self) -> ModelId: ...

    def answer(self, request: DecisionRequest) -> Answer: ...
