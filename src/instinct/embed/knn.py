"""The embeddings baseline: k nearest neighbours over a local encoder.

Each training row is rendered to text (the run's structure first, then the
goal) and embedded once. A request is embedded per call, never cached, so
the measured latency is the real one. The k most similar rows vote with
weights ``exp((sim - best) / temperature)``. The winner's share of the vote
is the raw confidence. It is **not calibrated**: wrap the backend in
``calibration.Calibrated`` before thresholding it.

"None correct" rows train an explicit ``abstain`` class, so the backend can
learn to abstain, not just be forced to by a threshold.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .._name import PACKAGE
from ..render import call_text
from ..types import ABSTAIN, Answer, DecisionPoint, DecisionRequest, ModelId

#: How many earlier calls in the run the text shows, most recent last.
PRIOR_SHOWN = 8


class Encoder(Protocol):
    model_id: str

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]: ...


def render(request: DecisionRequest) -> str:
    """Structure first, so tokenizer truncation cuts the goal, not the context.

    Earlier calls come from the typed call facts when the request has them,
    else from the history strings.
    """
    if request.calls:
        prior = ", ".join(call_text(c) for c in request.calls[-PRIOR_SHOWN:])
    else:
        prior = ", ".join(h.replace(":", " ") for h in request.history[-PRIOR_SHOWN:])
    round_ = request.facts.get("round", len(request.history))
    return f"round {round_}; after: {prior or 'nothing'}\n{request.goal}"


class KnnBackend:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    def __init__(self, encoder: Encoder, *, k: int = 15, temperature: float = 0.05) -> None:
        self._encoder = encoder
        self._k = k
        self._temperature = temperature
        self._vectors: NDArray[np.float32] | None = None
        self._labels: list[str] = []
        self._model = self._model_id("unfitted")

    def _model_id(self, index: str) -> ModelId:
        return ModelId(
            f"{PACKAGE}.embed-knn",
            f"{self._encoder.model_id}+k{self._k}+T{self._temperature:g}+idx.{index}",
        )

    @property
    def model(self) -> ModelId:
        return self._model

    def fit(self, examples: Sequence[tuple[DecisionRequest, str]], batch: int = 64) -> None:
        """Remember (request, label) pairs. A label is an option id or ``abstain``."""
        if not examples:
            raise ValueError("can't fit on an empty training set")
        texts = [render(request) for request, _ in examples]
        parts = [self._encoder.encode(texts[i : i + batch]) for i in range(0, len(texts), batch)]
        self._vectors = np.vstack(parts).astype(np.float32)
        self._labels = [label for _, label in examples]
        digest = hashlib.sha256()
        for text, label in zip(texts, self._labels, strict=True):
            digest.update(f"{label}\x00{text}\x01".encode())
        self._model = self._model_id(digest.hexdigest()[:12])

    def answer(self, request: DecisionRequest) -> Answer:
        if self._vectors is None:
            return Answer.abstain("knn.unfitted")
        query = self._encoder.encode([render(request)])[0]
        sims = self._vectors @ query
        k = min(self._k, len(self._labels))
        top = np.argpartition(-sims, k - 1)[:k]
        best = float(sims[top].max())
        votes: dict[str, float] = {}
        for i in top:
            weight = float(np.exp((float(sims[i]) - best) / self._temperature))
            votes[self._labels[i]] = votes.get(self._labels[i], 0.0) + weight
        winner = max(votes, key=lambda label: votes[label])
        share = min(1.0, max(0.0, votes[winner] / sum(votes.values())))
        if winner == ABSTAIN:
            return Answer.abstain("knn.none_correct", share)
        if not request.accepts(winner):
            return Answer.abstain("knn.not_in_table", share)
        return Answer(winner, share, "knn.vote")
