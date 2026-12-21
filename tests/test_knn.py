"""The embeddings kNN backend, driven by a fake encoder (no model needed)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from instinct._name import PACKAGE
from instinct.embed.knn import KnnBackend, render
from instinct.types import ABSTAIN, CallFact, DecisionPoint, DecisionRequest, Option

OPTIONS = (Option("tool:bash", "Run"), Option("tool:read_file", "Read"))


class BagOfWords:
    """Deterministic stand-in: hashed word counts, L2-normalised."""

    model_id = "fake/bag-of-words@0"

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.calls += 1
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in text.lower().split():
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        normalised: NDArray[np.float32] = (out / np.maximum(norms, 1e-9)).astype(np.float32)
        return normalised


def _request(
    goal: str, history: tuple[str, ...] = (), options: tuple[Option, ...] = OPTIONS
) -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=options,
        goal=goal,
        history=history,
        facts={"round": len(history)},
    )


def _fitted(k: int = 3) -> KnnBackend:
    backend = KnnBackend(BagOfWords(), k=k)
    backend.fit(
        [
            (_request("run the tests with pytest"), "tool:bash"),
            (_request("run pytest again"), "tool:bash"),
            (_request("open the config file and read it"), "tool:read_file"),
            (_request("read the config file"), "tool:read_file"),
            (_request("thanks, that is all"), ABSTAIN),
            (_request("thanks a lot, bye"), ABSTAIN),
        ]
    )
    return backend


def test_render_puts_structure_first_so_truncation_keeps_it() -> None:
    text = render(_request("x " * 1000, ("bash:ok", "read_file:err")))
    assert text.startswith("round 2; after: bash ok, read_file err\n")


def test_nearest_neighbours_vote() -> None:
    backend = _fitted()
    answer = backend.answer(_request("please run pytest"))
    assert answer.choice == "tool:bash"
    assert answer.reason == "knn.vote"
    assert answer.confidence is not None
    assert 0.0 <= answer.confidence <= 1.0
    assert not answer.calibrated


def test_the_abstain_class_is_learned_from_none_correct_rows() -> None:
    answer = _fitted().answer(_request("thanks, bye"))
    assert answer.choice == ABSTAIN
    assert answer.reason == "knn.none_correct"


def test_a_winner_outside_the_table_abstains() -> None:
    only_bash = (Option("tool:bash", "Run"),)
    answer = _fitted().answer(_request("read the config file", options=only_bash))
    assert answer.choice == ABSTAIN
    assert answer.reason == "knn.not_in_table"


def test_unfitted_backend_abstains() -> None:
    assert KnnBackend(BagOfWords()).answer(_request("run")).reason == "knn.unfitted"


def test_every_call_encodes_nothing_is_cached() -> None:
    encoder = BagOfWords()
    backend = KnnBackend(encoder, k=1)
    backend.fit([(_request("a"), "tool:bash")])
    before = encoder.calls
    backend.answer(_request("a"))
    backend.answer(_request("a"))
    assert encoder.calls == before + 2  # measured latency is the real latency


def test_name_and_version_pin_the_encoder_k_and_the_fitted_index() -> None:
    a = _fitted(k=3)
    b = _fitted(k=5)
    c = KnnBackend(BagOfWords(), k=3)
    c.fit([(_request("something else"), "tool:bash")])
    assert a.model.name == f"{PACKAGE}.embed-knn"
    assert "fake/bag-of-words@0" in a.model.version
    assert len({a.model.version, b.model.version, c.model.version}) == 3
    assert _fitted(k=3).model == a.model


def test_only_answers_tool_choice() -> None:
    assert _fitted().points == frozenset({DecisionPoint.TOOL_CHOICE})


def test_fit_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="empty"):
        KnnBackend(BagOfWords()).fit([])


def test_render_shows_call_facts_when_the_request_carries_them() -> None:
    request = DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=OPTIONS,
        goal="g",
        calls=(
            CallFact("bash", ok=False, exit_nonzero=True, result_chars=5400, truncated=True),
            CallFact("read_file", ok=True, result_chars=0),
        ),
        facts={"round": 2},
    )
    assert render(request) == (
        "round 2; after: bash err exit!=0 long result truncated, read_file ok empty result\ng"
    )
