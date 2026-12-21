"""The done-signal probe: does a fact about earlier results say "no tool now"?"""

from __future__ import annotations

import random

import pytest

from instinct.corpus.export import Prior, Row
from instinct.eval.harness import items_from_rows
from instinct.eval.probe import auroc, average_precision, done_signal_probe

CATALOG = [{"id": "bash", "description": "Run"}, {"id": "read_file", "description": "Read"}]


def _row(i: int, split: str, done: bool) -> Row:
    # The only thing that separates "done" rows: the last result was short.
    # Tools, ok flags and rounds are drawn the same way for both.
    rng = random.Random(i)
    prior: list[Prior] = [
        {
            "tool": rng.choice(["bash", "read_file"]),
            "ok": True,
            "exit_nonzero": None,
            "result_chars": rng.randint(5000, 9000),
            "truncated": False,
        }
        for _ in range(rng.randint(1, 4))
    ]
    prior[-1]["result_chars"] = rng.randint(1, 50) if done else rng.randint(5000, 9000)
    return {
        "kind": "row",
        "id": f"r{i}",
        "split": split,  # type: ignore[typeddict-item]
        "turn_ts": float(i),
        "session": "s",
        "surface": "beacon",
        "turn": f"t{i}",
        "round": len(prior),
        "goal": "g",
        "goal_chars": 1,
        "trigger": "user",
        "prior": prior,
        "model": "m",
        "chosen": [] if done else ["bash"],
        "correct": [] if done else ["bash"],
        "none_correct": done,
        "labeled": True,
        "outcomes": [],
    }


def _items(split: str, n: int, offset: int) -> list:  # type: ignore[type-arg]
    rows = [_row(offset + i, split, done=i % 3 == 0) for i in range(n)]
    return items_from_rows(rows, CATALOG, split)


def test_the_probe_finds_a_signal_only_the_facts_carry() -> None:
    train, test = _items("train", 300, 0), _items("test", 150, 1000)
    with_facts = done_signal_probe(train, test, facts=True)
    without = done_signal_probe(train, test, facts=False)
    assert with_facts["auroc"] > 0.95
    assert 0.35 < without["auroc"] < 0.65
    assert with_facts["base_rate"] == pytest.approx(50 / 150)


def test_auroc_and_average_precision_on_known_cases() -> None:
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) == 0.0
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]) == 0.5
    assert average_precision([0.9, 0.8, 0.2, 0.1], [1, 0, 1, 0]) == pytest.approx((1 + 2 / 3) / 2)
