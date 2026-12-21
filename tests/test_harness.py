"""The eval harness: any backend, scored on held-out rows, split by none-correct."""

from __future__ import annotations

import pytest

from instinct.corpus.export import Row
from instinct.eval.harness import (
    Item,
    Scored,
    items_from_rows,
    percentile,
    score,
    summarize,
)
from instinct.types import ABSTAIN, Answer, CallFact, DecisionPoint, DecisionRequest, ModelId

CATALOG = [
    {"id": "bash", "description": "Run a shell command"},
    {"id": "read_file", "description": "Read a file"},
]


def _row(
    *,
    split: str = "test",
    correct: list[str] | None = None,
    none_correct: bool = False,
    labeled: bool = True,
    rid: str = "r",
) -> Row:
    correct = correct or []
    return {
        "kind": "row",
        "id": rid,
        "split": split,  # type: ignore[typeddict-item]
        "turn_ts": 1.0,
        "session": "s",
        "surface": "beacon",
        "turn": "t",
        "round": 2,
        "goal": "check the logs",
        "goal_chars": 14,
        "trigger": "user",
        "prior": [{"tool": "bash", "ok": True}, {"tool": "read_file", "ok": False}],
        "model": "m",
        "chosen": correct,
        "correct": correct,
        "none_correct": none_correct,
        "labeled": labeled,
        "outcomes": [],
    }


def test_items_are_labeled_rows_of_one_split_with_tool_option_ids() -> None:
    rows = [
        _row(correct=["bash"], rid="a"),
        _row(none_correct=True, rid="b"),
        _row(labeled=False, rid="c"),
        _row(split="train", correct=["bash"], rid="d"),
    ]
    items = items_from_rows(rows, CATALOG, "test")
    assert [i.row_id for i in items] == ["a", "b"]
    first = items[0]
    # hooks/1.0 section 6.3: tool_choice option ids are tool:<name>.
    assert [o.id for o in first.request.options] == ["tool:bash", "tool:read_file"]
    assert first.correct == frozenset({"tool:bash"})
    assert first.request.point is DecisionPoint.TOOL_CHOICE
    assert first.request.goal == "check the logs"
    assert first.request.history == ("bash:ok", "read_file:err")
    assert first.request.facts["round"] == 2
    assert items[1].none_correct
    assert items[1].correct == frozenset()
    # One table for the whole slice, named by its contents.
    assert len({i.request.table_id for i in items}) == 1


def _scored(
    choice: str, correct: set[str], *, none_correct: bool = False, conf: float = 0.5
) -> Scored:
    return Scored(
        row_id="x",
        none_correct=none_correct,
        choice=choice,
        confidence=conf,
        calibrated=False,
        right=None if choice == ABSTAIN else choice in correct,
        latency_ms=1.0,
    )


def test_summary_splits_everything_by_none_correct() -> None:
    scored = [
        _scored("tool:bash", {"tool:bash"}, conf=0.9),  # right
        _scored("tool:bash", {"tool:read_file"}, conf=0.8),  # wrong
        _scored(ABSTAIN, {"tool:bash"}),  # abstained where a tool was right
        _scored("tool:bash", set(), none_correct=True, conf=0.7),  # wrong: nothing was right
        _scored(ABSTAIN, set(), none_correct=True),  # the right abstain
        _scored(ABSTAIN, set(), none_correct=True),  # the right abstain
    ]
    summary = summarize(scored)
    everything, some, none = summary["all"], summary["has_correct"], summary["none_correct"]
    assert (everything["n"], some["n"], none["n"]) == (6, 3, 3)
    assert everything["answered"] == 3
    assert everything["accuracy_answered"] == pytest.approx(1 / 3)
    assert everything["abstain_rate"] == pytest.approx(0.5)
    assert some["accuracy_answered"] == pytest.approx(0.5)
    assert none["accuracy_answered"] == 0.0  # any answer on a none-correct row is wrong
    assert none["abstain_rate"] == pytest.approx(2 / 3)
    # Abstain correctness: 3 abstains, 2 of them on none-correct rows;
    # 3 none-correct rows, 2 of them abstained on.
    assert summary["abstain"]["precision"] == pytest.approx(2 / 3)
    assert summary["abstain"]["recall"] == pytest.approx(2 / 3)
    # Right answers plus right abstains, over every row.
    assert everything["decision_accuracy"] == pytest.approx(3 / 6)


def test_summary_carries_calibration_on_answered_rows() -> None:
    scored = [_scored("tool:bash", {"tool:bash"}, conf=0.9)] * 3 + [
        _scored("tool:bash", set(), conf=0.9)
    ]
    summary = summarize(scored)
    assert summary["calibration"]["ece"] == pytest.approx(abs(0.9 - 0.75))
    assert summary["calibration"]["n"] == 4
    assert sum(b["n"] for b in summary["calibration"]["bins"]) == 4


def test_percentile_is_nearest_rank() -> None:
    values = [float(v) for v in range(1, 101)]
    assert percentile(values, 0.5) == 50.0
    assert percentile(values, 0.95) == 95.0
    assert percentile([], 0.5) is None


class Constant:
    points = frozenset({DecisionPoint.TOOL_CHOICE})

    @property
    def model(self) -> ModelId:
        return ModelId("const", "1")

    def answer(self, request: DecisionRequest) -> Answer:
        return Answer("tool:bash", 0.8, "const")


def test_score_runs_a_backend_through_the_engine_and_times_every_call() -> None:
    items: list[Item] = items_from_rows(
        [_row(correct=["bash"], rid="a"), _row(none_correct=True, rid="b")], CATALOG, "test"
    )
    result = score([Constant()], items)
    assert [s.right for s in result.scored] == [True, False]
    assert all(s.latency_ms >= 0 for s in result.scored)
    assert result.models == [{"name": "const", "version": "1"}]
    summary = summarize(result.scored)
    assert summary["latency_ms"]["p50"] is not None


def test_items_carry_call_facts_and_can_drop_them_for_the_ablation() -> None:
    row = _row(correct=["bash"], rid="a")
    row["prior"] = [
        {
            "tool": "bash",
            "ok": True,
            "exit_nonzero": False,
            "result_chars": 12,
            "truncated": False,
        },
    ]
    with_facts = items_from_rows([row], CATALOG, "test")[0]
    assert with_facts.request.calls == (
        CallFact("bash", ok=True, exit_nonzero=False, result_chars=12, truncated=False),
    )
    without = items_from_rows([row], CATALOG, "test", facts=False)[0]
    assert without.request.calls == (CallFact("bash", ok=True),)
    # Rows from a bundle made before facts existed read as "not recorded".
    old = items_from_rows([_row(correct=["bash"], rid="b")], CATALOG, "test")[0]
    assert old.request.calls[0] == CallFact("bash", ok=True)


def test_summary_counts_why_it_abstained_and_every_error() -> None:
    scored = [
        Scored("a", True, ABSTAIN, None, False, None, 1.0, reason="laya.none"),
        Scored("b", True, ABSTAIN, None, False, None, 1.0, reason="backend_error"),
        Scored("c", False, "tool:bash", 0.9, False, True, 1.0, reason="laya.choice"),
    ]
    summary = summarize(scored)
    assert summary["abstain"]["reasons"] == {"laya.none": 1, "backend_error": 1}
    # A failure is not a decision: it must be visible, not scored as a right abstain.
    assert summary["errors"] == 1


def test_shadow_breakdown_of_a_cascade() -> None:
    from instinct.eval.harness import shadow_breakdown

    class Abstains(Constant):
        def answer(self, request: DecisionRequest) -> Answer:
            return Answer.abstain("none")

    items = items_from_rows(
        [_row(correct=["bash"], rid="a"), _row(correct=["read_file"], rid="b")], CATALOG, "test"
    )
    result = score([Abstains(), Constant()], items)
    shadow = shadow_breakdown(result, items)
    assert shadow["rules_answered"] == 0
    assert shadow["classifier_served_answered"] == 2
    assert shadow["classifier_served_right"] == 1


def test_goal_emptiness_is_stated_as_a_fact() -> None:
    # A facts-only backend must not have to read content to know it.
    rows = [_row(correct=["bash"], rid="a"), _row(correct=["bash"], rid="b")]
    rows[1]["goal"] = ""
    items = items_from_rows(rows, CATALOG, "test")
    assert [i.request.facts["goal_empty"] for i in items] == [False, True]
