"""The baseline runner's pieces that don't need a model."""

from __future__ import annotations

from instinct._name import PACKAGE
from instinct.eval.baselines import Constant
from instinct.eval.harness import Scored, summarize
from instinct.eval.report import render_markdown
from instinct.types import ABSTAIN, DecisionPoint, DecisionRequest, Option


def _request(options: tuple[Option, ...]) -> DecisionRequest:
    return DecisionRequest(point=DecisionPoint.TOOL_CHOICE, table_id="t", options=options)


def test_constant_answers_its_choice_with_its_prior_and_names_both() -> None:
    backend = Constant("tool:bash", 0.79)
    answer = backend.answer(_request((Option("tool:bash"), Option("tool:grep"))))
    assert (answer.choice, answer.confidence) == ("tool:bash", 0.79)
    assert backend.model.name == f"{PACKAGE}.majority"
    assert "tool:bash" in backend.model.version
    assert backend.answer(_request((Option("tool:grep"),))).choice == ABSTAIN


def _summary() -> dict[str, object]:
    scored = [
        Scored("a", False, "tool:bash", 0.9, False, True, 1.0),
        Scored("b", True, "tool:bash", 0.9, False, False, 2.0),
        Scored("c", True, ABSTAIN, None, False, None, 3.0),
    ]
    return summarize(scored)


def test_markdown_splits_every_backend_by_none_correct() -> None:
    results = {
        "meta": {"note": "x"},
        "backends": {
            "rules": {
                "models": [{"name": "p.rules", "version": "1"}],
                "test": _summary(),
            }
        },
    }
    text = render_markdown(results)
    table = [
        line for line in text.splitlines() if line.startswith("| rules |") and line.count("|") > 10
    ]
    assert [line.split("|")[2].strip() for line in table] == ["all", "has_correct", "none_correct"]
    assert "p.rules 1" in text
    assert "Reliability" in text
