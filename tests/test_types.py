"""The decision interface: typed request in, decision out, hooks/1.0 on the wire."""

from __future__ import annotations

import math

import pytest

from instinct.types import (
    ABSTAIN,
    Answer,
    Decision,
    DecisionPoint,
    DecisionRequest,
    InvalidAnswer,
    InvalidRequest,
    ModelId,
    Option,
)

# The example in docs/contracts/hooks.md section 6.1 of Prometheus, verbatim.
HOOKS_REQUEST = {
    "point": "route",
    "table_id": "rt-7c1",
    "goal": "…",
    "options": [
        {"id": "primary", "description": "Local model on the primary backend"},
        {"id": "coder", "description": "Local coding model on the `coder` backend"},
    ],
    "history": [],
    "default": {
        "status": "abstained",
        "reason": "no override, escalation, smart-routing or task rule matched",
    },
}


def _request(**overrides: object) -> DecisionRequest:
    fields: dict[str, object] = {
        "point": DecisionPoint.TOOL_CHOICE,
        "table_id": "t-1",
        "options": (Option("bash", "Run a shell command"), Option("read_file", "Read a file")),
    }
    fields.update(overrides)
    return DecisionRequest(**fields)  # type: ignore[arg-type]


def test_abstain_is_spelled_like_prometheus() -> None:
    # computer/types.py CANDIDATE_ABSTAIN, and hooks/1.0 section 6.1.
    assert ABSTAIN == "abstain"


def test_every_decision_point_has_an_abstain_answer() -> None:
    for point in DecisionPoint:
        request = _request(point=point)
        answer = Answer.abstain("no_match")
        assert answer.choice == ABSTAIN
        assert request.accepts(answer.choice)


@pytest.mark.parametrize("bad_id", ["", ABSTAIN])
def test_option_rejects_empty_and_reserved_ids(bad_id: str) -> None:
    with pytest.raises(InvalidRequest):
        Option(bad_id, "x")


def test_request_rejects_duplicate_option_ids() -> None:
    with pytest.raises(InvalidRequest, match="duplicate"):
        _request(options=(Option("bash"), Option("bash")))


def test_request_rejects_empty_table_id() -> None:
    with pytest.raises(InvalidRequest):
        _request(table_id="")


def test_request_coerces_point_names_and_rejects_unknown_points() -> None:
    assert _request(point="route").point is DecisionPoint.ROUTE
    with pytest.raises(InvalidRequest):
        _request(point="tool_name")  # hooks/1.0 decision 9: no such point in v1


def test_request_accepts_only_table_ids_and_abstain() -> None:
    request = _request()
    assert request.accepts("bash")
    assert request.accepts(ABSTAIN)
    assert not request.accepts("write_file")
    assert not request.accepts("")


def test_from_hooks_reads_the_contract_example() -> None:
    request = DecisionRequest.from_hooks(HOOKS_REQUEST)
    assert request.point is DecisionPoint.ROUTE
    assert request.table_id == "rt-7c1"
    assert [o.id for o in request.options] == ["primary", "coder"]
    assert request.goal == "…"
    assert request.history == ()
    assert request.default_reason == HOOKS_REQUEST["default"]["reason"]  # type: ignore[index]


def test_from_hooks_ignores_unknown_keys_for_minor_versions() -> None:
    # hooks/1.0 section 12: an additive change is a minor version. A pillar that
    # refused unknown request keys would break on the first one.
    request = DecisionRequest.from_hooks({**HOOKS_REQUEST, "added_in_1_1": True})
    assert request.table_id == "rt-7c1"


@pytest.mark.parametrize("missing", ["point", "table_id", "options"])
def test_from_hooks_requires_the_shape(missing: str) -> None:
    payload = {k: v for k, v in HOOKS_REQUEST.items() if k != missing}
    with pytest.raises(InvalidRequest):
        DecisionRequest.from_hooks(payload)


@pytest.mark.parametrize("confidence", [-0.01, 1.01, math.nan, math.inf])
def test_answer_rejects_confidence_outside_unit_interval(confidence: float) -> None:
    with pytest.raises(InvalidAnswer):
        Answer("bash", confidence, "rules.named")


@pytest.mark.parametrize("reason", ["", "Has Spaces", "free text, not a code", "x" * 65])
def test_answer_reason_is_a_short_code_not_text(reason: str) -> None:
    # hook_calls stores reason_code, "a short code, not free text" (section 13).
    with pytest.raises(InvalidAnswer):
        Answer("bash", 0.5, reason)


def test_answer_rejects_empty_choice() -> None:
    with pytest.raises(InvalidAnswer):
        Answer("", 0.5, "x")


def _decision(choice: str = "bash", confidence: float | None = 0.82) -> Decision:
    return Decision(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t-1",
        choice=choice,
        confidence=confidence,
        reason="rules.named",
        model=ModelId("pkg.rules", "0.1.0+abc"),
        latency_ms=1.5,
    )


def test_decision_abstain_flag_follows_the_choice() -> None:
    assert not _decision("bash").abstain
    assert _decision(ABSTAIN).abstain


def test_decision_to_hooks_is_exactly_the_contract_shape() -> None:
    wire = _decision().to_hooks()
    assert wire == {
        "point": "tool_choice",
        "table_id": "t-1",
        "choice": "bash",
        "confidence": 0.82,
        "backend": {"name": "pkg.rules", "version": "0.1.0+abc"},
    }


def test_decision_record_carries_name_version_reason_latency_and_abstain() -> None:
    record = _decision(ABSTAIN, None).record()
    assert record["abstain"] is True
    assert record["model"] == {"name": "pkg.rules", "version": "0.1.0+abc"}
    assert record["reason"] == "rules.named"
    assert record["latency_ms"] == 1.5
    assert record["calibrated"] is False


def test_call_facts_are_typed_daemon_values_not_content() -> None:
    from instinct.types import CallFact

    fact = CallFact("bash", ok=False, exit_nonzero=True, result_chars=530, truncated=False)
    request = _request(calls=(fact, CallFact("read_file", ok=True)))
    assert request.calls[0].exit_nonzero is True
    assert request.calls[1].result_chars is None  # not recorded is None, never a guess
    with pytest.raises(InvalidRequest):
        CallFact("")
    with pytest.raises(InvalidRequest):
        CallFact("bash", result_chars=-1)


def test_from_hooks_reads_optional_call_facts() -> None:
    payload = {
        **HOOKS_REQUEST,
        "calls": [
            {
                "tool": "bash",
                "ok": True,
                "exit_nonzero": False,
                "result_chars": 12,
                "truncated": False,
                "result_text": "never read",
            }
        ],
    }
    request = DecisionRequest.from_hooks(payload)
    assert [(c.tool, c.ok, c.exit_nonzero, c.result_chars, c.truncated) for c in request.calls] == [
        ("bash", True, False, 12, False)
    ]
    assert not hasattr(request.calls[0], "result_text")


def test_a_decisive_abstain_is_only_ever_an_abstain() -> None:
    answer = Answer.abstain("act.no_tool_now", 0.8, calibrated=True, decisive=True)
    assert answer.decisive
    assert not Answer.abstain("act.defer").decisive
    with pytest.raises(InvalidAnswer, match="decisive"):
        Answer("bash", 0.9, "x", decisive=True)
