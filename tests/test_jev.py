"""The Jev client and backend, against a fake transport. No network, no credentials."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from instinct.jev.client import (
    DECISIONS_URL,
    PINNED_MODEL,
    PRICE_PER_INPUT_TOKEN_USD,
    PROVIDER,
    JevAccessError,
    JevClient,
    JevKeyMissing,
    JevNotCached,
    JevUnavailable,
    JevVersionChanged,
    SpendCapReached,
    load_api_key,
)
from instinct.privacy import TERMS_ENV, PrivacyTermsMissing
from instinct.types import CallFact, DecisionPoint, DecisionRequest, Option


@pytest.fixture(autouse=True)
def _default_site_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    terms = tmp_path / "site_terms.txt"
    terms.write_text("[strong]\nproject-falcon\n", encoding="utf-8")
    monkeypatch.setenv(TERMS_ENV, str(terms))
    return terms


KEY = "sk-or-v1-test-not-a-real-key"
SERVED = "typesafe/jev-1.13-20260917"


def _jev(
    choice: str = "bash",
    cost: float | None = 0.00002,
    tokens: int = 400,
    model: str = SERVED,
    done: float = 0.4,
) -> dict[str, Any]:
    usage: dict[str, Any] = {"input_tokens": tokens, "output_tokens": 50}
    if cost is not None:
        usage["cost"] = cost
    return {
        "answers": {
            "tool": {
                "type": "choice",
                "choice": choice,
                "confidence": 0.8,
                "probabilities": {choice: 0.9, "read_file": 0.1},
            },
            "done": {
                "type": "score",
                "score": done,
                "confidence": 0.7,
                "legend": {"0": "No", "1": "Unclear", "2": "Yes"},
                "probabilities": {"0": 0.7, "1": 0.2, "2": 0.1},
            },
        },
        "id": "gen-dec-test",
        "model": model,
        "provider": "TypeSafe",
        "usage": usage,
    }


def _error(code: int, message: str) -> dict[str, Any]:
    return {"error": {"code": code, "message": message}}


class FakeTransport:
    def __init__(self, replies: list[tuple[int, dict[str, Any]]]) -> None:
        self.replies = list(replies)
        self.sent: list[tuple[str, dict[str, Any], Mapping[str, str]]] = []
        self._lock = threading.Lock()

    def __call__(
        self, url: str, body: bytes, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        with self._lock:
            self.sent.append((url, json.loads(body), dict(headers)))
            status, payload = self.replies.pop(0)
        return status, json.dumps(payload).encode()


def _client(
    tmp_path: Path,
    transport: FakeTransport | None = None,
    *,
    cap: float = 5.0,
    offline: bool = False,
) -> JevClient:
    return JevClient(
        None if offline else KEY,
        tmp_path / "data" / "jev",
        transport=transport or FakeTransport([]),
        spend_cap_usd=cap,
        sleep=lambda s: None,
    )


STATE = {"round": 1, "earlier_calls": ["bash ok exit=0 short result"], "request": "run the tests"}
QUESTIONS = {
    "tool": {
        "type": "choice",
        "instructions": "Which tool?",
        "criteria": {"bash": "Run a shell command", "read_file": "Read a file"},
    }
}
INPUT = {"state": STATE, "questions": QUESTIONS}


def _other(n: int) -> dict[str, Any]:
    return {"state": {**STATE, "round": n}, "questions": QUESTIONS}


# -- the key ----------------------------------------------------------------------------------


def test_the_key_comes_from_the_environment_or_a_dotenv(tmp_path: Path) -> None:
    assert load_api_key({"OPENROUTER_API_KEY": KEY}, tmp_path / ".env") == KEY
    (tmp_path / ".env").write_text(f'# OpenRouter\nexport OPENROUTER_API_KEY="{KEY}"\n')
    assert load_api_key({}, tmp_path / ".env") == KEY
    assert load_api_key({"OPENROUTER_API_KEY": "other"}, tmp_path / ".env") == "other"


def test_a_missing_key_stops_and_names_only_the_variable(tmp_path: Path) -> None:
    with pytest.raises(JevKeyMissing, match="OPENROUTER_API_KEY"):
        load_api_key({}, tmp_path / "absent.env")


def test_the_key_never_shows(tmp_path: Path) -> None:
    client = _client(tmp_path)
    assert KEY not in repr(client)
    assert KEY not in str(client)


# -- the request ------------------------------------------------------------------------------


def test_the_request_is_the_documented_shape_pinned_to_typesafe(tmp_path: Path) -> None:
    transport = FakeTransport([(200, _jev())])
    result = _client(tmp_path, transport).decide("crit-v1.abc", INPUT)
    url, body, headers = transport.sent[0]
    assert url == DECISIONS_URL == "https://openrouter.ai/api/alpha/decisions"
    assert PINNED_MODEL == "typesafe/jev-1.13"
    assert body == {
        "model": "typesafe/jev-1.13",
        "state": STATE,
        "questions": QUESTIONS,
        "provider": PROVIDER,
    }
    # TypeSafe only, no fallback to another provider, and none that keeps data.
    assert PROVIDER == {"only": ["typesafe"], "allow_fallbacks": False, "data_collection": "deny"}
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert headers["Content-Type"] == "application/json"
    assert result.answers["tool"]["choice"] == "bash"
    assert result.version == SERVED
    assert result.cost_usd == pytest.approx(0.00002)
    assert not result.cached


@pytest.mark.parametrize(
    "model", ["~typesafe/jev-latest", "typesafe/jev-latest", "typesafe/jev", "openrouter/auto"]
)
def test_only_the_pinned_model(tmp_path: Path, model: str) -> None:
    with pytest.raises(ValueError, match="pinned"):
        JevClient(KEY, tmp_path / "data" / "c", model=model)


def test_a_response_from_another_model_is_refused(tmp_path: Path) -> None:
    transport = FakeTransport([(200, _jev(model="typesafe/jev-1.14-20261001"))])
    with pytest.raises(JevUnavailable, match="pinned"):
        _client(tmp_path, transport).decide("c", INPUT)


def test_a_response_that_breaks_the_documented_schema_is_refused(tmp_path: Path) -> None:
    broken = _jev()
    del broken["usage"]
    with pytest.raises(JevUnavailable, match="schema"):
        _client(tmp_path, FakeTransport([(200, broken)])).decide("c", INPUT)


# -- version ----------------------------------------------------------------------------------


def test_a_new_snapshot_under_us_stops_the_run(tmp_path: Path) -> None:
    client = _client(
        tmp_path,
        FakeTransport(
            [
                (200, _jev(model=SERVED)),
                (200, _jev(model="typesafe/jev-1.13-20261003")),
            ]
        ),
    )
    client.decide("c", INPUT)
    with pytest.raises(JevVersionChanged):
        client.decide("c", _other(2))


# -- cache ------------------------------------------------------------------------------------


def test_responses_are_cached_by_row_criteria_and_model_version(tmp_path: Path) -> None:
    transport = FakeTransport([(200, _jev()), (200, _jev("read_file"))])
    client = _client(tmp_path, transport)
    first = client.decide("v1.aaaa", INPUT)
    again = client.decide("v1.aaaa", INPUT)
    assert again.cached
    assert again.answers == first.answers
    assert again.latency_ms == first.latency_ms  # the fresh call's, not the cache read's
    assert len(transport.sent) == 1
    client.decide("v2.bbbb", INPUT)  # new criteria version: a new call
    assert len(transport.sent) == 2
    entries = [str(p) for p in (tmp_path / "data" / "jev").rglob("*.json")]
    assert any("jev-1.13-20260917" in p and "v1.aaaa" in p for p in entries)


def test_a_cached_response_never_holds_the_key(tmp_path: Path) -> None:
    _client(tmp_path, FakeTransport([(200, _jev())])).decide("c", INPUT)
    for path in (tmp_path / "data").rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text()


def test_offline_reads_the_cache_and_never_calls(tmp_path: Path) -> None:
    _client(tmp_path, FakeTransport([(200, _jev())])).decide("c", INPUT)
    offline = _client(tmp_path, offline=True)
    assert offline.decide("c", INPUT).cached
    assert offline.version == SERVED
    with pytest.raises(JevNotCached):
        offline.decide("c", _other(9))


def test_the_cache_must_live_under_data(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="data"):
        JevClient(KEY, tmp_path / "cache", transport=FakeTransport([]))


# -- spend ------------------------------------------------------------------------------------


def test_spend_is_counted_from_reported_cost_capped_and_persisted(tmp_path: Path) -> None:
    client = _client(tmp_path, FakeTransport([(200, _jev(cost=0.00002))] * 3), cap=0.00007)
    client.decide("c", _other(4))
    client.decide("c", _other(2))
    with pytest.raises(SpendCapReached):  # a third's upper estimate would cross the cap
        client.decide("c", _other(3))
    assert client.spent_usd == pytest.approx(0.00004)
    # The ledger persists, so a rerun starts from what was spent.
    assert _client(tmp_path, cap=1.0).spent_usd == pytest.approx(0.00004)


def test_without_a_reported_cost_it_is_priced_from_input_tokens(tmp_path: Path) -> None:
    assert pytest.approx(0.042e-6) == PRICE_PER_INPUT_TOKEN_USD
    transport = FakeTransport([(200, _jev(cost=None, tokens=1000))])
    assert _client(tmp_path, transport).decide("c", INPUT).cost_usd == pytest.approx(
        1000 * 0.042e-6
    )


def test_cache_hits_cost_nothing(tmp_path: Path) -> None:
    client = _client(tmp_path, FakeTransport([(200, _jev())]))
    client.decide("c", INPUT)
    spent = client.spent_usd
    client.decide("c", INPUT)
    assert client.spent_usd == spent


# -- errors -----------------------------------------------------------------------------------


def test_rate_limits_and_server_errors_retry_three_times_at_most(tmp_path: Path) -> None:
    ok = _client(
        tmp_path,
        FakeTransport([(429, _error(429, "Rate limit exceeded")), (503, {}), (200, _jev())]),
    )
    assert ok.decide("c", INPUT).version == SERVED
    failing = FakeTransport([(502, _error(502, "Provider returned error"))] * 5)
    with pytest.raises(JevUnavailable, match="after 3 retries"):
        _client(tmp_path, failing).decide("c", _other(7))
    assert len(failing.sent) == 4  # the call plus three retries


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "Missing Authentication header"),
        (402, "Insufficient credits. Add more using https://openrouter.ai/credits"),
        (403, "Provider typesafe is not allowed by your privacy settings"),
        (404, "No endpoints found for typesafe/jev-1.13."),
    ],
)
def test_access_credit_and_data_policy_errors_stop_at_once(
    tmp_path: Path, status: int, message: str
) -> None:
    transport = FakeTransport([(status, _error(status, message))])
    with pytest.raises(JevAccessError) as raised:
        _client(tmp_path, transport).decide("c", INPUT)
    assert len(transport.sent) == 1  # no retry
    assert str(status) in str(raised.value)
    assert KEY not in str(raised.value)


def test_a_network_error_never_leaks_the_key(tmp_path: Path) -> None:
    def broken(
        url: str, body: bytes, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        raise OSError(f"connection reset; headers were {headers}")

    client = JevClient(KEY, tmp_path / "data" / "jev", transport=broken, sleep=lambda s: None)
    with pytest.raises(JevUnavailable) as raised:
        client.decide("c", INPUT)
    assert KEY not in str(raised.value)
    assert raised.value.__cause__ is None


# -- the backend ------------------------------------------------------------------------------


def _request(goal: str, tools: tuple[str, ...] = ("bash", "read_file", "grep")) -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=tuple(Option("tool:" + t) for t in tools),
        goal=goal,
        calls=(CallFact("bash", ok=True, exit_nonzero=False, result_chars=40),),
        history=("bash:ok",),
        facts={"round": 1, "goal_empty": False},
    )


def _criteria() -> Any:
    from instinct.jev.criteria import Criteria

    return Criteria(
        version="t1",
        tool_instructions="Which tool should the agent call next?",
        tools=(
            ("bash", "Run a shell command"),
            ("read_file", "Read a file"),
            ("web_search", "Search the web"),
        ),
        done_instructions="Can the agent answer now?",
        done_levels=("No", "Unclear", "Yes"),
    )


def test_criteria_key_changes_with_any_wording() -> None:
    from dataclasses import replace

    criteria = _criteria()
    assert criteria.key.startswith("t1.")
    assert replace(criteria, tools=(("bash", "Run a command"),)).key != criteria.key
    assert replace(criteria, done_levels=("No", "Yes")).key != criteria.key


def test_backend_asks_one_choice_over_the_offered_tools_and_one_score(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([(200, _jev("read_file"))])
    backend = JevBackend(_client(tmp_path, transport), _criteria())
    answer = backend.answer(_request("look at the config"))
    assert (answer.choice, answer.reason) == ("tool:read_file", "jev.choice")
    assert not answer.calibrated
    assert answer.confidence == pytest.approx(0.8)  # Jev's confidence: a ranking, not a probability
    body = transport.sent[0][1]
    tool, done = body["questions"]["tool"], body["questions"]["done"]
    # grep is offered but has no criterion; web_search has one but isn't offered.
    assert tool["type"] == "choice"
    assert tool["criteria"] == {"bash": "Run a shell command", "read_file": "Read a file"}
    assert done == {
        "type": "score",
        "instructions": "Can the agent answer now?",
        "criteria": ["No", "Unclear", "Yes"],
    }
    # Facts and the goal only: no history text, no result text.
    assert body["state"] == {
        "round": 1,
        "earlier_calls": ["bash ok exit=0 short result"],
        "request": "look at the config",
    }
    assert backend.model.version.startswith(f"{SERVED}+crit.{_criteria().key}+in.")


def test_backend_has_no_native_abstain(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    backend = JevBackend(_client(tmp_path, FakeTransport([(200, _jev("bash"))])), _criteria())
    body_options = backend.questions(_request("x"))["tool"]["criteria"]
    assert "none" not in body_options
    assert "abstain" not in body_options
    assert not backend.answer(_request("x")).is_abstain


def test_backend_refuses_to_send_text_the_filter_would_drop(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([])
    backend = JevBackend(_client(tmp_path, transport), _criteria())
    answer = backend.answer(_request("the candidate's base salary is $350,000"))
    assert answer.reason == "jev.filtered"
    assert transport.sent == []


def test_backend_redacts_what_it_keeps(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([(200, _jev())])
    JevBackend(_client(tmp_path, transport), _criteria()).answer(
        _request("mail the log to dev@example.com")
    )
    assert transport.sent[0][1]["state"]["request"] == "mail the log to [email]"


def test_backend_abstains_without_two_options_it_can_describe(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([])
    answer = JevBackend(_client(tmp_path, transport), _criteria()).answer(
        _request("x", tools=("bash", "grep"))
    )
    assert answer.reason == "jev.no_options"
    assert transport.sent == []


def test_a_choice_outside_the_offered_tools_is_not_answered(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([(200, _jev("web_search"))])
    answer = JevBackend(_client(tmp_path, transport), _criteria()).answer(_request("x"))
    assert answer.is_abstain
    assert answer.reason == "jev.invalid_choice"


def test_done_score_is_normalised_to_zero_one_from_the_same_response(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([(200, _jev(done=0.4))])
    backend = JevBackend(_client(tmp_path, transport), _criteria())
    backend.answer(_request("run the tests"))
    assert backend.done_score(_request("run the tests")) == pytest.approx(0.2)  # 0.4 of 0..2
    assert len(transport.sent) == 1  # one call answers both questions
    assert backend.done_score(_request("the executive's salary")) is None


def test_prefetch_calls_each_distinct_request_once_and_reports_counts(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    transport = FakeTransport([(200, _jev())] * 2)
    backend = JevBackend(_client(tmp_path, transport), _criteria())
    report = backend.prefetch(
        [_request("a"), _request("b"), _request("a"), _request("the final offer letter")],
        workers=2,
    )
    assert (report.fresh, report.cached, report.filtered, report.skipped) == (2, 1, 1, 0)
    assert len(transport.sent) == 2
    assert report.spent_usd == pytest.approx(2 * 0.00002)


def test_prefetch_stops_on_an_access_error(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend

    refused = _error(403, "Provider typesafe is not allowed by your privacy settings")
    transport = FakeTransport([(403, refused)] * 4)
    backend = JevBackend(_client(tmp_path, transport), _criteria())
    with pytest.raises(JevAccessError):
        backend.prefetch([_request(str(i)) for i in range(4)], workers=1)
    assert len(transport.sent) == 1


DATA_POLICY = "No endpoints found matching your data policy (Paid model training)"


def test_a_data_policy_refusal_retries_once_without_data_collection_deny(tmp_path: Path) -> None:
    # If OpenRouter refuses Jev only because of data_collection: deny,
    # retry once without it and record the fallback in the report.
    transport = FakeTransport([(404, _error(404, DATA_POLICY)), (200, _jev()), (200, _jev())])
    client = _client(tmp_path, transport)
    assert client.decide("c", INPUT).version == SERVED
    first, retry = transport.sent[0][1], transport.sent[1][1]
    assert first["provider"]["data_collection"] == "deny"
    assert retry["provider"] == {"only": ["typesafe"], "allow_fallbacks": False}
    assert client.data_collection_fallback
    assert client.provider == {"only": ["typesafe"], "allow_fallbacks": False}
    client.decide("c", _other(5))  # later calls go straight to the fallback
    assert "data_collection" not in transport.sent[2][1]["provider"]
    assert len(transport.sent) == 3
    assert client.ledger["data_collection_fallback"] is True


def test_the_fallback_is_tried_once_then_the_refusal_stops(tmp_path: Path) -> None:
    transport = FakeTransport([(404, _error(404, DATA_POLICY)), (404, _error(404, DATA_POLICY))])
    with pytest.raises(JevAccessError):
        _client(tmp_path, transport).decide("c", INPUT)
    assert len(transport.sent) == 2


def test_an_account_privacy_refusal_is_not_the_data_policy_fallback(tmp_path: Path) -> None:
    refused = _error(403, "Provider typesafe is not allowed by your privacy settings")
    transport = FakeTransport([(403, refused)])
    client = _client(tmp_path, transport)
    with pytest.raises(JevAccessError):
        client.decide("c", INPUT)
    assert len(transport.sent) == 1
    assert not client.data_collection_fallback


def test_jev_refuses_hosted_send_when_site_terms_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from instinct.jev.backend import JevBackend

    monkeypatch.setenv(TERMS_ENV, str(tmp_path / "does_not_exist.txt"))
    transport = FakeTransport([(200, _jev())])
    client = _client(tmp_path, transport)

    with pytest.raises(PrivacyTermsMissing):
        client.decide("c", INPUT)
    assert transport.sent == []

    backend = JevBackend(client, _criteria())
    with pytest.raises(PrivacyTermsMissing):
        backend.answer(_request("run the tests"))
    with pytest.raises(PrivacyTermsMissing):
        backend.prefetch([_request("run the tests")])
    assert transport.sent == []


def test_jev_candidate_records_site_terms_sha256_and_fails_closed_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from instinct.candidates.base import Context
    from instinct.candidates.jev import build

    ctx_live = Context(
        train=[],
        tune=[],
        test=[],
        catalog=[],
        data_dir=tmp_path / "data",
        offline=False,
        settings={},
        log=lambda _m: None,
    )
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    terms = tmp_path / "present_terms.txt"
    raw = "[strong]\nproject-cedar\n"
    terms.write_text(raw, encoding="utf-8")
    monkeypatch.setenv(TERMS_ENV, str(terms))
    cand = build(ctx_live)
    assert cand.meta["site_terms_loaded"] is True
    assert cand.meta["site_terms_sha256"] == hashlib.sha256(raw.encode("utf-8")).hexdigest()
    assert "project-cedar" not in str(cand.meta)

    monkeypatch.setenv(TERMS_ENV, str(tmp_path / "missing.txt"))
    with pytest.raises(PrivacyTermsMissing):
        build(ctx_live)
