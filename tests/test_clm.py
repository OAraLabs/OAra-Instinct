"""The CLM adapter, against a fake clm-serve. No model, no server, no download."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from instinct.candidates.clm import (
    SERVE_MODEL,
    ClmClient,
    Trimmer,
    state_text,
    to_text,
)
from instinct.jev.client import JevNotCached
from instinct.privacy import TERMS_ENV, PrivacyTermsMissing


@pytest.fixture(autouse=True)
def _default_site_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    terms = tmp_path / "site_terms.txt"
    terms.write_text("[strong]\nproject-falcon\n", encoding="utf-8")
    monkeypatch.setenv(TERMS_ENV, str(terms))
    return terms


STATE = {"round": 2, "earlier_calls": ["bash ok exit=0 short result"], "request": "run the tests"}
QUESTIONS: dict[str, dict[str, Any]] = {
    "tool": {
        "type": "choice",
        "instructions": "Which tool?",
        "criteria": {"bash": "Run", "read_file": "Read"},
    },
    "done": {"type": "score", "instructions": "Done?", "criteria": ["No", "Yes"]},
}
PAYLOAD = {"state": STATE, "questions": QUESTIONS}


def _words(text: str) -> int:
    return len(text.split())


def _cut(text: str, keep: int) -> str:
    return " ".join(text.split()[:keep])


def test_state_text_matches_clm_serve_rendering() -> None:
    assert to_text(STATE) == (
        "round: 2\n\nearlier_calls:\n  - bash ok exit=0 short result\n\nrequest: run the tests"
    )
    assert state_text(STATE, "Which tool?").endswith("request: run the tests\n\nWhich tool?")


def test_the_trimmer_cuts_only_the_goal_and_only_when_needed() -> None:
    roomy = Trimmer(_words, _cut, limit=100)
    same, cut = roomy(PAYLOAD)
    assert (same, cut) == (PAYLOAD, False)
    long: dict[str, Any] = {**PAYLOAD, "state": {**STATE, "request": " ".join(["word"] * 200)}}
    tight = Trimmer(_words, _cut, limit=60)
    trimmed, cut = tight(long)
    assert cut
    assert trimmed["state"]["round"] == 2
    assert trimmed["state"]["earlier_calls"] == STATE["earlier_calls"]
    assert all(
        _words(state_text(trimmed["state"], q["instructions"])) <= 60 for q in QUESTIONS.values()
    )
    assert long["state"]["request"].count("word") == 200  # the input isn't changed


class FakeServe:
    def __init__(self, model: str = "clm-v0.1-8b") -> None:
        self.sent: list[tuple[str, dict[str, Any], Mapping[str, str]]] = []
        self.model = model

    def __call__(
        self, url: str, body: bytes, headers: Mapping[str, str], timeout: float
    ) -> tuple[int, bytes]:
        self.sent.append((url, json.loads(body), dict(headers)))
        return 200, json.dumps(
            {
                "model": self.model,
                "answers": {
                    "tool": {
                        "type": "choice",
                        "choice": "read_file",
                        "confidence": 0.4,
                        "probabilities": {"bash": 0.3, "read_file": 0.7},
                    },
                    "done": {
                        "type": "score",
                        "score": 0.2,
                        "confidence": 0.6,
                        "legend": {"0": "No", "1": "Yes"},
                        "probabilities": {"0": 0.8, "1": 0.2},
                    },
                },
                "usage": {"billing_units": 1, "input_tokens": 80, "output_tokens": 0},
            }
        ).encode()


def _no_trim(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    return dict(payload), False


def test_the_client_posts_the_typesafe_shape_to_systemone(tmp_path: Path) -> None:
    serve = FakeServe()
    client = ClmClient(
        "http://127.0.0.1:8700/", tmp_path / "data" / "clm", _no_trim, transport=serve
    )
    result = client.decide("v1.x", PAYLOAD)
    url, body, headers = serve.sent[0]
    assert url == "http://127.0.0.1:8700/v1/systemone"
    assert body == {"model": SERVE_MODEL, "state": STATE, "questions": QUESTIONS}
    assert "Authorization" not in headers
    assert result.answers["tool"]["choice"] == "read_file"
    assert client.version == "clm-v0.1-8b"
    assert client.decide("v1.x", PAYLOAD).cached
    assert len(serve.sent) == 1


def test_offline_answers_from_the_cache_only(tmp_path: Path) -> None:
    ClmClient("http://x", tmp_path / "data" / "clm", _no_trim, transport=FakeServe()).decide(
        "v1.x", PAYLOAD
    )
    offline = ClmClient(None, tmp_path / "data" / "clm", _no_trim)
    assert offline.decide("v1.x", PAYLOAD).cached
    with pytest.raises(JevNotCached):
        offline.decide("v1.x", {**PAYLOAD, "state": {**STATE, "round": 9}})


def test_the_jev_backend_runs_over_the_clm_client(tmp_path: Path) -> None:
    from instinct.jev.backend import JevBackend
    from instinct.jev.criteria import Criteria
    from instinct.types import DecisionPoint, DecisionRequest, Option

    criteria = Criteria(
        "t1", "Which tool?", (("bash", "Run"), ("read_file", "Read")), "Done?", ("No", "Yes")
    )
    client = ClmClient("http://x", tmp_path / "data" / "clm", _no_trim, transport=FakeServe())
    backend = JevBackend(client, criteria, name="clm")
    request = DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=(Option("tool:bash"), Option("tool:read_file")),
        goal="look",
        facts={"round": 1},
    )
    answer = backend.answer(request)
    assert (answer.choice, answer.confidence) == ("tool:read_file", 0.4)
    assert backend.model.name.endswith(".clm")
    assert backend.done_score(request) == pytest.approx(0.2)


def test_clm_online_requires_site_terms_while_offline_cache_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_terms.txt"
    monkeypatch.setenv(TERMS_ENV, str(missing))

    with pytest.raises(PrivacyTermsMissing):
        ClmClient(
            "http://127.0.0.1:8700", tmp_path / "data" / "clm", _no_trim, transport=FakeServe()
        )

    # Offline cache-only client succeeds without site terms.
    offline = ClmClient(None, tmp_path / "data" / "clm", _no_trim)
    assert offline.site_terms_loaded is False
    assert offline.site_terms_sha256 is None


def test_clm_refuses_send_if_terms_deleted_after_init_and_build_checks_terms_before_trimmer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from instinct.candidates import clm
    from instinct.candidates.base import Context

    terms = tmp_path / "ephemeral_terms.txt"
    terms.write_text("[strong]\nproject-maple\n", encoding="utf-8")
    monkeypatch.setenv(TERMS_ENV, str(terms))

    serve = FakeServe()
    client = ClmClient(
        "http://127.0.0.1:8700", tmp_path / "data" / "clm", _no_trim, transport=serve
    )
    terms.unlink()
    with pytest.raises(PrivacyTermsMissing):
        client.decide("v1.x", PAYLOAD)
    assert serve.sent == []

    # build() fails closed before calling qwen_trimmer (no outbound tokenizer fetch).
    trimmer_called = False

    def _boom(_models_dir: Path) -> Any:
        nonlocal trimmer_called
        trimmer_called = True
        raise AssertionError("qwen_trimmer should not run before require_site_terms")

    monkeypatch.setattr(clm, "qwen_trimmer", _boom)
    ctx = Context(
        train=[],
        tune=[],
        test=[],
        catalog=[],
        data_dir=tmp_path / "data",
        offline=False,
        settings={},
        log=lambda _m: None,
    )
    with pytest.raises(PrivacyTermsMissing):
        clm.build(ctx)
    assert trimmer_called is False
