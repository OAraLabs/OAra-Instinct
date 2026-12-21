"""The additive engine: rules first, the classifier only where they abstain, shadow always."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from instinct.engine import Engine, JsonlRecorder, MemoryRecorder
from instinct.types import (
    ABSTAIN,
    Answer,
    DecisionPoint,
    DecisionRequest,
    ModelId,
    Option,
)

GOAL = "please run the migration script against staging"


class FakeClock:
    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, ms: float) -> None:
        self.now_ns += int(ms * 1_000_000)


class FakeBackend:
    def __init__(
        self,
        name: str,
        answer: Answer | Callable[[DecisionRequest], Answer],
        *,
        clock: FakeClock | None = None,
        cost_ms: float = 0.0,
        points: frozenset[DecisionPoint] = frozenset(DecisionPoint),
    ) -> None:
        self._model = ModelId(name, "1")
        self._answer = answer
        self._clock = clock
        self._cost_ms = cost_ms
        self.points = points
        self.calls = 0

    @property
    def model(self) -> ModelId:
        return self._model

    def answer(self, request: DecisionRequest) -> Answer:
        self.calls += 1
        if self._clock is not None:
            self._clock.advance_ms(self._cost_ms)
        return self._answer(request) if callable(self._answer) else self._answer


def _request(point: DecisionPoint = DecisionPoint.TOOL_CHOICE) -> DecisionRequest:
    return DecisionRequest(
        point=point,
        table_id="t-9",
        options=(Option("bash", "Run a shell command"), Option("read_file", "Read a file")),
        goal=GOAL,
        history=("read_file:ok",),
        facts={"round": 1},
    )


def test_single_backend_decides_and_is_named_and_timed() -> None:
    clock = FakeClock()
    rules = FakeBackend("r", Answer("bash", 0.9, "rules.named"), clock=clock, cost_ms=2.0)
    outcome = Engine([rules], clock=clock).decide(_request())
    assert outcome.decision.choice == "bash"
    assert outcome.decision.model == ModelId("r", "1")
    assert outcome.decision.latency_ms == 2.0
    assert outcome.decision.table_id == "t-9"
    assert outcome.decision.point is DecisionPoint.TOOL_CHOICE


def test_rules_answer_first_and_the_classifier_runs_in_shadow() -> None:
    rules = FakeBackend("rules", Answer("bash", 1.0, "rules.named"))
    clf = FakeBackend("clf", Answer("read_file", 0.7, "knn"))
    outcome = Engine([rules, clf]).decide(_request())
    assert outcome.decision.choice == "bash"
    assert outcome.decision.model.name == "rules"
    # Shadow: measured on every call, never used where the rules answered.
    assert clf.calls == 1
    assert [d.model.name for d in outcome.consulted] == ["rules", "clf"]
    assert outcome.consulted[1].choice == "read_file"


def test_classifier_acts_only_where_the_rules_abstain() -> None:
    rules = FakeBackend("rules", Answer.abstain("rules.no_match"))
    clf = FakeBackend("clf", Answer("read_file", 0.7, "knn"))
    outcome = Engine([rules, clf]).decide(_request())
    assert outcome.decision.choice == "read_file"
    assert outcome.decision.model.name == "clf"


def test_all_abstain_gives_an_abstain_with_the_last_reason() -> None:
    rules = FakeBackend("rules", Answer.abstain("rules.no_match"))
    clf = FakeBackend("clf", Answer.abstain("gate.below_threshold", 0.2))
    outcome = Engine([rules, clf]).decide(_request())
    assert outcome.decision.abstain
    assert outcome.decision.reason == "gate.below_threshold"


def test_served_latency_excludes_the_shadow_tail() -> None:
    clock = FakeClock()
    rules = FakeBackend("rules", Answer("bash", 1.0, "x"), clock=clock, cost_ms=1.0)
    clf = FakeBackend("clf", Answer("bash", 0.5, "x"), clock=clock, cost_ms=30.0)
    outcome = Engine([rules, clf], clock=clock).decide(_request())
    assert outcome.latency_ms == 1.0
    assert outcome.consulted[1].latency_ms == 30.0


def test_served_latency_includes_every_backend_before_the_answer() -> None:
    clock = FakeClock()
    rules = FakeBackend("rules", Answer.abstain("no_match"), clock=clock, cost_ms=1.0)
    clf = FakeBackend("clf", Answer("bash", 0.5, "x"), clock=clock, cost_ms=30.0)
    outcome = Engine([rules, clf], clock=clock).decide(_request())
    assert outcome.latency_ms == 31.0


def test_an_id_outside_the_table_is_never_passed_on() -> None:
    liar = FakeBackend("liar", Answer("rm_rf", 0.99, "x"))
    clf = FakeBackend("clf", Answer("read_file", 0.6, "knn"))
    outcome = Engine([liar, clf]).decide(_request())
    assert outcome.consulted[0].choice == ABSTAIN
    assert outcome.consulted[0].reason == "invalid_choice"
    assert outcome.decision.choice == "read_file"


def test_a_backend_that_raises_abstains_and_the_engine_does_not() -> None:
    def boom(_: DecisionRequest) -> Answer:
        raise RuntimeError("secret goal text must not leak into the reason")

    outcome = Engine([FakeBackend("boom", boom)]).decide(_request())
    assert outcome.decision.abstain
    assert outcome.decision.reason == "backend_error"


def test_an_unsupported_point_abstains_without_calling_the_backend() -> None:
    only_route = FakeBackend("r", Answer("bash", 1.0, "x"), points=frozenset({DecisionPoint.ROUTE}))
    outcome = Engine([only_route]).decide(_request(DecisionPoint.TOOL_CHOICE))
    assert only_route.calls == 0
    assert outcome.decision.abstain
    assert outcome.decision.reason == "unsupported_point"


def test_recorder_rows_carry_no_conversation_content() -> None:
    recorder = MemoryRecorder()
    engine = Engine(
        [
            FakeBackend("rules", Answer.abstain("no_match")),
            FakeBackend("c", Answer("bash", 0.6, "k")),
        ],
        recorder=recorder,
    )
    engine.decide(_request())
    assert len(recorder.rows) == 1
    row = recorder.rows[0]
    blob = json.dumps(row)
    assert GOAL not in blob
    assert "read_file:ok" not in blob
    assert row["decision"]["choice"] == "bash"
    assert [c["model"]["name"] for c in row["consulted"]] == ["rules", "c"]
    assert row["n_options"] == 2


def test_jsonl_recorder_appends_one_line_per_call(tmp_path: Path) -> None:
    path = tmp_path / "decisions.jsonl"
    engine = Engine([FakeBackend("rules", Answer("bash", 1.0, "x"))], recorder=JsonlRecorder(path))
    engine.decide(_request())
    engine.decide(_request())
    lines = path.read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["decision"]["choice"] == "bash"


def test_a_decisive_abstain_is_served_and_the_rest_run_in_shadow() -> None:
    recorder = MemoryRecorder()
    detector = FakeBackend("detector", Answer.abstain("act.no_tool_now", 0.9, decisive=True))
    clf = FakeBackend("clf", Answer("bash", 0.9, "x"))
    outcome = Engine([detector, clf], recorder=recorder).decide(_request())
    assert outcome.decision.abstain
    assert outcome.decision.decisive
    assert outcome.decision.reason == "act.no_tool_now"
    assert clf.calls == 1  # still measured, in shadow
    assert outcome.consulted[1].choice == "bash"
    assert recorder.rows[0]["decision"]["decisive"] is True


def test_a_deferring_abstain_still_passes_to_the_next_backend() -> None:
    detector = FakeBackend("detector", Answer.abstain("act.defer"))
    clf = FakeBackend("clf", Answer("bash", 0.9, "x"))
    assert Engine([detector, clf]).decide(_request()).decision.choice == "bash"
