"""The act-or-abstain detector: "no tool now", from daemon-computed facts only."""

from __future__ import annotations

import random

import pytest

from instinct._name import PACKAGE
from instinct.act import ActOrAbstain, cascade_pairs, features, standalone_pairs
from instinct.calibration import PlattCalibrator
from instinct.types import ABSTAIN, CallFact, DecisionPoint, DecisionRequest, Option


def _request(calls: tuple[CallFact, ...] = (), goal: str = "", **facts: object) -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=(Option("tool:bash"),),
        goal=goal,
        calls=calls,
        facts={"round": len(calls), "trigger": "user", "goal_empty": False, **facts},  # type: ignore[dict-item]
    )


def _synthetic(n: int, seed: int) -> tuple[list[DecisionRequest], list[bool]]:
    # "Done" rows are the ones whose last result was short; everything else is drawn alike.
    rng = random.Random(seed)
    requests, labels = [], []
    for i in range(n):
        done = i % 3 == 0
        calls = tuple(
            CallFact(
                rng.choice(["bash", "read_file"]), ok=True, result_chars=rng.randint(5000, 9000)
            )
            for _ in range(rng.randint(1, 4))
        )
        last = calls[-1]
        calls = (
            *calls[:-1],
            CallFact(last.tool, ok=True, result_chars=rng.randint(1, 50) if done else 7000),
        )
        requests.append(_request(calls))
        labels.append(done)
    return requests, labels


def test_features_read_daemon_facts_never_the_goal_text() -> None:
    calls = (CallFact("bash", ok=True, exit_nonzero=False, result_chars=40),)
    a = features(_request(calls, goal="deploy it"))
    b = features(_request(calls, goal="something else entirely"))
    assert a == b
    # Emptiness is a fact the daemon states; content (empty for ephemeral
    # sessions) is never read, so an empty goal string changes nothing.
    assert features(_request(calls, goal="")) == a
    assert features(_request(calls, goal_empty=True)) != a


def test_fit_calibrate_and_threshold_then_answer() -> None:
    train_r, train_y = _synthetic(300, 1)
    val_r, val_y = _synthetic(150, 2)
    raw = ActOrAbstain.fit(train_r, train_y)
    calibrator = PlattCalibrator.fit(standalone_pairs(raw, val_r, val_y, calibrated=False))
    detector = raw.with_calibration(calibrator, threshold=0.5)
    done = _request((CallFact("bash", ok=True, result_chars=10),))
    working = _request((CallFact("bash", ok=True, result_chars=7000),))
    stop = detector.answer(done)
    assert (stop.choice, stop.reason, stop.decisive, stop.calibrated) == (
        ABSTAIN,
        "act.no_tool_now",
        True,
        True,
    )
    defer = detector.answer(working)
    assert (defer.choice, defer.reason, defer.decisive) == (ABSTAIN, "act.defer", False)


def test_a_threshold_needs_a_calibrator() -> None:
    train_r, train_y = _synthetic(90, 3)
    with pytest.raises(ValueError, match="calibrat"):
        ActOrAbstain(ActOrAbstain.fit(train_r, train_y).weights, threshold=0.5)


def test_an_uncalibrated_detector_only_defers() -> None:
    train_r, train_y = _synthetic(90, 3)
    raw = ActOrAbstain.fit(train_r, train_y)
    assert raw.answer(_request((CallFact("bash", ok=True, result_chars=10),))).reason == "act.defer"


def test_standalone_pairs_score_the_detector_on_its_own_call() -> None:
    train_r, train_y = _synthetic(90, 4)
    raw = ActOrAbstain.fit(train_r, train_y)
    pairs = standalone_pairs(raw, train_r[:3], [True, False, True], calibrated=False)
    assert [ok for _, ok in pairs] == [True, False, True]


def test_cascade_pairs_count_only_rows_the_downstream_answered() -> None:
    # Abstaining is worth +1 where the downstream would be wrong, -1 where it
    # would be right, and nothing where it would abstain anyway.
    train_r, train_y = _synthetic(90, 5)
    raw = ActOrAbstain.fit(train_r, train_y)
    pairs = cascade_pairs(raw, train_r[:3], [True, False, None], calibrated=False)
    assert [gain for _, gain in pairs] == [False, True]


def test_version_pins_weights_calibrator_and_threshold() -> None:
    train_r, train_y = _synthetic(90, 6)
    raw = ActOrAbstain.fit(train_r, train_y)
    a = raw.with_calibration(PlattCalibrator(1.0, 0.0, 10), threshold=0.5)
    b = raw.with_calibration(PlattCalibrator(1.0, 0.0, 10), threshold=0.6)
    assert raw.model.name == f"{PACKAGE}.act-or-abstain"
    assert len({raw.model.version, a.model.version, b.model.version}) == 3
    assert ActOrAbstain.from_dict(a.to_dict()).model == a.model
    assert a.points == frozenset({DecisionPoint.TOOL_CHOICE})
