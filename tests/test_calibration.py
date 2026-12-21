"""Calibration: reliability, ECE, Platt scaling, and gates that refuse raw numbers."""

from __future__ import annotations

import random

import pytest

from instinct.calibration import (
    Calibrated,
    PlattCalibrator,
    Thresholded,
    choose_threshold,
    ece,
    reliability,
)
from instinct.types import ABSTAIN, Answer, DecisionPoint, DecisionRequest, ModelId, Option


def test_reliability_bins_confidence_against_accuracy() -> None:
    pairs = [(0.05, False), (0.15, False), (0.15, True), (0.95, True), (1.0, True)]
    bins = reliability(pairs, n_bins=10)
    assert [b.n for b in bins] == [1, 2, 0, 0, 0, 0, 0, 0, 0, 2]
    assert bins[1].accuracy == pytest.approx(0.5)
    assert bins[1].mean_confidence == pytest.approx(0.15)
    assert bins[9].accuracy == 1.0
    assert bins[2].accuracy is None


def test_ece_is_the_weighted_gap_between_confidence_and_accuracy() -> None:
    # Two bins: 0.9 said, 50% right (gap 0.4); 0.1 said, 0% right (gap 0.1).
    pairs = [(0.9, True), (0.9, False), (0.1, False), (0.1, False)]
    assert ece(pairs, n_bins=10) == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)
    assert ece([(0.8, True)] * 8 + [(0.8, False)] * 2) == pytest.approx(0.0)
    assert ece([]) is None


def test_platt_scaling_repairs_an_overconfident_score() -> None:
    rng = random.Random(0)
    # Says 0.9 for everything; right 60% of the time.
    pairs = [(0.9, rng.random() < 0.6) for _ in range(2000)]
    calibrator = PlattCalibrator.fit(pairs)
    assert calibrator(0.9) == pytest.approx(0.6, abs=0.03)
    before = ece(pairs)
    after = ece([(calibrator(c), ok) for c, ok in pairs])
    assert before is not None
    assert after is not None
    assert after < before


def test_platt_scaling_is_monotone() -> None:
    rng = random.Random(1)
    pairs = [(c, rng.random() < c * c) for c in (rng.random() for _ in range(3000))]
    calibrator = PlattCalibrator.fit(pairs)
    values = [calibrator(c / 100) for c in range(1, 100)]
    assert values == sorted(values)


def test_platt_scaling_survives_one_class() -> None:
    calibrator = PlattCalibrator.fit([(0.7, True)] * 50)
    assert 0.9 < calibrator(0.7) < 1.0  # smoothed, never a hard 1.0


def _request() -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE, table_id="t", options=(Option("a"), Option("b"))
    )


class Fixed:
    points = frozenset(DecisionPoint)

    def __init__(self, answer: Answer) -> None:
        self._answer = answer

    @property
    def model(self) -> ModelId:
        return ModelId("fixed", "1")

    def answer(self, request: DecisionRequest) -> Answer:
        return self._answer


def test_calibrated_maps_confidence_marks_it_and_versions_it() -> None:
    calibrator = PlattCalibrator(a=1.0, b=-1.0, n=10)
    wrapped = Calibrated(Fixed(Answer("a", 0.9, "x")), calibrator)
    answer = wrapped.answer(_request())
    assert answer.calibrated
    assert answer.confidence == pytest.approx(calibrator(0.9))
    assert wrapped.model.name == "fixed"
    assert wrapped.model.version.startswith("1+cal.")
    other = Calibrated(Fixed(Answer("a", 0.9, "x")), PlattCalibrator(a=2.0, b=0.0, n=10))
    assert other.model.version != wrapped.model.version


def test_calibrated_leaves_abstains_alone() -> None:
    wrapped = Calibrated(Fixed(Answer.abstain("none", 0.9)), PlattCalibrator(1.0, 0.0, 1))
    assert wrapped.answer(_request()).choice == ABSTAIN


def test_a_threshold_refuses_an_uncalibrated_backend() -> None:
    with pytest.raises(TypeError, match="calibrat"):
        Thresholded(Fixed(Answer("a", 0.9, "x")), 0.5)  # type: ignore[arg-type]


def test_threshold_abstains_below_and_answers_at_or_above() -> None:
    identity = PlattCalibrator(a=1.0, b=0.0, n=1)
    low = Thresholded(Calibrated(Fixed(Answer("a", 0.4, "x")), identity), 0.5)
    high = Thresholded(Calibrated(Fixed(Answer("a", 0.6, "x")), identity), 0.5)
    below = low.answer(_request())
    assert below.choice == ABSTAIN
    assert below.reason == "gate.below_threshold"
    assert below.calibrated
    assert high.answer(_request()).choice == "a"
    assert high.model.version.endswith("+t0.5")


def test_choose_threshold_maximises_right_minus_wrong_and_prefers_caution() -> None:
    # Answering at >= 0.7 gives 3 right, 0 wrong (net 3). Going down to 0.5
    # adds one wrong and one right (still 3): the tie goes to the higher one.
    pairs = [(0.9, True), (0.8, True), (0.7, True), (0.6, False), (0.5, True), (0.3, False)]
    assert choose_threshold(pairs) == pytest.approx(0.7)


def test_choose_threshold_with_nothing_worth_answering_abstains_everywhere() -> None:
    assert choose_threshold([(0.9, False), (0.8, False)]) > 0.9


def test_isotonic_is_monotone_and_fits_a_staircase() -> None:
    from instinct.calibration import IsotonicCalibrator

    rng = random.Random(3)
    pairs = []
    for _ in range(4000):
        c = rng.random()
        pairs.append((c, rng.random() < (0.2 if c < 0.5 else 0.9)))
    iso = IsotonicCalibrator.fit(pairs)
    values = [iso(c / 100) for c in range(0, 101)]
    assert values == sorted(values)
    assert iso(0.25) == pytest.approx(0.2, abs=0.05)
    assert iso(0.75) == pytest.approx(0.9, abs=0.05)
    after = ece([(iso(c), ok) for c, ok in pairs])
    assert after is not None
    assert after < 0.02


def test_isotonic_is_accepted_by_the_gates_and_versioned() -> None:
    from instinct.calibration import IsotonicCalibrator

    iso = IsotonicCalibrator.fit([(0.2, False), (0.4, False), (0.6, True), (0.9, True)] * 10)
    gated = Thresholded(Calibrated(Fixed(Answer("a", 0.9, "x")), iso), 0.5)
    assert gated.answer(_request()).choice == "a"
    assert gated.model.version.startswith("1+cal.iso.")


def test_calibrator_choice_falls_back_to_platt_when_a_class_is_thin() -> None:
    from instinct.calibration import IsotonicCalibrator, fit_calibrator

    thin = [(0.9, True)] * 200 + [(0.2, False)] * 5
    assert isinstance(fit_calibrator(thin, min_per_class=20), PlattCalibrator)
    plenty = [(0.9, True)] * 200 + [(0.2, False)] * 50
    assert isinstance(fit_calibrator(plenty, min_per_class=20), IsotonicCalibrator)
