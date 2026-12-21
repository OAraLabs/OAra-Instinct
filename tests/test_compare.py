"""The WP-3.4b comparison: a registry of candidates, all scored on the same rows."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import pytest

from instinct.candidates import REGISTRY, load
from instinct.corpus.export import BUNDLE_FORMAT
from instinct.eval.compare import coverage_curve, main, per_tool, top1_and_macro
from instinct.eval.harness import Item, Scored
from instinct.privacy import TERMS_ENV, PrivacyTermsMissing, filter_rows
from instinct.types import DecisionPoint, DecisionRequest, Option

CATALOG = [
    {"id": "bash", "description": "Run a shell command"},
    {"id": "read_file", "description": "Read a file"},
    {"id": "edit_file", "description": "Edit a file"},
]


def _row(rid: str, split: str, correct: list[str], goal: str = "check the logs") -> dict[str, Any]:
    return {
        "kind": "row",
        "id": rid,
        "split": split,
        "turn_ts": 1.0,
        "session": "s",
        "surface": "beacon",
        "turn": "t",
        "round": 1,
        "goal": goal,
        "goal_chars": len(goal),
        "trigger": "user",
        "prior": [
            {
                "tool": "bash",
                "ok": True,
                "exit_nonzero": False,
                "result_chars": 40,
                "truncated": False,
            }
        ],
        "model": "m",
        "chosen": correct,
        "correct": correct,
        "none_correct": not correct,
        "labeled": True,
        "outcomes": [],
    }


def _bundle(tmp_path: Path) -> Path:
    rows = []
    for split, n in (("train", 12), ("val", 10), ("test", 10)):
        for i in range(n):
            correct = [] if i % 5 == 4 else ["bash"] if i % 5 < 3 else ["read_file"]
            rows.append(_row(f"{split}-{i}", split, correct, goal=f"look at item {i}"))
    rows.append(_row("test-private", "test", ["bash"], goal="the final offer letter"))
    rows.append(_row("val-mail", "val", ["bash"], goal="send it to dev@example.com"))
    header = {
        "kind": "header",
        "format": BUNDLE_FORMAT,
        "catalog": CATALOG,
        "created_at": "2026-09-26T00:00:00Z",
        "sources": {},
        "splits": {},
    }
    path = tmp_path / "data" / "corpus" / "tool_choice.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in [header, *rows]) + "\n")
    return path


def _run(tmp_path: Path, candidates: str) -> dict[str, Any]:
    out = tmp_path / "data" / "results" / "wp34b"
    assert (
        main(
            [
                "--corpus",
                str(_bundle(tmp_path)),
                "--out-dir",
                str(out),
                "--candidates",
                candidates,
                "--offline",
            ]
        )
        == 0
    )
    report: dict[str, Any] = json.loads((out / "report.json").read_text())
    return report


# -- the registry -----------------------------------------------------------------------------


def test_every_registry_line_names_an_adapter_file_with_a_build() -> None:
    for name, module in REGISTRY.items():
        assert module.isidentifier(), name
        spec = importlib.util.find_spec(f"instinct.candidates.{module}")
        assert spec is not None, f"{name}: no adapter file candidates/{module}.py"


def test_the_stub_is_one_file_and_one_line() -> None:
    assert REGISTRY["stub"] == "stub"
    assert callable(load("stub"))


def test_an_unknown_candidate_is_refused() -> None:
    with pytest.raises(KeyError, match="nope"):
        load("nope")


# -- the runner -------------------------------------------------------------------------------


def test_the_stub_is_scored_and_reported(tmp_path: Path) -> None:
    report = _run(tmp_path, "stub")
    stub = report["candidates"]["stub"]
    assert stub["test"]["raw"]["all"]["n"] == 10  # the private row was dropped
    assert "calibrated" in stub["test"]
    assert set(stub["test"]["coverage"]) == {"0.5", "0.7", "0.8", "0.9", "0.95"}
    assert "cascade" in stub["test"]
    markdown = (tmp_path / "data" / "results" / "wp34b" / "report.md").read_text()
    assert "stub" in markdown
    # The gated row shows the gated rows' own ECE, not the ungated one.
    from instinct.eval.compare import render

    stub["test"]["gated"]["calibration"]["ece"] = 0.222
    stub["test"]["calibrated"]["calibration"]["ece"] = 0.111
    gated_row = next(
        line for line in render(report).splitlines() if line.startswith("| stub (calibrated,")
    )
    assert gated_row.split("|")[7].strip() == "0.222"
    bar = report["ship_bar"]["stub"]["lines"]
    assert bar["beats_floor_and_embeddings_on_macro"] == "pending"  # no kNN in this run
    assert bar["within_3_of_jev"] == "pending"
    assert bar["provenance_known"] == "fail"


def test_candidates_scored_later_join_the_same_report(tmp_path: Path) -> None:
    _run(tmp_path, "stub")
    report = _run(tmp_path, "majority,rules")
    assert set(report["candidates"]) == {"stub", "majority", "rules"}
    digests = {c["rows_digest"] for c in report["candidates"].values()}
    assert len(digests) == 1  # the same rows, or it isn't the same report


def test_a_candidate_scored_on_other_rows_is_left_out(tmp_path: Path) -> None:
    _run(tmp_path, "stub")
    stale = tmp_path / "data" / "results" / "wp34b" / "candidates" / "stub.json"
    data = json.loads(stale.read_text())
    data["rows_digest"] = "something-else"
    stale.write_text(json.dumps(data))
    report = _run(tmp_path, "majority")
    assert set(report["candidates"]) == {"majority"}
    assert report["meta"]["left_out_other_rows"] == ["stub"]


def test_the_report_counts_what_the_filter_dropped_and_prints_no_goal(tmp_path: Path) -> None:
    report = _run(tmp_path, "stub")
    assert report["meta"]["privacy"]["dropped"] == {"test": 1}
    assert report["meta"]["privacy"]["labeled_dropped"] == {"test": 1}
    assert report["meta"]["privacy"]["redacted"] == {"val": 1}
    out = tmp_path / "data" / "results" / "wp34b"
    for path in out.rglob("*"):
        if path.is_file():
            text = path.read_text()
            assert "look at item" not in text
            assert "offer letter" not in text
            assert "example.com" not in text


def test_the_done_signal_baseline_runs_on_the_same_rows(tmp_path: Path) -> None:
    report = _run(tmp_path, "stub")
    probe = report["meta"]["done_signal_baseline"]
    assert probe["n"] == 10
    assert probe["facts"] is True


# -- the metrics ------------------------------------------------------------------------------


def _item(rid: str, correct: str | None) -> Item:
    request = DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE,
        table_id="t",
        options=(Option("tool:bash"), Option("tool:read_file")),
    )
    return Item(
        rid,
        request,
        frozenset({correct} if correct else set()),
        correct is None,
        correct or "abstain",
    )


def _s(rid: str, none: bool, right: bool | None, conf: float | None = 0.9) -> Scored:
    return Scored(rid, none, "abstain" if right is None else "tool:x", conf, True, right, 1.0)


def test_top1_counts_abstains_as_misses_and_macro_averages_tools() -> None:
    items = [
        _item("a", "tool:bash"),
        _item("b", "tool:bash"),
        _item("c", "tool:read_file"),
        _item("d", None),
    ]
    scored = [
        _s("a", False, True),
        _s("b", False, None),
        _s("c", False, True),
        _s("d", True, False),
    ]
    tools = per_tool(items, scored)
    assert tools == {"bash": {"n": 2, "right": 1}, "read_file": {"n": 1, "right": 1}}
    top1, macro = top1_and_macro(items, scored)
    assert top1 == pytest.approx(2 / 3)  # rows with a correct tool; the abstain is a miss
    assert macro == pytest.approx((0.5 + 1.0) / 2)


def test_coverage_curve_answers_only_at_or_above_each_threshold() -> None:
    scored = [
        _s("a", False, True, 0.95),
        _s("b", False, False, 0.85),
        _s("c", False, True, 0.6),
        _s("d", True, None, None),
    ]
    curve = coverage_curve(scored, (0.5, 0.9))
    assert curve["0.5"] == {"answered": 3, "coverage": 0.75, "accuracy": pytest.approx(2 / 3)}
    assert curve["0.9"] == {"answered": 1, "coverage": 0.25, "accuracy": 1.0}


def test_filter_rows_drops_and_redacts_and_counts_only(tmp_path: Path) -> None:
    rows = [
        _row("a", "test", ["bash"], "fine"),
        _row("b", "test", ["bash"], "review the offer letter"),
        _row("c", "val", ["bash"], "call 555-123-4567"),
    ]
    missing = tmp_path / "no_terms.txt"
    kept, stats = filter_rows(rows, terms_path=missing)
    assert [r["id"] for r in kept] == ["a", "c"]
    assert kept[1]["goal"] == "call [phone]"
    assert rows[2]["goal"] == "call 555-123-4567"  # the input rows aren't changed
    assert stats == {
        "dropped": {"test": 1},
        "redacted": {"val": 1},
        "filter": "pii-filter/1",
        "site_terms_loaded": False,
        "site_terms_sha256": None,
    }


def test_compare_hosted_candidates_fail_closed_without_site_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _bundle(tmp_path)
    out = tmp_path / "data" / "results" / "wp34b"
    missing = tmp_path / "missing_terms.txt"
    monkeypatch.setenv(TERMS_ENV, str(missing))

    for hosted in ("jev", "clm"):
        with pytest.raises(PrivacyTermsMissing):
            main(
                [
                    "--corpus",
                    str(bundle),
                    "--data-dir",
                    str(tmp_path / "data"),
                    "--out-dir",
                    str(out),
                    "--candidates",
                    hosted,
                ]
            )

    # Local-only scoring is unaffected when site terms file is absent.
    assert (
        main(
            [
                "--corpus",
                str(bundle),
                "--data-dir",
                str(tmp_path / "data"),
                "--out-dir",
                str(out),
                "--candidates",
                "stub",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert report["meta"]["privacy"]["site_terms_loaded"] is False
    assert report["meta"]["privacy"]["site_terms_sha256"] is None


def test_compare_records_site_terms_sha256_without_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _bundle(tmp_path)
    out = tmp_path / "data" / "results" / "wp34b"
    terms = tmp_path / "site_terms.txt"
    raw = "[strong]\nproject-orchid\n"
    terms.write_text(raw, encoding="utf-8")
    expected_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    monkeypatch.setenv(TERMS_ENV, str(terms))

    assert (
        main(
            [
                "--corpus",
                str(bundle),
                "--data-dir",
                str(tmp_path / "data"),
                "--out-dir",
                str(out),
                "--candidates",
                "stub",
            ]
        )
        == 0
    )
    report = json.loads((out / "report.json").read_text())
    assert report["meta"]["privacy"]["site_terms_loaded"] is True
    assert report["meta"]["privacy"]["site_terms_sha256"] == expected_sha
    for path in out.rglob("*"):
        if path.is_file():
            assert "project-orchid" not in path.read_text()


def test_tune_only_never_touches_test_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from instinct.candidates import Candidate, Context
    from instinct.candidates.stub import FirstOption
    from instinct.eval import compare

    seen: list[str] = []

    class Spy(FirstOption):
        def answer(self, request: DecisionRequest) -> Any:
            seen.append(request.table_id)
            return super().answer(request)

    prepared: list[int] = []

    def build(ctx: Context) -> Candidate:
        test_ids = {id(i.request) for i in ctx.test}

        def prepare(items: Any) -> dict[str, Any]:
            prepared.append(sum(id(i.request) in test_ids for i in items))
            return {}

        def done(request: DecisionRequest) -> float:
            assert id(request) not in test_ids
            return 0.5

        return Candidate(
            "spy", Spy(), prepare=prepare, done_score=done, meta={"criteria": "v9.test"}
        )

    monkeypatch.setattr(compare, "load", lambda name: build)
    monkeypatch.setattr(compare, "sends_off_machine", lambda _name: False)
    out = tmp_path / "data" / "results" / "wp34b"
    assert (
        main(
            [
                "--corpus",
                str(_bundle(tmp_path)),
                "--out-dir",
                str(out),
                "--candidates",
                "spy",
                "--tune-only",
            ]
        )
        == 0
    )
    assert prepared == [0]  # nothing from test was prepared (sent)
    assert len(seen) == 11  # the tune rows, once each
    result = json.loads((out / "tune" / "spy.v9.test.json").read_text())
    assert "test" not in result
    assert result["privacy"]["filter"] == "pii-filter/1"
    assert "site_terms_loaded" in result["privacy"]
    assert "site_terms_sha256" in result["privacy"]
    assert result["tune"]["raw"]["all"]["n"] == 11
    assert "done_signal" in result
    confusion = result["tune"]["confusion"]
    assert sum(sum(row.values()) for row in confusion.values()) == 11
    assert "macro" in result["tune"]["line1"]
    assert result["tune"]["line1"]["floor_top1"] is not None
    assert not (out / "report.json").exists()


# -- the ship bar -----------------------------------------------------------------------------


def test_accuracy_at_coverage_takes_the_most_confident_answers() -> None:
    from instinct.eval.compare import accuracy_at_coverage

    rows = [("a", 0.9, True), ("b", 0.8, False), ("c", 0.7, True), ("d", 0.6, True)]
    assert accuracy_at_coverage(rows, n=4, coverage=0.5) == pytest.approx(0.5)  # a, b
    assert accuracy_at_coverage(rows, n=4, coverage=1.0) == pytest.approx(0.75)
    assert accuracy_at_coverage(rows, n=8, coverage=0.75) is None  # it can't reach 6 of 8


def test_the_margin_ci_resamples_whole_turns() -> None:
    from instinct.eval.compare import paired_margin

    # b is right on 3 more rows of 20; the rows come in 5 turns.
    a = {f"r{i}": i % 4 != 0 for i in range(20)}
    b = {f"r{i}": i % 4 != 0 or i in (0, 4, 8) for i in range(20)}
    turn = {f"r{i}": f"t{i // 4}" for i in range(20)}
    margin, lo, hi = paired_margin(b, a, turn, resamples=500, seed=1)
    assert margin == pytest.approx(3 / 20)
    assert 0 <= lo <= margin <= hi
    assert paired_margin(b, a, turn, resamples=500, seed=1) == (margin, lo, hi)  # seeded


def test_ship_bar_lines_pass_and_fail_on_their_own_numbers() -> None:
    from instinct.eval.compare import ship_bar_line

    line = ship_bar_line(line1="pass", jev_gap=-0.02, ece=0.03, p95_ms=120.0, provenance="known: x")
    assert line == {
        "beats_floor_and_embeddings_on_macro": "pass",
        "within_3_of_jev": "pass",
        "ece_le_0.05": "pass",
        "p95_le_150ms": "pass",
        "provenance_known": "pass",
    }
    worse = ship_bar_line(line1="fail", jev_gap=None, ece=0.08, p95_ms=230.0, provenance="unknown")
    assert worse == {
        "beats_floor_and_embeddings_on_macro": "fail",
        "within_3_of_jev": "pending",
        "ece_le_0.05": "fail",
        "p95_le_150ms": "fail",
        "provenance_known": "fail",
    }


# -- the new line 1: macro accuracy over tools with >= 20 rows, the rest pooled -----------------


def test_tools_under_twenty_rows_pool_into_other() -> None:
    from instinct.eval.compare import tool_groups

    labels = {f"b{i}": "bash" for i in range(25)} | {f"e{i}": "edit_file" for i in range(20)}
    labels |= {f"w{i}": "web_fetch" for i in range(19)} | {"m0": "memory"}
    groups = tool_groups(labels)
    assert groups == {
        "bash": "bash",
        "edit_file": "edit_file",
        "web_fetch": "other",
        "memory": "other",
    }


def test_grouped_macro_is_the_mean_recall_over_groups() -> None:
    from instinct.eval.compare import grouped_recall, macro_of

    labels = {"a": "bash", "b": "bash", "c": "edit_file", "d": "memory", "e": "glob"}
    groups = {"bash": "bash", "edit_file": "edit_file", "memory": "other", "glob": "other"}
    right = {"a": True, "b": False, "c": True, "d": False, "e": True}
    recall = grouped_recall(right, labels, groups)
    assert recall == {
        "bash": {"n": 2, "right": 1},
        "edit_file": {"n": 1, "right": 1},
        "other": {"n": 2, "right": 1},
    }
    assert macro_of(recall) == pytest.approx((0.5 + 1.0 + 0.5) / 3)


def test_the_macro_margin_resamples_turns_and_is_seeded() -> None:
    from instinct.eval.compare import paired_macro_margin

    labels = {f"r{i}": ("bash" if i < 30 else "edit_file") for i in range(40)}
    groups = {"bash": "bash", "edit_file": "edit_file"}
    a = {f"r{i}": i < 30 for i in range(40)}  # always-bash: 1.0 on bash, 0 on edit_file
    b = {f"r{i}": (i < 27) or i >= 35 for i in range(40)}  # 0.9 on bash, 0.5 on edit_file
    turn = {f"r{i}": f"t{i // 5}" for i in range(40)}
    margin, lo, hi = paired_macro_margin(b, a, labels, groups, turn, resamples=400, seed=2)
    assert margin == pytest.approx((0.9 + 0.5) / 2 - (1.0 + 0.0) / 2)
    assert lo <= margin <= hi
    assert paired_macro_margin(b, a, labels, groups, turn, resamples=400, seed=2) == (
        margin,
        lo,
        hi,
    )


def test_line_one_needs_the_macro_interval_above_zero_and_top1_at_the_floor() -> None:
    from instinct.eval.compare import line_one

    assert line_one(macro_margin=(0.05, 0.01, 0.09), top1=0.80, floor_top1=0.79) == "pass"
    assert line_one(macro_margin=(0.05, -0.01, 0.11), top1=0.80, floor_top1=0.79) == "fail"
    # Better macro, but it gives up plain top-1 below always-bash: fails.
    assert line_one(macro_margin=(0.20, 0.10, 0.30), top1=0.70, floor_top1=0.79) == "fail"
    assert line_one(macro_margin=None, top1=0.80, floor_top1=0.79) == "pending"


def test_non_bash_rows_are_those_where_bash_is_not_a_correct_answer() -> None:
    from instinct.eval.compare import non_bash_accuracy

    correct = {
        "a": {"tool:bash"},
        "b": {"tool:edit_file"},
        "c": {"tool:bash", "tool:read_file"},
        "d": {"tool:read_file"},
    }
    right = {"a": True, "b": True, "c": True, "d": False}
    assert non_bash_accuracy(right, correct) == {"n": 2, "right": 1, "accuracy": 0.5}


def test_every_registered_candidate_declares_sends_off_machine() -> None:
    import importlib

    from instinct.candidates import REGISTRY, sends_off_machine

    for name, module_name in REGISTRY.items():
        mod = importlib.import_module(f"instinct.candidates.{module_name}")
        assert isinstance(getattr(mod, "SENDS_OFF_MACHINE", None), bool)
        assert sends_off_machine(name) is mod.SENDS_OFF_MACHINE
    assert sends_off_machine("jev") is True
    assert sends_off_machine("clm") is True
    assert sends_off_machine("stub") is False


def test_compare_tune_only_fails_closed_for_hosted_and_offline_jev_does_not_require_terms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from instinct.candidates import Candidate, Context
    from instinct.candidates.stub import FirstOption
    from instinct.eval import compare

    bundle = _bundle(tmp_path)
    out = tmp_path / "data" / "results" / "wp34b"
    missing = tmp_path / "missing_terms.txt"
    monkeypatch.setenv(TERMS_ENV, str(missing))

    with pytest.raises(PrivacyTermsMissing):
        main(
            [
                "--corpus",
                str(bundle),
                "--data-dir",
                str(tmp_path / "data"),
                "--out-dir",
                str(out),
                "--candidates",
                "jev",
                "--tune-only",
            ]
        )

    # Offline hosted replay does not require the site terms file.
    def _offline_jev(ctx: Context) -> Candidate:
        assert ctx.offline is True
        return Candidate("jev", FirstOption(), meta={"criteria": "v1"})

    monkeypatch.setattr(compare, "load", lambda _name: _offline_jev)
    assert (
        main(
            [
                "--corpus",
                str(bundle),
                "--data-dir",
                str(tmp_path / "data"),
                "--out-dir",
                str(out),
                "--candidates",
                "jev",
                "--offline",
                "--tune-only",
            ]
        )
        == 0
    )
    tune_json = json.loads((out / "tune" / "jev.v1.json").read_text())
    assert tune_json["privacy"]["site_terms_loaded"] is False
    assert tune_json["privacy"]["site_terms_sha256"] is None
