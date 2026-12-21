"""WP-3.2: the tool-selection corpus export, on synthetic snapshots only."""

from __future__ import annotations

import hashlib
import io
import json
import sqlite3
from pathlib import Path

import pytest

from corpus_fixtures import (
    FINAL_MARK,
    INPUT_MARK,
    OUTPUT_MARK,
    THINKING_MARK,
    Builder,
    Call,
    Turn,
)
from instinct.corpus import export as ex

T0 = 1_790_000_000.0  # 2026-09 or so; only the order matters


def _build(tmp_path: Path, sessions: dict[str, list[Turn]], **kw: bool) -> Builder:
    b = Builder(tmp_path, **kw)
    for session_id, turns in sessions.items():
        b.session(session_id, turns)
    b.close()
    return b


def _one_turn(tmp_path: Path) -> Builder:
    return _build(
        tmp_path,
        {
            "beacon:s1": [
                Turn(
                    "please check the deploy script",
                    T0,
                    [[Call("bash")], [Call("read_file")], "final"],
                )
            ]
        },
    )


def _rows(b: Builder, **kw: object) -> list[ex.Row]:
    bundle = ex.export(b.telemetry_path, b.lcm_path, **kw)  # type: ignore[arg-type]
    return bundle.rows


def test_one_row_per_round_with_decision_time_context(tmp_path: Path) -> None:
    rows = _rows(_one_turn(tmp_path), val_frac=0.0, test_frac=0.0)
    assert [r["round"] for r in rows] == [0, 1, 2]
    first, second, final = rows
    assert first["goal"] == "please check the deploy script"
    assert first["prior"] == []
    assert first["chosen"] == ["bash"]
    assert first["correct"] == ["bash"]
    assert not first["none_correct"]
    bash = {
        "tool": "bash",
        "ok": True,
        "exit_nonzero": False,
        "result_chars": len(OUTPUT_MARK),
        "truncated": False,
    }
    read = {**bash, "tool": "read_file", "exit_nonzero": None, "truncated": None}
    assert second["prior"] == [bash]
    assert second["correct"] == ["read_file"]
    # The round that answered in text: no tool was the right call.
    assert final["none_correct"]
    assert final["correct"] == []
    assert final["chosen"] == []
    assert final["labeled"]
    assert final["prior"] == [bash, read]
    assert {r["surface"] for r in rows} == {"beacon"}


def test_nothing_after_the_decision_leaks_into_a_row(tmp_path: Path) -> None:
    rows = _rows(_one_turn(tmp_path), val_frac=0.0, test_frac=0.0)
    blob = json.dumps(rows)
    for mark in (THINKING_MARK, INPUT_MARK, OUTPUT_MARK, FINAL_MARK):
        assert mark not in blob
    # The raw session id is hashed: a telegram id is a chat id.
    assert "beacon:s1" not in blob


def test_only_successful_outcomes_are_labels(tmp_path: Path) -> None:
    b = _build(
        tmp_path,
        {
            "telegram:9": [
                Turn(
                    "x",
                    T0,
                    [
                        [Call("bash", ok=False, error_type="tool_error")],
                        [Call("bash", ok=False, error_type="nonzero_exit"), Call("read_file")],
                        "final",
                    ],
                )
            ]
        },
    )
    failed, mixed, _ = _rows(b, val_frac=0.0, test_frac=0.0)
    assert failed["chosen"] == ["bash"]
    assert failed["correct"] == []
    assert not failed["labeled"]
    assert not failed["none_correct"]
    assert mixed["correct"] == ["read_file"]
    assert mixed["labeled"]
    assert [o["error_type"] for o in mixed["outcomes"]] == ["nonzero_exit", None]


def test_transcripts_are_read_in_insertion_order_not_turn_index(tmp_path: Path) -> None:
    # LCM's turn_index restarts (the live snapshot has 7,468 duplicates);
    # rowid order is the order rows were persisted. Two batches written for
    # one session, both numbered from 0, must not interleave.
    b = Builder(tmp_path)
    b.session("beacon:s", [Turn("first", T0, [[Call("bash")], "final"])])
    b.session("beacon:s", [Turn("second", T0 + 1000, [[Call("read_file")], "final"])])
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert [(r["goal"], r["round"], r["correct"], r["none_correct"]) for r in rows] == [
        ("first", 0, ["bash"], False),
        ("first", 1, [], True),
        ("second", 0, ["read_file"], False),
        ("second", 1, [], True),
    ]
    assert all(o["source"] == "telemetry" for r in rows for o in r["outcomes"])


def test_outcome_comes_from_telemetry_when_aligned_else_from_lcm(tmp_path: Path) -> None:
    b = _build(
        tmp_path,
        {"desktop:a": [Turn("x", T0, [[Call("bash"), Call("grep", in_telemetry=False)], "final"])]},
    )
    row = _rows(b, val_frac=0.0, test_frac=0.0)[0]
    assert [(o["tool"], o["source"]) for o in row["outcomes"]] == [
        ("bash", "telemetry"),
        ("grep", "lcm"),
    ]
    assert row["correct"] == ["bash", "grep"]


def test_time_holdout_newest_turns_are_test_and_turns_never_split(tmp_path: Path) -> None:
    turns = [Turn(f"goal {i}", T0 + i * 1000, [[Call("bash")], "final"]) for i in range(10)]
    b = _build(tmp_path, {"beacon:s": turns})
    bundle = ex.export(b.telemetry_path, b.lcm_path, val_frac=0.2, test_frac=0.2)
    by_split: dict[str, list[ex.Row]] = {"train": [], "val": [], "test": []}
    for row in bundle.rows:
        by_split[row["split"]].append(row)
    assert {r["goal"] for r in by_split["test"]} == {"goal 8", "goal 9"}
    assert {r["goal"] for r in by_split["val"]} == {"goal 6", "goal 7"}
    assert max(r["turn_ts"] for r in by_split["train"]) < min(r["turn_ts"] for r in by_split["val"])
    assert max(r["turn_ts"] for r in by_split["val"]) < min(r["turn_ts"] for r in by_split["test"])
    turns_seen: dict[str, set[str]] = {}
    for row in bundle.rows:
        turns_seen.setdefault(row["turn"], set()).add(row["split"])
    assert all(len(s) == 1 for s in turns_seen.values())


def test_rows_come_out_in_time_order_not_shuffled(tmp_path: Path) -> None:
    turns = [Turn(f"g{i}", T0 + i * 1000, [[Call("bash")], "final"]) for i in range(5)]
    b = _build(tmp_path, {"beacon:s": turns})
    rows = _rows(b)
    assert [r["turn_ts"] for r in rows] == sorted(r["turn_ts"] for r in rows)


def test_synthetic_and_ephemeral_telemetry_rows_are_not_decisions(tmp_path: Path) -> None:
    b = Builder(tmp_path)
    b.session("beacon:s", [Turn("x", T0, [[Call("bash")], "final"])])
    b.telemetry_row(ts=T0 + 2, tool="_loop_transition", ok=True, session_id=None)
    b.telemetry_row(ts=T0 + 3, tool="read_file", ok=True, session_id=None)  # ephemeral
    b.close()
    bundle = ex.export(b.telemetry_path, b.lcm_path)
    source = bundle.header["stats"]["source"]
    assert source["telemetry_synthetic_rows"] == 1
    assert source["telemetry_rows_without_session"] == 1
    assert len(bundle.rows) == 2


def test_turns_before_telemetry_had_session_ids_are_left_out(tmp_path: Path) -> None:
    b = Builder(tmp_path)
    # A June turn persisted to LCM, before tool_calls carried session_id.
    b.lcm_row("telegram:1", 0, "user", T0 - 90 * 86400, [{"type": "text", "text": "old"}], "old")
    b.lcm_row("telegram:1", 1, "assistant", T0 - 90 * 86400 + 5, [{"type": "text", "text": "hi"}])
    b.session("telegram:2", [Turn("new", T0, [[Call("bash")], "final"])])
    b.close()
    bundle = ex.export(b.telemetry_path, b.lcm_path)
    assert {r["goal"] for r in bundle.rows} == {"new"}
    assert bundle.header["stats"]["exclusions"]["turns_before_session_era"] == 1


def test_probe_and_smoke_sessions_are_excluded_by_default(tmp_path: Path) -> None:
    b = _build(
        tmp_path,
        {
            "smoke:1": [Turn("x", T0, [[Call("bash")], "final"])],
            "probe:1": [Turn("x", T0 + 100, [[Call("bash")], "final"])],
            "ios:1": [Turn("x", T0 + 200, [[Call("bash")], "final"])],
        },
    )
    assert {r["surface"] for r in _rows(b)} == {"ios"}


def test_catalog_holds_tools_that_ever_succeeded_with_their_descriptions(tmp_path: Path) -> None:
    b = _build(
        tmp_path,
        {
            "beacon:s": [
                Turn("x", T0, [[Call("bash")], [Call("hallucinated_tool", ok=False)], "final"])
            ]
        },
    )
    bundle = ex.export(b.telemetry_path, b.lcm_path)
    assert bundle.header["catalog"] == [{"id": "bash", "description": "Run a shell command"}]


def test_export_refuses_a_file_that_is_not_a_snapshot(tmp_path: Path) -> None:
    b = _build(tmp_path, {"beacon:s": [Turn("x", T0, ["final"])]}, marker=False)
    with pytest.raises(ex.Refused, match="not a snapshot"):
        ex.export(b.telemetry_path, b.lcm_path)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_snapshot_copies_with_the_backup_api_and_never_writes_the_source(tmp_path: Path) -> None:
    live = tmp_path / "live" / "telemetry.db"
    live.parent.mkdir()
    conn = sqlite3.connect(live)
    conn.execute("CREATE TABLE t (x INTEGER)")
    conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(5000)])
    conn.commit()
    conn.close()
    before = _sha(live)
    dest = tmp_path / "data" / "snap" / "telemetry.db"
    meta = ex.snapshot(live, dest, pages_per_step=4, pause_s=0.0)
    assert _sha(live) == before
    assert sorted(p.name for p in live.parent.iterdir()) == ["telemetry.db"]
    copy = ex.open_snapshot(dest)
    assert copy.execute("SELECT count(*) FROM t").fetchone() == (5000,)
    assert meta["method"] == "sqlite3 backup API, read-only source"
    assert meta["steps"] > 1  # the lock is taken and released per step


def test_snapshot_refuses_to_overwrite(tmp_path: Path) -> None:
    live = tmp_path / "a.db"
    sqlite3.connect(live).close()
    dest = tmp_path / "b.db"
    dest.write_bytes(b"")
    with pytest.raises(ex.Refused):
        ex.snapshot(live, dest)


def test_corpus_is_written_only_to_stdout_or_under_a_data_dir(tmp_path: Path) -> None:
    b = _one_turn(tmp_path)
    bundle = ex.export(b.telemetry_path, b.lcm_path)
    with pytest.raises(ex.Refused, match="data"):
        ex.write_bundle(bundle, tmp_path / "corpus.jsonl")
    target = tmp_path / "data" / "corpus" / "tool_choice.jsonl"
    ex.write_bundle(bundle, target)
    header, rows = ex.read_bundle(target)
    assert header["format"] == ex.BUNDLE_FORMAT
    assert rows == bundle.rows
    buffer = io.StringIO()
    ex.write_bundle(bundle, buffer)
    assert buffer.getvalue() == target.read_text()


def test_stats_are_aggregate_and_examples_are_redacted(tmp_path: Path) -> None:
    b = _one_turn(tmp_path)
    bundle = ex.export(b.telemetry_path, b.lcm_path)
    stats = bundle.header["stats"]
    assert "please check" not in json.dumps(stats)
    assert stats["rows"]["total"] == 3
    assert stats["rows"]["none_correct"] == 1
    assert stats["rows"]["none_correct_share"] == pytest.approx(1 / 3)
    assert stats["class_balance"]["all"] == {"bash": 1, "read_file": 1}
    examples = ex.redacted_examples(bundle.rows, 2)
    assert "please check" not in json.dumps(examples)
    assert examples[0]["goal"] == "<redacted: 30 chars, 5 words>"


def test_main_prints_only_aggregates_to_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    b = _one_turn(tmp_path)
    out = tmp_path / "data" / "c.jsonl"
    code = ex.main(
        [
            "export",
            "--telemetry",
            str(b.telemetry_path),
            "--lcm",
            str(b.lcm_path),
            "--out",
            str(out),
            "--examples",
            "2",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "please check" not in captured.err
    assert json.loads(captured.err)["stats"]["rows"]["total"] == 3


def test_prior_calls_carry_result_facts_never_result_text(tmp_path: Path) -> None:
    passed = "all 12 tests passed"
    b = _build(
        tmp_path,
        {
            "beacon:f": [
                Turn(
                    "x",
                    T0,
                    [
                        [Call("bash", result=passed)],
                        [
                            Call(
                                "bash",
                                ok=False,
                                error_type="nonzero_exit",
                                result="E" * 40 + "\n...[truncated]...",
                            )
                        ],
                        [Call("read_file", result="[microcompacted] line1...\nsummary")],
                        [Call("grep", ok=False, in_telemetry=False, result="boom")],
                        "final",
                    ],
                )
            ]
        },
    )
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert rows[-1]["prior"] == [
        # bash: is_error == (returncode != 0), so a success means exit 0.
        {"tool": "bash", "ok": True, "exit_nonzero": False, "result_chars": 19, "truncated": False},
        {"tool": "bash", "ok": False, "exit_nonzero": True, "result_chars": 58, "truncated": True},
        # Microcompacted: the stored text is a stub, so size and truncation are unknown.
        {
            "tool": "read_file",
            "ok": True,
            "exit_nonzero": None,
            "result_chars": None,
            "truncated": None,
        },
        # Only bash records an exit code.
        {"tool": "grep", "ok": False, "exit_nonzero": None, "result_chars": 4, "truncated": None},
    ]
    assert passed not in json.dumps(rows)
    facts = ex.export(b.telemetry_path, b.lcm_path).header["stats"]["context_fields"]["prior_facts"]
    assert facts["calls"] == 10  # 0 + 1 + 2 + 3 + 4 earlier calls across the five rounds
    assert facts["result_chars_known_share"] == pytest.approx(8 / 10)


@pytest.mark.parametrize(
    ("tool", "result", "truncated"),
    [
        # Tools whose every own cut carries a marker: no marker means not cut.
        ("bash", "x\n...[truncated]...", True),
        ("bash", "all passed", False),
        ("web_fetch", "x\n...[truncated]", True),
        ("browser", "page text", False),
        ("vault_search", "a\nb\n(3 further match(es) not shown - refine the query)", True),
        ("vault_read", "# brain vault: a.md [chars 0-100 of 900]\n[partial view - 800 chars", True),
        ("vault_read", "# brain vault: a.md (120 chars)\n\nbody", False),
        ("wiki_query", "[wiki_query: 2 of 5 relevant page(s), bounded to ~8K tokens]\n\nx", True),
        ("wiki_query", "[wiki_query: 3 of 3 relevant page(s), bounded to ~8K tokens]\n\nx", False),
        # Tools that can cut silently (read_file's 200 lines, grep's limit):
        # a marker proves a cut, its absence proves nothing.
        ("read_file", "just some lines", None),
        ("grep", "a:1:x", None),
        # Open code's own truncation layers, for any tool, where they write them.
        ("read_file", "[... 12 lines truncated ...]\nx", True),
        ("read_file", "a\n[... 40 lines truncated ...]\nb", True),
        ("grep", "a\n[... 40 more results truncated ...]", True),
        (
            "read_file",
            "a\n[... 9 chars omitted ...]\nb\n[truncated by the per-result budget: kept x]",
            True,
        ),
        ("grep", "a\n[truncated to fit the per-turn tool-result budget - 3 results]", True),
        ("lcm_expand_query", "x\n  ... and 4 more source message(s) (use lcm_expand)", True),
        # Prometheus's own source, read back, quotes these markers mid-text: not a cut.
        ("read_file", 'x = "\\n[truncated by the per-result budget: kept the first "\nmore', None),
        ("bash", 'grep says "\\n...[truncated]..." in bash.py\nnext line', False),
    ],
)
def test_truncation_is_known_only_where_open_code_always_marks_it(
    tool: str, result: str, truncated: bool | None
) -> None:
    assert ex.result_facts(result, tool) == (len(result), truncated)


def test_a_microcompacted_stub_has_no_size_and_no_truncation_fact() -> None:
    assert ex.result_facts("[microcompacted] line1...\nsummary", "read_file") == (None, None)


def _text(t: str) -> list[dict[str, object]]:
    return [{"type": "text", "text": t}]


def _use(i: str, name: str) -> list[dict[str, object]]:
    return [{"type": "tool_use", "id": i, "name": name, "input": {}}]


def _res(i: str, ok: bool = True, text: str = "fine") -> list[dict[str, object]]:
    return [{"type": "tool_result", "tool_use_id": i, "content": text, "is_error": not ok}]


def test_for_now_a_message_sent_mid_run_is_placed_in_persist_order(tmp_path: Path) -> None:
    # Beacon persists a message sent mid-run at once; the running turn's own
    # rows are persisted at its end, so rowid order puts the new message
    # before them. turn_index would restore the prompt order, but LCM's
    # turn_index has a defect (duplicates in 16 of 112 sessions, 2026-09-26),
    # so /4 reads persist order until the fix deploys. The cost is this case:
    # the interrupted run's rounds pair with the later message. The LCM
    # audit counted ~660 such mid-turn rows, mostly in sessions with
    # duplicates (3 in the others).
    b = Builder(tmp_path)
    s = "beacon:m"
    b.lcm_row(s, 0, "user", T0, _text("first request"), "first request")
    b.lcm_row(s, 3, "user", T0 + 5, _text("second request"), "second request")  # early
    b.lcm_row(s, 1, "assistant", T0 + 10, _use("a", "bash"))
    b.lcm_row(s, 2, "user", T0 + 10, _res("a"))
    b.lcm_row(s, 4, "assistant", T0 + 10, _use("b", "read_file"))
    b.lcm_row(s, 5, "user", T0 + 10, _res("b"))
    b.lcm_row(s, 6, "assistant", T0 + 10, _text("done"))
    b.telemetry_row(ts=T0 + 2, tool="bash", ok=True, session_id=s)
    b.telemetry_row(ts=T0 + 7, tool="read_file", ok=True, session_id=s)
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert [(r["goal"], r["chosen"]) for r in rows] == [
        ("second request", ["bash"]),
        ("second request", ["read_file"]),
        ("second request", []),
    ]


def test_a_recorded_daemon_restart_starts_a_new_lifetime_and_the_goal_scan_stops_there(
    tmp_path: Path,
) -> None:
    # After a restart (rehydrate off by default) the daemon's history is
    # empty. An injected first message then has no human message before it
    # in the daemon's list: its goal is "". The restart is telemetry's
    # record of the daemon registering its tools, never a turn_index reset.
    b = Builder(tmp_path)
    s = "telegram:r"
    b.lcm_row(s, 0, "user", T0, _text("before the restart"), "before the restart")
    b.lcm_row(s, 1, "assistant", T0 + 5, _text("ok"))
    b.daemon_start(T0 + 50)
    b.lcm_row(
        s,
        0,
        "user",
        T0 + 100,
        _text("task finished"),
        "task finished",
        provenance="task_supervisor",
    )
    b.lcm_row(s, 1, "assistant", T0 + 110, _use("c", "bash"))
    b.lcm_row(s, 2, "user", T0 + 110, _res("c"))
    b.lcm_row(s, 3, "assistant", T0 + 110, _text("reported"))
    b.telemetry_row(ts=T0 + 105, tool="bash", ok=True, session_id=s)
    # Another session's call opens the session-id era before the first lifetime.
    b.telemetry_row(ts=T0 - 10, tool="bash", ok=True, session_id="beacon:elsewhere")
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    # Scanning the whole LCM history would have found "before the restart":
    # the first lifetime used no tools, so no tool-result carrier sits between.
    assert [(r["goal"], r["trigger"], r["round"]) for r in rows] == [
        ("before the restart", "user", 0),
        ("", "task_supervisor", 0),
        ("", "task_supervisor", 1),
    ]


def test_mid_run_orchestrator_feedback_continues_the_run(tmp_path: Path) -> None:
    b = Builder(tmp_path)
    s = "beacon:o"
    b.lcm_row(s, 0, "user", T0, _text("fix it"), "fix it")
    b.lcm_row(s, 1, "assistant", T0 + 9, _use("a", "bash"))
    b.lcm_row(s, 2, "user", T0 + 9, _res("a"))
    b.lcm_row(
        s, 3, "user", T0 + 9, _text("your last call was malformed"), "x", provenance="orchestrator"
    )
    b.lcm_row(s, 4, "assistant", T0 + 9, _use("b", "read_file"))
    b.lcm_row(s, 5, "user", T0 + 9, _res("b"))
    b.lcm_row(s, 6, "assistant", T0 + 9, _text("done"))
    b.telemetry_row(ts=T0 + 1, tool="bash", ok=True, session_id=s)
    b.telemetry_row(ts=T0 + 2, tool="read_file", ok=True, session_id=s)
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert [(r["goal"], r["trigger"], r["round"], len(r["prior"])) for r in rows] == [
        ("fix it", "user", 0, 0),
        ("fix it", "user", 1, 1),
        ("fix it", "user", 2, 2),
    ]


def test_same_name_calls_in_one_round_keep_their_own_outcomes(tmp_path: Path) -> None:
    # Read-only tools run first, so telemetry's order within a round is not
    # the transcript's. LCM's is_error is exact per call; telemetry adds the
    # exit fact only to the call it really belongs to.
    b = Builder(tmp_path)
    s = "beacon:a"
    b.lcm_row(s, 0, "user", T0, _text("go"), "go")
    b.lcm_row(
        s, 1, "assistant", T0 + 9, [*_use("a", "bash"), *_use("r", "read_file"), *_use("b", "bash")]
    )
    b.lcm_row(s, 2, "user", T0 + 9, [*_res("a", ok=False), *_res("r"), *_res("b")])
    b.lcm_row(s, 3, "assistant", T0 + 9, _text("done"))
    b.telemetry_row(ts=T0 + 1, tool="read_file", ok=True, session_id=s)
    b.telemetry_row(ts=T0 + 2, tool="bash", ok=False, session_id=s, error_type="nonzero_exit")
    b.telemetry_row(ts=T0 + 3, tool="bash", ok=True, session_id=s)
    b.close()
    outcomes = _rows(b, val_frac=0.0, test_frac=0.0)[0]["outcomes"]
    assert [(o["tool"], o["ok"], o["exit_nonzero"], o["source"]) for o in outcomes] == [
        ("bash", False, True, "telemetry"),
        ("read_file", True, None, "telemetry"),
        ("bash", True, False, "telemetry"),
    ]


def test_a_turn_index_reset_without_a_recorded_restart_is_not_a_new_lifetime(
    tmp_path: Path,
) -> None:
    # LCM's defect: turn_index repeats inside one daemon lifetime. /3 read a
    # repeat as a restart and cut the goal scan there. With no recorded
    # restart, the daemon's history still holds the earlier human message.
    b = Builder(tmp_path)
    s = "telegram:d"
    b.lcm_row(s, 0, "user", T0, _text("check the logs"), "check the logs")
    b.lcm_row(s, 1, "assistant", T0 + 5, _text("ok"))
    b.lcm_row(
        s,
        0,
        "user",
        T0 + 100,
        _text("task finished"),
        "task finished",
        provenance="task_supervisor",
    )
    b.lcm_row(s, 1, "assistant", T0 + 110, _use("c", "bash"))
    b.lcm_row(s, 2, "user", T0 + 110, _res("c"))
    b.lcm_row(s, 3, "assistant", T0 + 110, _text("reported"))
    b.telemetry_row(ts=T0 + 105, tool="bash", ok=True, session_id=s)
    b.telemetry_row(ts=T0 - 10, tool="bash", ok=True, session_id="beacon:elsewhere")
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert [(r["goal"], r["trigger"], r["round"]) for r in rows] == [
        ("check the logs", "user", 0),
        ("check the logs", "task_supervisor", 0),
        ("check the logs", "task_supervisor", 1),
    ]


def test_a_recorded_start_the_session_carries_on_through_is_not_its_restart(
    tmp_path: Path,
) -> None:
    # Another process (a test child, a probe) can register tools in the same
    # telemetry. After this daemon's own restart the next row is an incoming
    # message; an assistant row that carries on means the session didn't stop.
    b = Builder(tmp_path)
    s = "telegram:c"
    b.lcm_row(s, 0, "user", T0, _text("deploy it"), "deploy it")
    b.daemon_start(T0 + 3)
    b.lcm_row(s, 1, "assistant", T0 + 10, _use("a", "bash"))
    b.lcm_row(s, 2, "user", T0 + 10, _res("a"))
    b.lcm_row(s, 3, "assistant", T0 + 10, _text("deployed"))
    b.telemetry_row(ts=T0 + 5, tool="bash", ok=True, session_id=s)
    b.close()
    rows = _rows(b, val_frac=0.0, test_frac=0.0)
    assert [(r["goal"], r["round"], r["chosen"]) for r in rows] == [
        ("deploy it", 0, ["bash"]),
        ("deploy it", 1, []),
    ]
