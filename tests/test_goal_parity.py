"""The goal is the daemon's ``_human_message_from``; the export's mirror must agree."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from corpus_fixtures import Builder, Call, Turn
from goal_fixtures import GOAL_FIXTURES
from instinct.corpus import export as ex


def _msgs(spec: list[dict[str, object]]) -> list[ex.Msg]:
    """Parse each message the way the export parses an LCM row."""
    counts: Counter[str] = Counter()
    return [
        ex._message(
            i,
            i,
            str(m["role"]),
            "",
            json.dumps(m["blocks"]),
            float(i),
            str(m.get("provenance", "user")),
            counts,
        )
        for i, m in enumerate(spec)
    ]


@pytest.mark.parametrize("name", sorted(GOAL_FIXTURES))
def test_mirror_matches_the_daemon(name: str) -> None:
    _, messages, expected = GOAL_FIXTURES[name]
    assert ex.human_message_from(_msgs(messages)) == expected


def test_the_export_takes_the_goal_at_the_start_of_each_run(tmp_path: object) -> None:
    # The second run is injected after a tool round. At its start the latest
    # user-role, provenance-user message is the tool-result carrier, so the
    # daemon's definition gives "" (goal_fixtures: injected_after_tool_round).
    b = Builder(tmp_path)  # type: ignore[arg-type]
    b.session(
        "telegram:7",
        [
            Turn("fix the bug", 1_790_000_000.0, [[Call("bash")], "final"]),
            Turn(
                "task finished",
                1_790_000_100.0,
                [[Call("read_file")], "final"],
                provenance="task_supervisor",
            ),
        ],
    )
    b.close()
    rows = ex.export(b.telemetry_path, b.lcm_path, val_frac=0.0, test_frac=0.0).rows
    assert [(r["goal"], r["trigger"], r["round"]) for r in rows] == [
        ("fix the bug", "user", 0),
        ("fix the bug", "user", 1),
        ("", "task_supervisor", 0),
        ("", "task_supervisor", 1),
    ]
