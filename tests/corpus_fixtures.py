"""Synthetic telemetry.db and lcm.db snapshots, shaped like Prometheus's schema v3.

Everything here is fabricated. No real conversation is ever a test fixture.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

# Markers the tests plant in places the corpus must never copy from.
THINKING_MARK = "THINKING-MUST-NOT-LEAK"
INPUT_MARK = "TOOL-INPUT-MUST-NOT-LEAK"
OUTPUT_MARK = "TOOL-OUTPUT-MUST-NOT-LEAK"
FINAL_MARK = "FINAL-ANSWER-MUST-NOT-LEAK"


@dataclass
class Call:
    tool: str
    ok: bool = True
    error_type: str | None = None
    #: False: the call is in LCM but telemetry never recorded it.
    in_telemetry: bool = True
    #: The tool_result text LCM stores. The corpus may measure it, never copy it.
    result: str = OUTPUT_MARK


@dataclass
class Turn:
    goal: str
    start: float
    #: Each round is a list of calls, or "final" for a text-only answer.
    rounds: list[list[Call] | str] = field(default_factory=list)
    provenance: str = "user"


TELEMETRY_DDL = """
CREATE TABLE tool_calls (
    id TEXT PRIMARY KEY, timestamp REAL NOT NULL, model TEXT NOT NULL,
    tool_name TEXT NOT NULL, success INTEGER NOT NULL, retries INTEGER NOT NULL DEFAULT 0,
    latency_ms REAL, error_type TEXT, error_detail TEXT, raw_model_output TEXT,
    parsed_tool_call TEXT, is_golden INTEGER NOT NULL DEFAULT 0,
    repairs INTEGER NOT NULL DEFAULT 0, served_model TEXT, session_id TEXT,
    tool_schema TEXT, node_id TEXT
);
CREATE TABLE subsystem_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp REAL NOT NULL, subsystem TEXT NOT NULL,
    operation TEXT NOT NULL, duration_ms REAL, outcome TEXT, summary_json TEXT
);
"""

LCM_DDL = """
CREATE TABLE lcm_messages (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, turn_index INTEGER NOT NULL DEFAULT 0,
    role TEXT NOT NULL, content TEXT NOT NULL, content_json TEXT,
    token_count INTEGER NOT NULL DEFAULT 0, timestamp REAL NOT NULL,
    compacted INTEGER NOT NULL DEFAULT 0, provenance TEXT NOT NULL DEFAULT 'user',
    is_trusted INTEGER NOT NULL DEFAULT 1
);
"""

DESCRIPTIONS = {
    "bash": "Run a shell command",
    "read_file": "Read a file from disk",
    "web_search": "Search the web",
}


class Builder:
    """Writes sessions into a fresh pair of snapshot databases."""

    def __init__(self, root: Path, *, marker: bool = True) -> None:
        self.dir = root / "db-snapshots" / "20000101T000000Z"
        (self.dir / "data").mkdir(parents=True)
        if marker:
            (self.dir / ".written-by-db-snapshot").write_text("synthetic\n")
        self.telemetry_path = self.dir / "telemetry.db"
        self.lcm_path = self.dir / "data" / "lcm.db"
        self.tel = sqlite3.connect(self.telemetry_path)
        self.tel.executescript(TELEMETRY_DDL)
        self.lcm = sqlite3.connect(self.lcm_path)
        self.lcm.executescript(LCM_DDL)
        self._n = 0

    def _id(self) -> str:
        self._n += 1
        return f"id{self._n:06d}"

    def telemetry_row(
        self,
        *,
        ts: float,
        tool: str,
        ok: bool,
        session_id: str | None,
        error_type: str | None = None,
        model: str = "test-model",
    ) -> None:
        schema = json.dumps(
            {"name": tool, "description": DESCRIPTIONS.get(tool, ""), "parameters": {}}
        )
        self.tel.execute(
            "INSERT INTO tool_calls (id, timestamp, model, tool_name, success, latency_ms,"
            " error_type, session_id, tool_schema, raw_model_output, parsed_tool_call)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self._id(),
                ts,
                model,
                tool,
                int(ok),
                5.0,
                error_type,
                session_id,
                schema,
                THINKING_MARK,
                json.dumps({"name": tool, "input": INPUT_MARK}),
            ),
        )

    def daemon_start(self, ts: float) -> None:
        """The daemon registers its tools at start-up; telemetry records each."""
        for tool_class in ("BashTool", "ReadFileTool"):
            self.tel.execute(
                "INSERT INTO subsystem_runs (timestamp, subsystem, operation, outcome)"
                " VALUES (?, 'tool_registration', ?, 'ok')",
                (ts, tool_class),
            )

    def lcm_row(
        self,
        session_id: str,
        turn_index: int,
        role: str,
        ts: float,
        blocks: list[dict[str, object]] | None,
        content: str = "",
        provenance: str = "user",
    ) -> None:
        self.lcm.execute(
            "INSERT INTO lcm_messages (id, session_id, turn_index, role, content, content_json,"
            " timestamp, provenance) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self._id(),
                session_id,
                turn_index,
                role,
                content,
                None if blocks is None else json.dumps(blocks),
                ts,
                provenance,
            ),
        )

    def session(self, session_id: str, turns: list[Turn]) -> None:
        index = 0
        for turn in turns:
            self.lcm_row(
                session_id,
                index,
                "user",
                turn.start,
                [{"type": "text", "text": turn.goal}],
                turn.goal,
                turn.provenance,
            )
            index += 1
            end = turn.start + 30.0
            t = turn.start + 1.0
            for r, round_ in enumerate(turn.rounds):
                if round_ == "final":
                    self.lcm_row(
                        session_id,
                        index,
                        "assistant",
                        end,
                        [
                            {"type": "thinking", "thinking": THINKING_MARK, "signature": ""},
                            {"type": "text", "text": FINAL_MARK},
                        ],
                    )
                    index += 1
                    continue
                assert isinstance(round_, list)
                uses: list[dict[str, object]] = [
                    {
                        "type": "tool_use",
                        "id": f"tu{r}_{k}",
                        "name": c.tool,
                        "input": {"x": INPUT_MARK},
                    }
                    for k, c in enumerate(round_)
                ]
                self.lcm_row(
                    session_id,
                    index,
                    "assistant",
                    end,
                    [{"type": "thinking", "thinking": THINKING_MARK, "signature": ""}, *uses],
                )
                index += 1
                results = [
                    {
                        "type": "tool_result",
                        "tool_use_id": f"tu{r}_{k}",
                        "content": c.result,
                        "is_error": not c.ok,
                    }
                    for k, c in enumerate(round_)
                ]
                self.lcm_row(session_id, index, "user", end, results)
                index += 1
                for c in round_:
                    if c.in_telemetry:
                        self.telemetry_row(
                            ts=t,
                            tool=c.tool,
                            ok=c.ok,
                            session_id=session_id,
                            error_type=c.error_type,
                        )
                    t += 1.0

    def close(self) -> None:
        self.tel.commit()
        self.tel.close()
        self.lcm.commit()
        self.lcm.close()
