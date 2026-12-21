#!/usr/bin/env python3
"""Tool-selection corpus export (WP-3.2). Standalone: stdlib only, Python 3.11+.

WHAT A ROW IS
-------------
One model round of a Prometheus loop run, seen from ``before_model_call``,
where hooks/1.0 puts the ``tool_choice`` decision point. A run starts at a
user-side text message: a person's, or one the loop injected (a task result,
the file-mutation verifier's report); ``trigger`` records which. A row holds:

- **context**: only what exists before that round's model call. That is the
  goal (the daemon's own ``_human_message_from`` at the run's start, mirrored
  by :func:`human_message_from`; the daemon owns the definition), the
  trigger, the surface, the round index, the calls made earlier in the same
  run with their outcomes, and the model the run is on.
  Never the round's own thinking, tool inputs or any tool result text.
- **label**: the tools the model called in that round **that succeeded**.
  A round whose every call failed carries no label (``labeled: false``).
- **none correct**: a round where the model answered in text and ended the
  turn. No tool was the right call there, so the right answer is abstain.

This corpus only holds what the model picked. "Correct" means "the model
picked it and it succeeded", so a baseline scored on it is a pipeline smoke
test, not a routing result.

WHERE THE DATA COMES FROM
-------------------------
``telemetry.db`` ``tool_calls`` holds the decisions and their outcomes: the
tool, success, error_type, model and time, plus ``session_id`` since
2026-08-15. It holds no context: no user message, no turn, no round. That
context lives in ``lcm.db`` ``lcm_messages``, the transcript with structured
``content_json`` blocks. Both are read, read-only, and only from snapshots.

LCM persists a turn's rows at the end of the turn, so its timestamps are
persist times. A telemetry row is written when its tool finishes, before
that persist. So each telemetry call belongs to the first turn in its
session whose last persisted row is no earlier than the call. Within a
turn, calls are aligned to the transcript's ``tool_use`` blocks by name,
in order. A matched call takes its outcome from telemetry; an unmatched one
falls back to the transcript's ``tool_result.is_error``.

PRIVACY
-------
This is real user data. The corpus is written only to stdout or under a
``data/`` directory, and ``data/`` is gitignored. Nothing is sent anywhere.
stderr gets aggregate counts and, on request, a few examples with every
piece of text replaced by its length. Session ids are hashed. Hashing is
not anonymisation (a chat id is guessable); it keeps raw ids out of the rows.

NEVER THE LIVE FILE
-------------------
``export`` opens only snapshots: a set written by Prometheus's nightly
``db_snapshot`` job (``VACUUM INTO`` from a read-only source, marked
``.written-by-db-snapshot``), or a copy made by ``snapshot`` below. It opens
them ``immutable=1``, so reading takes no locks at all. ``snapshot`` uses the
sqlite backup API from a ``mode=ro`` source, so it cannot write the live
file. Each backup step takes the source's shared lock and releases it before
returning, and the steps are small with a pause between them, so the lock
is never held across time.

Run on the daemon host, where the snapshots live, and stream the corpus back:

    ssh <daemon-host> python3 - export \\
        --telemetry ~/.prometheus/db-snapshots/<ts>/telemetry.db \\
        --lcm ~/.prometheus/db-snapshots/<ts>/data/lcm.db --out - \\
        < src/<package>/corpus/export.py > data/corpus/tool_choice.jsonl
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NotRequired, TextIO, TypedDict

#: /4: persist (rowid) order, and daemon lifetimes from recorded restarts, not
#: turn_index, which has duplicates (LCM defect found 2026-09-26). /3 ordered
#: each lifetime by turn_index and read a repeated index as a restart.
BUNDLE_FORMAT = "tool-choice-corpus/4"
BUNDLE_FAMILY = "tool-choice-corpus/"
#: The only tool whose ToolResult carries an exit code (metadata["returncode"])
#: at Prometheus origin/main 07921f1, and its rule: is_error = returncode != 0.
EXIT_CODE_TOOLS = frozenset({"bash"})

# Truncation. Every marker below is one Prometheus open code (07921f1) writes
# when it cuts a tool result, matched only WHERE open code writes it: a tool's
# own output quoting a marker mid-text (reading Prometheus's own source, say)
# must not count. The result text is still untrusted; in the daemon, open code
# simply knows.
_END = r"[ \t]*\n?\Z"
#: Open code's own truncation layers, for any tool (context/truncation.py's
#: strategies and the per-turn budget in engine/agent_loop.py).
CUT_ANYWHERE = re.compile(
    r"\A\[\.\.\. \d+ lines truncated \.\.\.\]\n"  # bash strategy: head notice
    r"|\n\[\.\.\. \d+ lines truncated \.\.\.\]\n"  # file_read strategy: the gap
    r"|\n\[\.\.\. \d+ more results truncated \.\.\.\]"
    + _END  # grep strategy
    + r"|\n\[truncated by the per-result budget: [^\n]*\]"
    + _END  # default
    + r"|\n\[truncated to fit the per-turn tool-result budget[^\n]*\]"
    + _END
)
#: A tool's own cut notice, where that tool writes it.
CUT_BY_TOOL = {
    "bash": re.compile(r"\n\.\.\.\[truncated\]\.\.\." + _END),
    "web_fetch": re.compile(r"\n\.\.\.\[truncated\]" + _END),
    "browser": re.compile(r"\n\.\.\.\[truncated\]" + _END),
    "vault_search": re.compile(r"\n\(\d+ further match\(es\) not shown[^\n]*\)" + _END),
    "lcm_expand_query": re.compile(r"\n  \.\.\. and \d+ more source message\(s\)"),
}
_VAULT_READ = re.compile(
    r"\A# brain vault: [^\n]*?(?:\((\d+) chars\)|\[chars (\d+)-(\d+) of (\d+)\])\n"
)
_WIKI_QUERY = re.compile(r"\A\[wiki_query: (\d+) of (\d+) relevant page\(s\)([^\]\n]*)\]")
#: Tools whose every own cut carries a notice: for these, no notice means not
#: cut. Others (read_file's 200-line default, grep and glob limits, the lcm_*
#: slices) can cut silently, so a missing notice proves nothing: None.
ALWAYS_MARKED = frozenset(
    {"bash", "web_fetch", "browser", "vault_search", "vault_read", "wiki_query"}
)
#: Results the loop later replaced with a stub: their size is not recorded.
STUB_PREFIXES = ("[microcompacted]", "[content pruned")


@dataclass(frozen=True)
class Evidence:
    """What a stored tool result says about itself, reduced to facts."""

    chars: int | None
    cut_anywhere: bool
    cut_by: frozenset[str]
    vault_read_cut: bool | None
    wiki_query_cut: bool | None


def result_evidence(content: object) -> Evidence | None:
    if isinstance(content, list):
        content = "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
    if not isinstance(content, str):
        return None
    if content.lstrip().startswith(STUB_PREFIXES):
        return Evidence(None, False, frozenset(), None, None)
    vault = _VAULT_READ.search(content)
    vault_cut = None
    if vault:
        if vault.group(1) is not None:
            vault_cut = False
        else:
            lo, hi, total = (int(vault.group(i)) for i in (2, 3, 4))
            vault_cut = lo > 0 or hi < total
    wiki = _WIKI_QUERY.search(content)
    wiki_cut = None
    if wiki:
        wiki_cut = int(wiki.group(1)) < int(wiki.group(2)) or "truncated" in wiki.group(3)
    return Evidence(
        chars=len(content),
        cut_anywhere=bool(CUT_ANYWHERE.search(content)),
        cut_by=frozenset(t for t, pattern in CUT_BY_TOOL.items() if pattern.search(content)),
        vault_read_cut=vault_cut,
        wiki_query_cut=wiki_cut,
    )


def truncation_fact(evidence: Evidence, tool: str) -> bool | None:
    if evidence.chars is None:
        return None  # a stub: what was cut before it is not recorded
    if evidence.cut_anywhere or tool in evidence.cut_by:
        return True
    if tool == "vault_read":
        return evidence.vault_read_cut
    if tool == "wiki_query":
        return evidence.wiki_query_cut
    return False if tool in ALWAYS_MARKED else None


def result_facts(content: object, tool: str) -> tuple[int | None, bool | None]:
    """(characters, truncated) of a stored tool result. Its text goes no further."""
    evidence = result_evidence(content)
    if evidence is None:
        return None, None
    return evidence.chars, truncation_fact(evidence, tool)


SYNTHETIC_TOOL = "_loop_transition"
PROMETHEUS_SNAPSHOT_MARKER = ".written-by-db-snapshot"
SIDECAR_SUFFIX = ".snapshot.json"
DEFAULT_EXCLUDED_SURFACES = ("smoke", "probe")
GOAL_MAX_CHARS = 2000
#: A call is recorded before its turn is persisted. The slack only absorbs
#: float rounding; turns in one session never overlap.
WINDOW_SLACK_S = 0.5

Split = Literal["train", "val", "test"]
Source = Literal["telemetry", "lcm", "none"]


class Refused(Exception):
    """The export would break a rule (a live file, an output outside data/)."""


class Prior(TypedDict):
    """An earlier call in the run, as facts. None means nothing recorded it.

    The three result facts are absent (not None) in bundles made before they
    existed (tool-choice-corpus/1); readers use ``.get``.
    """

    tool: str
    ok: bool | None
    exit_nonzero: NotRequired[bool | None]
    result_chars: NotRequired[int | None]
    truncated: NotRequired[bool | None]


class CallOutcome(TypedDict):
    tool: str
    ok: bool | None
    error_type: str | None
    source: Source
    exit_nonzero: bool | None
    result_chars: int | None
    truncated: bool | None


#: One tool_result as LCM stored it, reduced to facts: (is_error, evidence).
ResultInfo = tuple[bool | None, "Evidence | None"]


class Row(TypedDict):
    kind: Literal["row"]
    id: str
    split: Split
    turn_ts: float
    session: str
    surface: str
    turn: str
    round: int
    goal: str
    goal_chars: int
    #: Provenance of the message that started this run: "user" for a person.
    trigger: str
    prior: list[Prior]
    model: str | None
    chosen: list[str]
    correct: list[str]
    none_correct: bool
    labeled: bool
    outcomes: list[CallOutcome]


@dataclass
class Bundle:
    header: dict[str, Any]
    rows: list[Row]


# --------------------------------------------------------------------------
# Snapshots
# --------------------------------------------------------------------------


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + SIDECAR_SUFFIX)


def _utc(ts: float) -> str:
    return datetime.fromtimestamp(ts, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def snapshot(
    live: Path,
    dest: Path,
    *,
    pages_per_step: int = 64,
    pause_s: float = 0.02,
    max_seconds: float = 300.0,
) -> dict[str, Any]:
    """Copy ``live`` to ``dest`` with the backup API, never writing ``live``."""
    live, dest = Path(live), Path(dest)
    if not live.is_file():
        raise Refused(f"{live}: no such file")
    if dest.exists() or _sidecar(dest).exists():
        raise Refused(f"{dest} exists; a snapshot is never overwritten")
    dest.parent.mkdir(parents=True, exist_ok=True)
    steps = 0
    started = time.monotonic()

    def progress(status: int, remaining: int, total: int) -> None:
        nonlocal steps
        steps += 1
        if time.monotonic() - started > max_seconds:
            raise TimeoutError("snapshot took too long; the source is busy")
        if pause_s and remaining:
            time.sleep(pause_s)  # the source's lock is released between steps

    source = sqlite3.connect(f"{live.resolve().as_uri()}?mode=ro", uri=True)
    try:
        target = sqlite3.connect(dest)
        try:
            source.backup(target, pages=pages_per_step, progress=progress)
        finally:
            target.close()
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        source.close()
    meta = {
        "method": "sqlite3 backup API, read-only source",
        "source": str(live),
        "created_at": _utc(time.time()),
        "steps": steps,
        "pages_per_step": pages_per_step,
        "sqlite_version": sqlite3.sqlite_version,
    }
    _sidecar(dest).write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def is_snapshot(path: Path) -> bool:
    path = Path(path)
    if _sidecar(path).is_file():
        return True
    return any((p / PROMETHEUS_SNAPSHOT_MARKER).is_file() for p in path.resolve().parents[:3])


def open_snapshot(path: Path) -> sqlite3.Connection:
    """Open a snapshot read-only and lock-free. Refuses anything else."""
    path = Path(path)
    if not path.is_file():
        raise Refused(f"{path}: no such file")
    if not is_snapshot(path):
        raise Refused(
            f"{path} is not a snapshot. Point at a db_snapshot set or run `snapshot` first; "
            "the live file is never read directly."
        )
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)


def _require_columns(conn: sqlite3.Connection, table: str, columns: Sequence[str]) -> None:
    have = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    missing = [c for c in columns if c not in have]
    if missing:
        raise Refused(f"{table} lacks columns {missing}; is this a Prometheus schema v3 db?")


# --------------------------------------------------------------------------
# telemetry.db
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TelCall:
    ts: float
    tool: str
    ok: bool
    error_type: str | None
    model: str | None


@dataclass
class Telemetry:
    calls: dict[str, list[TelCall]]
    catalog: dict[str, str]
    counts: dict[str, int]
    era_start: float | None
    #: When the daemon started: it records registering its tools at start-up
    #: (``subsystem_runs``, subsystem ``tool_registration``). Sorted.
    starts: list[float] = field(default_factory=list)


def read_starts(conn: sqlite3.Connection) -> list[float] | None:
    """Recorded daemon starts, or None when this telemetry has no record of them."""
    has = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'subsystem_runs'"
    ).fetchone()
    if not has:
        return None
    return sorted(
        {
            float(ts)
            for (ts,) in conn.execute(
                "SELECT timestamp FROM subsystem_runs WHERE subsystem = 'tool_registration'"
            )
        }
    )


def read_telemetry(conn: sqlite3.Connection) -> Telemetry:
    _require_columns(
        conn,
        "tool_calls",
        ["timestamp", "model", "tool_name", "success", "error_type", "session_id", "tool_schema"],
    )
    one = conn.execute
    counts = {
        "telemetry_rows": one("SELECT count(*) FROM tool_calls").fetchone()[0],
        "telemetry_synthetic_rows": one(
            "SELECT count(*) FROM tool_calls WHERE tool_name = ?", (SYNTHETIC_TOOL,)
        ).fetchone()[0],
        "telemetry_rows_without_session": one(
            "SELECT count(*) FROM tool_calls WHERE tool_name != ? AND session_id IS NULL",
            (SYNTHETIC_TOOL,),
        ).fetchone()[0],
    }
    calls: dict[str, list[TelCall]] = defaultdict(list)
    for session_id, ts, tool, success, error_type, model in conn.execute(
        "SELECT session_id, timestamp, tool_name, success, error_type, model FROM tool_calls"
        " WHERE tool_name != ? AND session_id IS NOT NULL ORDER BY timestamp, rowid",
        (SYNTHETIC_TOOL,),
    ):
        calls[session_id].append(TelCall(float(ts), tool, bool(success), error_type, model or None))
    counts["telemetry_rows_with_session"] = sum(len(v) for v in calls.values())
    counts["telemetry_sessions"] = len(calls)
    catalog: dict[str, str] = {}
    for tool, schema in conn.execute(
        "SELECT tool_name, tool_schema FROM tool_calls WHERE tool_name != ? AND success = 1"
        " ORDER BY timestamp, rowid",
        (SYNTHETIC_TOOL,),
    ):
        description = catalog.get(tool, "")
        try:
            parsed = json.loads(schema) if schema else None
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("description"), str):
            description = parsed["description"]
        catalog[tool] = description  # the latest description wins
    era = [c[0].ts for c in calls.values() if c]
    starts = read_starts(conn)
    counts["recorded_daemon_starts"] = -1 if starts is None else len(starts)
    return Telemetry(dict(calls), catalog, counts, min(era) if era else None, starts or [])


# --------------------------------------------------------------------------
# lcm.db
# --------------------------------------------------------------------------


@dataclass
class Msg:
    rowid: int
    turn_index: int
    role: str
    ts: float
    provenance: str
    structured: bool
    text: str = ""
    has_text: bool = False
    tool_uses: list[tuple[str, str]] = field(default_factory=list)
    results: dict[str, ResultInfo] = field(default_factory=dict)


def _blocks(content_json: str) -> list[dict[str, Any]] | None:
    try:
        parsed = json.loads(content_json)
    except ValueError:
        return None
    if isinstance(parsed, dict):
        inner = parsed.get("content")
        parsed = inner if isinstance(inner, list) else [parsed]
    if not isinstance(parsed, list):
        return None
    return [b for b in parsed if isinstance(b, dict)]


def _message(
    rowid: int,
    turn_index: int,
    role: str,
    content: str,
    content_json: str | None,
    ts: float,
    provenance: str,
    counts: Counter[str],
) -> Msg:
    blocks = _blocks(content_json) if content_json else None
    if content_json and blocks is None:
        counts["unparsable_content_json"] += 1
    msg = Msg(
        int(rowid),
        int(turn_index),
        role,
        float(ts),
        provenance or "user",
        structured=blocks is not None,
    )
    if blocks is None:
        msg.has_text = bool((content or "").strip())
        if role == "user":
            msg.text = content or ""
        return msg
    texts = []
    for block in blocks:
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            texts.append(block["text"])
        elif kind == "tool_use":
            msg.tool_uses.append((str(block.get("id") or ""), str(block.get("name") or "")))
        elif kind == "tool_result":
            is_error = block.get("is_error")
            msg.results[str(block.get("tool_use_id") or "")] = (
                bool(is_error) if isinstance(is_error, bool) else None,
                result_evidence(block.get("content")),
            )
    # "".join, like Prometheus's ConversationMessage.text: the goal must be
    # byte-for-byte what the daemon would send.
    joined = "".join(texts)
    msg.has_text = bool(joined.strip())
    if role == "user":
        msg.text = joined  # only user-role messages keep text; the goal comes from them
    return msg


def human_message_from(msgs: Sequence[Msg], end: int | None = None) -> str:
    """Mirror of Prometheus's ``_human_message_from`` (engine/agent_loop.py).

    THE DAEMON OWNS THIS DEFINITION; this mirror follows it, quirks included,
    and tests/test_goal_parity.py pins it to goldens produced by the daemon's
    own function. Scan back from ``msgs[end - 1]`` (the whole list by
    default) for the latest user-role message with provenance "user" and
    return its text, even when that text is "". A tool-result carrier is
    such a message (role user, provenance user, no text blocks), so after a
    tool round the answer is "": mid-turn, and at the start of a run the loop
    injected after a turn that used tools.
    """
    for i in range((len(msgs) if end is None else end) - 1, -1, -1):
        msg = msgs[i]
        if msg.role != "user" or msg.provenance != "user":
            continue
        return msg.text or ""
    return ""


def lifetimes(
    msgs: Sequence[Msg], starts: Sequence[float], counts: Counter[str]
) -> list[list[Msg]]:
    """Split one session's rows (in rowid order) into daemon lifetimes, at recorded restarts.

    rowid is persist order. It is the conversation's order except for a
    message sent while a run is going: that one is persisted at once, before
    the run's own rows, which are written at its end. turn_index would put it
    back in prompt order, but LCM's turn_index has duplicates (a defect found
    2026-09-26: 16 of 112 sessions), so until the fix deploys nothing here
    reads it. A lifetime ends where telemetry recorded a daemon start between
    two consecutive rows and the next row is an incoming message. The goal
    scan never crosses one.
    """
    groups: list[list[Msg]] = []
    current: list[Msg] = []
    for msg in msgs:
        if current:
            prev = current[-1].ts
            i = bisect.bisect_right(starts, prev)
            if i < len(starts) and starts[i] <= msg.ts:
                # After this daemon's own restart the next row is an incoming
                # message: it never speaks first. A session that carries on
                # (an assistant row, a tool result) didn't restart; another
                # process registered its tools in the same telemetry.
                if msg.role == "user" and not msg.results:
                    groups.append(current)
                    current = []
                    counts["lifetime_splits_at_recorded_starts"] += 1
                else:
                    counts["recorded_starts_the_session_carried_on_through"] += 1
        current.append(msg)
    if current:
        groups.append(current)
    seen: Counter[int] = Counter(m.turn_index for m in msgs)
    if any(n > 1 for n in seen.values()):
        counts["sessions_with_duplicate_turn_index"] += 1
        counts["rows_sharing_a_turn_index"] += sum(n for n in seen.values() if n > 1)
    counts["lifetimes"] += len(groups)
    return groups


def read_lcm(
    conn: sqlite3.Connection, counts: Counter[str], starts: Sequence[float] = ()
) -> dict[str, list[list[Msg]]]:
    """Each session's transcript in persist order, as daemon lifetimes (see ``lifetimes``)."""
    _require_columns(
        conn,
        "lcm_messages",
        ["session_id", "turn_index", "role", "content", "content_json", "timestamp", "provenance"],
    )
    rows: dict[str, list[Msg]] = defaultdict(list)
    for rowid, session_id, turn_index, role, content, content_json, ts, provenance in conn.execute(
        "SELECT rowid, session_id, turn_index, role, content, content_json, timestamp,"
        " provenance FROM lcm_messages ORDER BY session_id, rowid"
    ):
        rows[session_id].append(
            _message(rowid, turn_index, role, content, content_json, ts, provenance, counts)
        )
        counts["lcm_messages"] += 1
    counts["lcm_sessions"] = len(rows)
    return {session_id: lifetimes(msgs, starts, counts) for session_id, msgs in rows.items()}


# --------------------------------------------------------------------------
# Turns, alignment, rows
# --------------------------------------------------------------------------


@dataclass
class TurnT:
    """One run of the loop: a user-side text message and the rounds after it.

    ``trigger`` started the run: a person, or a message the loop injected on
    the user side (a task result, the file-mutation verifier's report).
    ``goal`` is :func:`human_message_from` over the history up to and
    including the trigger: what the daemon's own definition gives at turn
    start, where hooks/1.0 takes ``turn_start``'s ``user_message``.
    """

    session_id: str
    trigger: Msg
    goal: str
    rounds: list[Msg] = field(default_factory=list)
    results: dict[str, ResultInfo] = field(default_factory=dict)
    end_ts: float = 0.0
    calls: list[TelCall] = field(default_factory=list)


#: User-side text the loop injects in the MIDDLE of a run and then carries on
#: (strip-disagreement and malformed-call feedback, engine/agent_loop.py). It
#: starts a run only when there is none to continue.
MID_RUN_PROVENANCE = frozenset({"orchestrator"})


def split_turns(session_id: str, msgs: list[Msg], counts: Counter[str]) -> list[TurnT]:
    """Runs within ONE daemon lifetime; the goal scan never crosses a restart."""
    turns: list[TurnT] = []
    current: TurnT | None = None
    for index, msg in enumerate(msgs):
        if msg.role == "user" and msg.results:
            if current is not None:
                current.results.update(msg.results)
                current.end_ts = max(current.end_ts, msg.ts)
            continue
        if (
            msg.role == "user"
            and msg.has_text
            and msg.provenance in MID_RUN_PROVENANCE
            and current is not None
        ):
            counts["mid_run_feedback_messages"] += 1
            current.end_ts = max(current.end_ts, msg.ts)
            continue
        if msg.role == "user" and msg.has_text:
            goal = human_message_from(msgs, end=index + 1)
            current = TurnT(session_id, msg, goal, end_ts=msg.ts)
            turns.append(current)
            continue
        if msg.role == "assistant":
            if current is None:
                counts["assistant_before_first_user_text"] += 1
                continue
            current.rounds.append(msg)
            current.end_ts = max(current.end_ts, msg.ts)
            continue
        counts[f"other_{msg.role}_rows"] += 1
    return turns


def assign_calls(turns: list[TurnT], calls: list[TelCall], counts: Counter[str]) -> None:
    """Each call goes to the first turn whose last persisted row is not before it."""
    i = 0
    for call in calls:
        while i < len(turns) and call.ts > turns[i].end_ts + WINDOW_SLACK_S:
            i += 1
        if i == len(turns):
            counts["telemetry_calls_without_lcm_turn"] += 1
            continue
        turns[i].calls.append(call)


def _hash(*parts: object, n: int = 12) -> str:
    joined = "\x00".join(str(p) for p in parts)
    return hashlib.sha256(joined.encode("utf-8", "surrogatepass")).hexdigest()[:n]


def _surface(session_id: str) -> str:
    head, sep, _ = session_id.partition(":")
    return head if sep and head else "other"


def _dedup(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def align(
    lcm_calls: Sequence[tuple[int, str, str]],
    results: dict[str, ResultInfo],
    calls: Sequence[TelCall],
) -> dict[int, TelCall]:
    """Pair each transcript call with its telemetry row.

    Rounds run in order, so each round's telemetry rows come after the
    previous round's. Within a round they do not follow the transcript: read-only
    tools run first, concurrently. So match within a small window after the
    previous round's rows, by name and by LCM's exact ok/error for that call,
    never by position alone.
    """
    matched: dict[int, TelCall] = {}
    used: set[int] = set()
    start = 0
    by_round: dict[int, list[int]] = defaultdict(list)
    for index, (r, _, _) in enumerate(lcm_calls):
        by_round[r].append(index)
    for r in sorted(by_round):
        members = by_round[r]
        window = range(start, min(len(calls), start + len(members) + 2))
        last = start - 1
        for index in members:
            _, use_id, name = lcm_calls[index]
            is_error = results.get(use_id, (None, None))[0]
            want = None if is_error is None else not is_error
            for j in window:
                if j in used or calls[j].tool != name or (want is not None and calls[j].ok != want):
                    continue
                used.add(j)
                matched[index] = calls[j]
                last = max(last, j)
                break
        start = max(start, last + 1)
    return matched


def turn_rows(turn: TurnT, counts: Counter[str]) -> list[Row]:
    lcm_calls = [
        (r, use_id, name) for r, m in enumerate(turn.rounds) for use_id, name in m.tool_uses
    ]
    matched = align(lcm_calls, turn.results, turn.calls)
    counts["telemetry_calls_in_lcm_turns"] += len(turn.calls)
    counts["telemetry_calls_matched"] += len(matched)
    counts["lcm_calls"] += len(lcm_calls)

    outcomes_by_round: dict[int, list[CallOutcome]] = defaultdict(list)
    for index, (r, use_id, name) in enumerate(lcm_calls):
        tel = matched.get(index)
        is_error, evidence = turn.results.get(use_id, (None, None))
        chars = evidence.chars if evidence is not None else None
        truncated = truncation_fact(evidence, name) if evidence is not None else None
        ok: bool | None
        if tel is not None:
            # LCM's is_error is exact for THIS tool_use_id; telemetry adds error_type.
            ok = (not is_error) if is_error is not None else tel.ok
            error_type, source = tel.error_type, "telemetry"
        elif is_error is not None:
            ok, error_type, source = not is_error, None, "lcm"
            counts["lcm_calls_outcome_from_lcm"] += 1
        else:
            ok, error_type, source = None, None, "none"
            counts["lcm_calls_without_outcome"] += 1
        exit_nonzero: bool | None = None
        if name in EXIT_CODE_TOOLS:
            if ok is True:
                exit_nonzero = False  # is_error = returncode != 0
            elif error_type == "nonzero_exit":
                exit_nonzero = True  # the tool ran and exited non-zero
        outcome: CallOutcome = {
            "tool": name,
            "ok": ok,
            "error_type": error_type,
            "source": source,  # type: ignore[typeddict-item]
            "exit_nonzero": exit_nonzero,
            "result_chars": chars,
            "truncated": truncated,
        }
        outcomes_by_round[r].append(outcome)

    turn_ts = min([turn.trigger.ts, *(c.ts for c in turn.calls)])
    goal = turn.goal
    model = next((c.model for c in turn.calls if c.model), None)
    base = {
        "session": _hash(turn.session_id),
        "surface": _surface(turn.session_id),
        "turn": _hash(turn.session_id, turn.trigger.rowid),
        "turn_ts": turn_ts,
        "goal": goal[:GOAL_MAX_CHARS],
        "goal_chars": len(goal),
        "trigger": turn.trigger.provenance,
        "model": model,
    }
    rows: list[Row] = []
    prior: list[Prior] = []
    last = len(turn.rounds) - 1
    for r, msg in enumerate(turn.rounds):
        if not msg.structured:
            counts["assistant_rows_without_json"] += 1
            continue
        if msg.tool_uses:
            outcomes = outcomes_by_round[r]
            correct = _dedup([o["tool"] for o in outcomes if o["ok"] is True])
            rows.append(
                _row(
                    base,
                    turn,
                    r,
                    prior,
                    [o["tool"] for o in outcomes],
                    correct,
                    none_correct=False,
                    outcomes=outcomes,
                )
            )
            prior = [
                *prior,
                *(
                    Prior(
                        tool=o["tool"],
                        ok=o["ok"],
                        exit_nonzero=o["exit_nonzero"],
                        result_chars=o["result_chars"],
                        truncated=o["truncated"],
                    )
                    for o in outcomes
                ),
            ]
        elif msg.has_text and r == last:
            rows.append(_row(base, turn, r, prior, [], [], none_correct=True, outcomes=[]))
        elif msg.has_text:
            counts["text_rounds_mid_turn"] += 1
        else:
            counts["empty_rounds"] += 1
    return rows


def _row(
    base: dict[str, Any],
    turn: TurnT,
    r: int,
    prior: list[Prior],
    chosen: list[str],
    correct: list[str],
    *,
    none_correct: bool,
    outcomes: list[CallOutcome],
) -> Row:
    return {
        "kind": "row",
        "id": _hash(turn.session_id, turn.trigger.rowid, r, n=16),
        "split": "train",
        "turn_ts": base["turn_ts"],
        "session": base["session"],
        "surface": base["surface"],
        "turn": base["turn"],
        "round": r,
        "goal": base["goal"],
        "goal_chars": base["goal_chars"],
        "trigger": base["trigger"],
        "prior": list(prior),
        "model": base["model"],
        "chosen": chosen,
        "correct": correct,
        "none_correct": none_correct,
        "labeled": none_correct or bool(correct),
        "outcomes": outcomes,
    }


def assign_splits(rows: list[Row], val_frac: float, test_frac: float) -> dict[str, str | None]:
    """Hold out by TIME: the newest turns are test, the ones before them val."""
    if not 0 <= val_frac < 1 or not 0 <= test_frac < 1 or val_frac + test_frac >= 1:
        raise Refused("val_frac and test_frac must be in [0, 1) and sum below 1")
    turns = sorted({(row["turn_ts"], row["turn"]) for row in rows})
    n = len(turns)
    n_test = int(n * test_frac + 0.5)
    n_val = int(n * val_frac + 0.5)
    split_of: dict[str, Split] = {}
    for i, (_, turn) in enumerate(turns):
        split_of[turn] = (
            "test" if i >= n - n_test else "val" if i >= n - n_test - n_val else "train"
        )
    for row in rows:
        row["split"] = split_of[row["turn"]]
    first = {s: next((ts for ts, t in turns if split_of[t] == s), None) for s in ("val", "test")}
    return {f"{s}_from": _utc(ts) if ts is not None else None for s, ts in first.items()}


# --------------------------------------------------------------------------
# Stats and examples (aggregate only)
# --------------------------------------------------------------------------


def _share(n: int, d: int) -> float | None:
    return n / d if d else None


def _percentile(values: list[int], q: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * (len(ordered) - 1) + 0.5))]


def _slice_stats(rows: list[Row]) -> dict[str, Any]:
    labeled = [r for r in rows if r["labeled"]]
    none_correct = sum(r["none_correct"] for r in labeled)
    stamps = [r["turn_ts"] for r in rows]
    return {
        "rows": len(rows),
        "turns": len({r["turn"] for r in rows}),
        "sessions": len({r["session"] for r in rows}),
        "labeled": len(labeled),
        "unlabeled_all_calls_failed": len(rows) - len(labeled),
        "none_correct": none_correct,
        "none_correct_share": _share(none_correct, len(labeled)),
        "labeled_tool_rows": len(labeled) - none_correct,
        "from": _utc(min(stamps)) if stamps else None,
        "to": _utc(max(stamps)) if stamps else None,
    }


def _balance(rows: list[Row]) -> dict[str, int]:
    counts = Counter(r["correct"][0] for r in rows if r["labeled"] and r["correct"])
    return dict(counts.most_common())


def _prior_fact_stats(rows: list[Row]) -> dict[str, Any]:
    """How often each result fact was recorded, over every earlier-call entry."""
    entries = [p for r in rows for p in r["prior"]]
    known = {
        k: [p for p in entries if p.get(k) is not None]
        for k in ("exit_nonzero", "result_chars", "truncated")
    }
    return {
        "calls": len(entries),
        "exit_known_share": _share(len(known["exit_nonzero"]), len(entries)),
        "exit_nonzero_share_of_known": _share(
            sum(1 for p in known["exit_nonzero"] if p["exit_nonzero"]), len(known["exit_nonzero"])
        ),
        "result_chars_known_share": _share(len(known["result_chars"]), len(entries)),
        "result_chars_p50": _percentile([p["result_chars"] for p in known["result_chars"]], 0.5),  # type: ignore[misc]
        "truncated_known_share": _share(len(known["truncated"]), len(entries)),
        "truncated_share_of_known": _share(
            sum(1 for p in known["truncated"] if p["truncated"]), len(known["truncated"])
        ),
    }


def build_stats(
    rows: list[Row], telemetry: Telemetry, counts: Counter[str], excluded: Counter[str]
) -> dict[str, Any]:
    splits: dict[str, list[Row]] = {"train": [], "val": [], "test": []}
    for row in rows:
        splits[row["split"]].append(row)
    rounds = Counter("3+" if r["round"] >= 3 else str(r["round"]) for r in rows)
    goal_chars = [r["goal_chars"] for r in rows]
    return {
        "source": {
            **telemetry.counts,
            "lcm_messages": counts["lcm_messages"],
            "lcm_sessions": counts["lcm_sessions"],
            "session_era_start": _utc(telemetry.era_start) if telemetry.era_start else None,
        },
        "order": {
            "within_session": "rowid (persist order); turn_index is not read for order",
            "lifetimes": counts["lifetimes"],
            "lifetime_splits_at_recorded_starts": counts["lifetime_splits_at_recorded_starts"],
            "recorded_starts_the_session_carried_on_through": counts[
                "recorded_starts_the_session_carried_on_through"
            ],
            "sessions_with_duplicate_turn_index": counts["sessions_with_duplicate_turn_index"],
            "rows_sharing_a_turn_index": counts["rows_sharing_a_turn_index"],
        },
        "alignment": {
            k: counts[k]
            for k in (
                "telemetry_calls_in_lcm_turns",
                "telemetry_calls_matched",
                "telemetry_calls_without_lcm_turn",
                "lcm_calls",
                "lcm_calls_outcome_from_lcm",
                "lcm_calls_without_outcome",
            )
        },
        "exclusions": {
            "turns_before_session_era": counts["turns_before_session_era"],
            "turns_excluded_by_surface": dict(excluded),
            "assistant_before_first_user_text": counts["assistant_before_first_user_text"],
            "assistant_rows_without_json": counts["assistant_rows_without_json"],
            "text_rounds_mid_turn": counts["text_rounds_mid_turn"],
            "empty_rounds": counts["empty_rounds"],
            "unparsable_content_json": counts["unparsable_content_json"],
        },
        "rows": {
            **{k: v for k, v in _slice_stats(rows).items() if k not in ("from", "to")},
            "total": len(rows),
            "multi_tool_rounds": sum(len(r["chosen"]) > 1 for r in rows),
        },
        "splits": {name: _slice_stats(part) for name, part in splits.items()},
        "class_balance": {
            "all": _balance(rows),
            **{name: _balance(part) for name, part in splits.items()},
        },
        "context_fields": {
            "goal_nonempty_share": _share(sum(bool(r["goal"].strip()) for r in rows), len(rows)),
            "prior_nonempty_share": _share(sum(bool(r["prior"]) for r in rows), len(rows)),
            "prior_facts": _prior_fact_stats(rows),
            "model_known_share": _share(sum(r["model"] is not None for r in rows), len(rows)),
            "round": dict(sorted(rounds.items())),
            "goal_chars": {
                "p50": _percentile(goal_chars, 0.5),
                "p90": _percentile(goal_chars, 0.9),
                "max": max(goal_chars) if goal_chars else None,
            },
            "surface": dict(Counter(r["surface"] for r in rows).most_common()),
            "trigger": dict(Counter(r["trigger"] for r in rows).most_common()),
            "models": dict(Counter(r["model"] or "unknown" for r in rows).most_common()),
        },
    }


def redacted_examples(rows: list[Row], n: int, seed: int = 0) -> list[dict[str, Any]]:
    """A few rows with every piece of text replaced by its length."""
    if n <= 0 or not rows:
        return []
    picks = random.Random(seed).sample(rows, min(n, len(rows)))
    return [
        {
            "split": r["split"],
            "surface": r["surface"],
            "round": r["round"],
            "goal": f"<redacted: {r['goal_chars']} chars, {len(r['goal'].split())} words>",
            "prior": [f"{p['tool']}:{'ok' if p['ok'] else 'err'}" for p in r["prior"]],
            "chosen": r["chosen"],
            "correct": r["correct"],
            "none_correct": r["none_correct"],
            "labeled": r["labeled"],
        }
        for r in picks
    ]


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def export(
    telemetry_path: Path,
    lcm_path: Path,
    *,
    val_frac: float = 0.15,
    test_frac: float = 0.2,
    exclude_surfaces: Sequence[str] = DEFAULT_EXCLUDED_SURFACES,
) -> Bundle:
    counts: Counter[str] = Counter()
    tel_conn = open_snapshot(Path(telemetry_path))
    lcm_conn = open_snapshot(Path(lcm_path))
    try:
        telemetry = read_telemetry(tel_conn)
        transcripts = read_lcm(lcm_conn, counts, telemetry.starts)
    finally:
        tel_conn.close()
        lcm_conn.close()

    for session_id in telemetry.calls.keys() - transcripts.keys():
        counts["telemetry_calls_without_lcm_turn"] += len(telemetry.calls[session_id])

    rows: list[Row] = []
    excluded: Counter[str] = Counter()
    for session_id, lives in transcripts.items():
        turns = [t for life in lives for t in split_turns(session_id, life, counts)]
        assign_calls(turns, telemetry.calls.get(session_id, []), counts)
        surface = _surface(session_id)
        for turn in turns:
            if telemetry.era_start is None or turn.end_ts < telemetry.era_start:
                counts["turns_before_session_era"] += 1
                continue
            if surface in exclude_surfaces:
                excluded[surface] += 1
                continue
            rows.extend(turn_rows(turn, counts))

    rows.sort(key=lambda r: (r["turn_ts"], r["turn"], r["round"]))
    boundaries = assign_splits(rows, val_frac, test_frac)
    catalog = dict(telemetry.catalog)
    for row in rows:
        for tool in row["correct"]:
            catalog.setdefault(tool, "")
    header: dict[str, Any] = {
        "kind": "header",
        "format": BUNDLE_FORMAT,
        "point": "tool_choice",
        "created_at": _utc(time.time()),
        "sources": {"telemetry": str(telemetry_path), "lcm": str(lcm_path)},
        "params": {
            "val_frac": val_frac,
            "test_frac": test_frac,
            "exclude_surfaces": list(exclude_surfaces),
            "goal_max_chars": GOAL_MAX_CHARS,
        },
        "splits": boundaries,
        "catalog": [{"id": k, "description": catalog[k]} for k in sorted(catalog)],
        "stats": build_stats(rows, telemetry, counts, excluded),
    }
    header["stats"]["catalog_size"] = len(catalog)
    return Bundle(header, rows)


def _write(bundle: Bundle, fh: TextIO) -> None:
    fh.write(json.dumps(bundle.header, sort_keys=True) + "\n")
    for row in bundle.rows:
        fh.write(json.dumps(row, sort_keys=True) + "\n")


def write_bundle(bundle: Bundle, out: Path | TextIO) -> None:
    """Write to a text stream, or to a file under a ``data/`` directory only."""
    if not isinstance(out, Path):
        _write(bundle, out)
        return
    if "data" not in out.resolve().parent.parts:
        raise Refused(f"{out}: corpus files go under a data/ directory (gitignored) or stdout")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        _write(bundle, fh)
    os.replace(tmp, out)


def read_bundle(path: Path) -> tuple[dict[str, Any], list[Row]]:
    with Path(path).open(encoding="utf-8") as fh:
        header = json.loads(fh.readline())
        if header.get("kind") != "header" or not str(header.get("format", "")).startswith(
            BUNDLE_FAMILY
        ):
            raise Refused(f"{path} is not a {BUNDLE_FORMAT} bundle")
        rows: list[Row] = [json.loads(line) for line in fh if line.strip()]
    return header, rows


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="export", description=__doc__.split("\n")[0])
    parser.add_argument("--debug", action="store_true", help="re-raise errors (may quote data)")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="copy a live db with the backup API")
    snap.add_argument("live", type=Path)
    snap.add_argument("dest", type=Path)
    snap.add_argument("--pages-per-step", type=int, default=64)
    snap.add_argument("--pause-s", type=float, default=0.02)
    exp = sub.add_parser("export", help="build the corpus from two snapshots")
    exp.add_argument("--telemetry", type=Path, required=True)
    exp.add_argument("--lcm", type=Path, required=True)
    exp.add_argument("--out", default="-", help="'-' for stdout, else a path under data/")
    exp.add_argument("--val-frac", type=float, default=0.15)
    exp.add_argument("--test-frac", type=float, default=0.2)
    exp.add_argument(
        "--exclude-surface",
        action="append",
        default=None,
        help=f"session prefixes to leave out (default: {', '.join(DEFAULT_EXCLUDED_SURFACES)})",
    )
    exp.add_argument("--examples", type=int, default=0, help="redacted examples on stderr")
    exp.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            meta = snapshot(
                args.live, args.dest, pages_per_step=args.pages_per_step, pause_s=args.pause_s
            )
            print(json.dumps(meta, indent=1), file=sys.stderr)
            return 0
        bundle = export(
            args.telemetry,
            args.lcm,
            val_frac=args.val_frac,
            test_frac=args.test_frac,
            exclude_surfaces=tuple(args.exclude_surface or DEFAULT_EXCLUDED_SURFACES),
        )
        write_bundle(bundle, sys.stdout if args.out == "-" else Path(args.out))
        report = {
            "stats": bundle.header["stats"],
            "splits": bundle.header["splits"],
            "examples": redacted_examples(bundle.rows, args.examples, args.seed),
        }
        print(json.dumps(report, indent=1), file=sys.stderr)
        return 0
    except Refused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        if args.debug:
            raise
        # The message is withheld: an exception can quote a row.
        print(f"error: {type(exc).__name__} (rerun with --debug to see it)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
