# ruff: noqa: E501 (the criteria are verbatim wording; their digest keys the cache)
"""What Jev is asked: one ``choice`` over tools and one ``score`` for "done".

One line per tool, iterated on the tune split only; test never shapes a
word. Every version stays here, so a result can always be traced to the
exact wording that produced it, and :attr:`Criteria.key` changes with any
edit, which keeps a stale cache entry from answering a new wording.

The instructions name the state's fields in backticks, as TypeSafe's docs
do: ``request`` is the goal, ``earlier_calls`` the run so far as facts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

TOOL_QUESTION = "tool"
DONE_QUESTION = "done"


@dataclass(frozen=True, slots=True)
class Criteria:
    version: str
    tool_instructions: str
    #: (tool name, one-line criterion), in the order they are offered.
    tools: tuple[tuple[str, str], ...]
    done_instructions: str
    #: The ``score`` levels, lowest first: the last one means "done".
    done_levels: tuple[str, ...]

    @property
    def key(self) -> str:
        """The version plus a digest of every word, for the cache and the model id."""
        blob = json.dumps(
            [self.tool_instructions, self.tools, self.done_instructions, self.done_levels]
        )
        return f"{self.version}.{hashlib.sha256(blob.encode()).hexdigest()[:8]}"

    @property
    def tool_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self.tools)

    def questions(self, offered: Sequence[str]) -> dict[str, Any]:
        lines = dict(self.tools)
        return {
            TOOL_QUESTION: {
                "type": "choice",
                "instructions": self.tool_instructions,
                "criteria": {name: lines[name] for name in offered},
            },
            DONE_QUESTION: {
                "type": "score",
                "instructions": self.done_instructions,
                "criteria": list(self.done_levels),
            },
        }


_TOOL_INSTRUCTIONS_V1 = (
    "Which tool should the coding agent call next to make progress on `request`? "
    "`earlier_calls` lists the calls it already made in this run, oldest first, as facts: "
    "the tool, ok or err, the exit code and the result's size."
)
_DONE_INSTRUCTIONS_V1 = (
    "Given `request` and `earlier_calls`, has the agent already done or learned enough to "
    "reply to the user now, without calling another tool?"
)
_DONE_LEVELS_V1 = (
    "No: it still needs to call a tool",
    "Unclear",
    "Yes: it should reply to the user now",
)

#: v1, written from the tools' own descriptions before any Jev answer was
#: seen. The vocabulary: tools with at least 3 first-correct labels in train
#: and tune together (17 tools).
V1 = Criteria(
    version="v1",
    tool_instructions=_TOOL_INSTRUCTIONS_V1,
    tools=(
        ("bash", "Run a shell command: tests, builds, git, installs, or inspecting the system"),
        ("edit_file", "Change part of an existing file by replacing a specific string in it"),
        ("write_file", "Create a new file, or overwrite a whole file with new content"),
        ("read_file", "Read the contents of a known file in the local repository"),
        ("glob", "Find files whose names or paths match a pattern"),
        ("grep", "Search inside files for text or a regular expression"),
        ("memory", "Save, update or list durable facts that should persist across sessions"),
        ("task_create", "Start a long job in the background: build, download, watch or sub-agent"),
        ("task_get", "Check the status of a background task that was already started"),
        ("task_output", "Read the log output of a background task that was already started"),
        ("todo_write", "Add an item to a project's TODO checklist"),
        ("tool_search", "Find or load a tool or skill the agent doesn't have loaded yet"),
        ("vault_read", "Read a page from the user's personal knowledge vault by its path"),
        ("vault_search", "Search the user's personal knowledge vault: past projects, decisions"),
        ("web_fetch", "Fetch the content of a specific URL"),
        ("web_search", "Search the web when no specific URL is known"),
        ("lcm_grep", "Search earlier conversation history for something said before"),
    ),
    done_instructions=_DONE_INSTRUCTIONS_V1,
    done_levels=_DONE_LEVELS_V1,
)


# v2, four proposals written 2026-09-26 by independent agents from tune aggregates only
# (per-tool recall and a confusion matrix on tune, by tool name; never a row). Each is
# scored on tune; the winner alone is scored on test.

#: v2a: bash as the explicit default.
V2A = Criteria(
    version="v2a",
    tool_instructions=(
        "Which tool should this coding agent call next for `request`? It does most work through bash, including reading, searching and listing files, so bash is the default: pick another tool only when its line clearly fits better. `earlier_calls` lists this run's calls, oldest first, most recent last (tool, ok or err, bash exit code, result size); the most recent show which tools it is working with. `round` counts model calls since the user's message."
    ),
    tools=(
        (
            "bash",
            "Default: any shell command, including reading, searching and listing files, git, tests, builds, installs and system checks. Pick it unless another line clearly fits.",
        ),
        (
            "edit_file",
            "Replace text inside an existing file: fits when `request` wants a fix or change and the latest `earlier_calls` are read_file or edit_file.",
        ),
        (
            "write_file",
            "Create a new file or rewrite a whole one: fits when `request` asks for a new script, document, report, config or test file.",
        ),
        (
            "read_file",
            "Open one known file whole: only when `request` names a file to read or review, or the latest `earlier_calls` are read_file. Otherwise bash reads files.",
        ),
        (
            "glob",
            "Rarely needed: only when `request` asks just for the files matching a name pattern. Listing or finding files otherwise goes through bash.",
        ),
        (
            "grep",
            "Rarely needed: only when `request` asks just where some text appears across files. Searching code otherwise goes through bash.",
        ),
        (
            "memory",
            "Save to lasting memory: `request` asks to remember something, sets a rule for future sessions, or shares a durable fact about the user or system.",
        ),
        (
            "task_create",
            "Run work that outlives this turn in the background: slow builds, big downloads, benchmarks, training, waiting on a file or condition, sub-agents.",
        ),
        (
            "task_get",
            "Only when `request` asks about the status of a background task. Completion is reported automatically, so never poll right after task_create.",
        ),
        (
            "task_output",
            "Only when `request` asks to see the output or log of a background task started earlier.",
        ),
        (
            "todo_write",
            "Only when `request` explicitly asks to add an item to a TODO list or checklist file.",
        ),
        (
            "tool_search",
            "Only when the next step needs a capability none of these tools offer, so a tool or skill must be found and loaded first.",
        ),
        (
            "vault_read",
            "Only to open a knowledge-vault page by path, usually right after a vault_search in `earlier_calls` found it.",
        ),
        (
            "vault_search",
            "Only when `request` explicitly asks about the user's own notes, past decisions or principles kept in their knowledge vault.",
        ),
        (
            "web_fetch",
            "Read online content from a known or implied source: a URL, web page, online docs or an API. Beats web_search whenever the source is known.",
        ),
        (
            "web_search",
            "Only for open questions online where no page, site or source is known; if `request` names or implies one, web_fetch it.",
        ),
        (
            "lcm_grep",
            "Only when `request` explicitly asks to look up something said earlier in past conversations.",
        ),
    ),
    done_instructions=(
        "Should the agent reply to the user now, without another tool call? Reply fits when `request` needs little or no tool work and `earlier_calls` cover it, or the last call started a background task or saved a memory. Changes still to make, or a just-failed call, mean a tool."
    ),
    done_levels=(
        "No: a tool call is clearly next",
        "Probably a tool: the work is still under way",
        "Probably reply: the request looks answered or handed off",
        "Yes: reply to the user now",
    ),
)

#: v2b: situational cues from earlier_calls and round.
V2B = Criteria(
    version="v2b",
    tool_instructions=(
        "Pick the coding agent's next tool call. Weigh `earlier_calls` and `round` as much as `request`: `earlier_calls` lists this run's calls so far, oldest first and most recent last (tool, ok or err, bash exit code, result size), and the most recent call usually shapes what comes next. bash is the agent's everyday tool, used to read, search and list files too; choose another tool only when its situation clearly matches the state."
    ),
    tools=(
        (
            "bash",
            "Default next step at any `round`: a shell command to view or search files, list directories, run tests or builds, use git, verify edits",
        ),
        (
            "edit_file",
            "Replace part of an existing file: `request` asks for a change and `earlier_calls` shows the file already viewed or edits underway, rarely at `round` 0",
        ),
        (
            "read_file",
            "`request` points to one specific file to understand or change and `earlier_calls` has not viewed it yet: read that file's full text",
        ),
        (
            "write_file",
            "Create a new file or rewrite one whole: `request` asks for a script, document, config or report, and what it needs is already gathered",
        ),
        (
            "task_create",
            "Start slow or ongoing work in the background: `request` needs a long build, download, training run, file watch, repeated check, or sub-agent",
        ),
        (
            "task_get",
            "Only when `request` asks about a background task's status, or `earlier_calls` includes task_create and the next step needs its state",
        ),
        (
            "task_output",
            "Only when `request` asks for a background task's log, or `earlier_calls` includes task_create or task_get and its output is needed",
        ),
        (
            "memory",
            "`request` states a lasting fact, preference, rule or correction about the user or system worth remembering across sessions, or asks what is remembered",
        ),
        (
            "web_fetch",
            "`request` gives a specific URL or online page, or `earlier_calls` shows a web_search just returned results: fetch that page's content",
        ),
        (
            "web_search",
            "`request` needs information from the internet but gives no URL to fetch; never for questions about the local repository or system",
        ),
    ),
    done_instructions=(
        "Should the agent stop calling tools and reply now? Judge from `earlier_calls` and `round`: yes for chat or questions answerable without tools, or when recent calls succeeded and finished the work (checks passed, background task started); no when work remains or the last call failed (err or nonzero exit)."
    ),
    done_levels=(
        "No: it still needs a tool call (work remains or the last call failed)",
        "Probably needs another tool call",
        "Probably ready to reply",
        "Yes: reply to the user now; nothing left to run",
    ),
)

#: v2c: lean option set.
V2C = Criteria(
    version="v2c",
    tool_instructions=(
        "Which tool should the coding agent call next for `request`? `earlier_calls` lists this run's calls, oldest first and most recent last, as facts: tool, ok or err, bash exit code, result size. Most steps in a coding run are shell work, so bash is the default. Pick another tool only when its line clearly fits better, judging mainly from `request` and the most recent calls. Lines don't overlap; match the next step's purpose."
    ),
    tools=(
        (
            "bash",
            "The default for shell work: running commands, tests and builds, git, installs, listing or searching files, and checking results, changes or system state.",
        ),
        (
            "edit_file",
            "Replace part of an existing file in place: `request` wants something changed, and recent `earlier_calls` read or edited files, so the change is ready.",
        ),
        (
            "read_file",
            "Read one known file's text when its contents are needed next and no change is ready yet; not for listing, searching or running anything.",
        ),
        (
            "write_file",
            "Create a new file or replace a whole file's content, when `request` asks for a new script, document, config or similar file.",
        ),
        (
            "task_create",
            "Start long-running work in the background, when `request` asks for a long job, download, watch, wait, or sub-agent rather than a short command.",
        ),
        (
            "task_get",
            "Ask whether a managed background task is still running or finished, when `earlier_calls` shows task_create or `request` refers to such a task.",
        ),
        (
            "task_output",
            "Read the log lines a managed background task printed, when `earlier_calls` shows task_create or `request` refers to such a task's output.",
        ),
        (
            "memory",
            "Save or update a durable fact to keep across sessions: a preference, rule, correction or fact about the user or system stated in `request`.",
        ),
        (
            "web_fetch",
            "Open one known online address: `request` gives a URL, or names a website, online repository, documentation page or API the agent can address.",
        ),
        (
            "web_search",
            "Search the web only when the needed page is unknown: `request` asks to look something up online without naming a URL, site or source.",
        ),
    ),
    done_instructions=(
        "Should the agent reply to the user now instead of calling a tool? Replying is likely when `request` is conversational and nothing was called yet, or at an early `round` whose latest call just did what was asked. An error, truncated result, or unfinished multi-step work means another tool."
    ),
    done_levels=(
        "No: work is under way or the latest call failed; call another tool",
        "Probably no: more checking or changes still seem needed",
        "Probably yes: what was asked seems done or answerable already",
        "Yes: reply now; the request needs no tool or was just completed",
    ),
)

#: v2d: the done-signal first.
V2D = Criteria(
    version="v2d",
    tool_instructions=(
        "Assume this coding agent calls a tool next: which one serves `request`? `round` counts its model calls since the user's message. `earlier_calls` lists its prior calls this run, oldest first: tool, ok or err, bash exit code, result size, never the text. This agent does most work through bash, including searching, listing and viewing files, so choose bash unless another line clearly fits `request` or the latest calls."
    ),
    tools=(
        (
            "bash",
            "The default: run a shell command to search, list or view files, run tests, builds or scripts, use git, or check a result",
        ),
        (
            "edit_file",
            "Modify an existing file by replacing specific text, to make a fix or change `request` asks for after earlier calls inspected the code",
        ),
        (
            "write_file",
            "Create a new file, or rewrite a whole file, when `request` asks for a new script, document, config, page or report",
        ),
        (
            "read_file",
            "Read the full text of one specific existing file, when `request` points at that file or the next step needs its exact contents",
        ),
        (
            "task_create",
            "Start a job that outlives this turn as a managed background task: long builds or runs, downloads, file watches, polling, or a sub-agent",
        ),
        (
            "task_get",
            "Check the status of a background task that `earlier_calls` shows was started with task_create, or that `request` asks about",
        ),
        (
            "task_output",
            "Read the log output of a background task already started with task_create, to see its progress or final result",
        ),
        (
            "memory",
            "Save, update, remove or list durable memory entries, when `request` shares a lasting fact or preference or asks to remember or forget something",
        ),
        (
            "web_fetch",
            "Fetch a specific URL, page, repository or API endpoint, when `request` includes a link or address to open",
        ),
        (
            "web_search",
            "Search the web for current information when `request` needs outside facts and gives no specific URL",
        ),
    ),
    done_instructions=(
        "Will this coding agent's next step be a text reply to the user? Judge by `request`, `round` and `earlier_calls`: it replies after its latest calls succeeded and the request's work is complete, or at once when `request` needs no tools. A failed or nonzero-exit latest call means more tools."
    ),
    done_levels=(
        "Tool next: the latest call failed or exited nonzero, or a task in `request` has not been started",
        "Probably a tool: work is under way and unfinished, such as files changed but not yet run or checked",
        "Probably a reply: the latest calls succeeded and seem to complete what `request` asked",
        "Reply now: `request` needs no tools, or the work is done and the latest call confirmed it",
    ),
)

VERSIONS: dict[str, Criteria] = {c.version: c for c in (V1, V2A, V2B, V2C, V2D)}
