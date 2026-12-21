"""Goal-parity fixtures: message histories and what Prometheus's own
``_human_message_from`` (engine/agent_loop.py) returns for each.

The daemon owns the goal definition. Every ``expected`` value below was
produced by running that function itself, from Prometheus origin/main at
07921f1 (2026-09-25); ``scripts/goal_goldens.py`` re-checks them against any
later checkout. The two ``checkpoints_*`` histories are
Prometheus's tests/test_file_checkpoints.py fixtures verbatim; the rest use
the same message types to pin the edges. All text here is fabricated.
"""

from __future__ import annotations

from typing import Any

#: name -> (source, messages, expected). Blocks use the content_json shape LCM stores.
GOAL_FIXTURES: dict[str, tuple[str, list[dict[str, Any]], str]] = {
    "checkpoints_first_turn": (
        "Prometheus tests/test_file_checkpoints.py::TestLoop::"
        "test_a_turn_with_a_workspace_checkpoints_first (history verbatim)",
        [{"role": "user", "blocks": [{"type": "text", "text": "please refactor the app"}]}],
        "please refactor the app",
    ),
    "checkpoints_injected_after_chat": (
        "Prometheus tests/test_file_checkpoints.py::TestLoop::"
        "test_label_is_the_human_message_not_an_injected_turn (history verbatim)",
        [
            {"role": "user", "blocks": [{"type": "text", "text": "please add a README"}]},
            {"role": "assistant", "blocks": [{"type": "text", "text": "done"}]},
            {
                "role": "user",
                "provenance": "file_mutation_verifier",
                "blocks": [
                    {"type": "text", "text": "[FILE MUTATION VERIFIER]\nFiles touched this turn: …"}
                ],
            },
        ],
        "please add a README",
    ),
    "injected_after_tool_round": (
        "built from Prometheus message types; expected from the real function",
        [
            {"role": "user", "blocks": [{"type": "text", "text": "please add a README"}]},
            {
                "role": "assistant",
                "blocks": [
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "write_file",
                        "input": {"path": "README.md"},
                    }
                ],
            },
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": "wrote 12 bytes",
                        "is_error": False,
                    }
                ],
            },
            {"role": "assistant", "blocks": [{"type": "text", "text": "done"}]},
            {
                "role": "user",
                "provenance": "file_mutation_verifier",
                "blocks": [
                    {"type": "text", "text": "[FILE MUTATION VERIFIER]\nFiles touched this turn: …"}
                ],
            },
        ],
        "",
    ),
    "mid_turn_after_tool_result": (
        "built from Prometheus message types; expected from the real function",
        [
            {"role": "user", "blocks": [{"type": "text", "text": "please add a README"}]},
            {
                "role": "assistant",
                "blocks": [
                    {
                        "type": "tool_use",
                        "id": "tu1",
                        "name": "write_file",
                        "input": {"path": "README.md"},
                    }
                ],
            },
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tu1",
                        "content": "wrote 12 bytes",
                        "is_error": False,
                    }
                ],
            },
        ],
        "",
    ),
    "task_supervisor_after_chat": (
        "built from Prometheus message types; expected from the real function",
        [
            {"role": "user", "blocks": [{"type": "text", "text": "start the build"}]},
            {"role": "assistant", "blocks": [{"type": "text", "text": "started"}]},
            {
                "role": "user",
                "provenance": "task_supervisor",
                "blocks": [{"type": "text", "text": "task finished"}],
            },
        ],
        "start the build",
    ),
    "two_text_blocks": (
        "built from Prometheus message types; expected from the real function",
        [
            {
                "role": "user",
                "blocks": [
                    {"type": "text", "text": "first part"},
                    {"type": "text", "text": " second part"},
                ],
            }
        ],
        "first part second part",
    ),
    "empty_history": (
        "built from Prometheus message types; expected from the real function",
        [],
        "",
    ),
    "assistant_only": (
        "built from Prometheus message types; expected from the real function",
        [{"role": "assistant", "blocks": [{"type": "text", "text": "hello"}]}],
        "",
    ),
    "latest_human_wins": (
        "built from Prometheus message types; expected from the real function",
        [
            {"role": "user", "blocks": [{"type": "text", "text": "old request"}]},
            {"role": "assistant", "blocks": [{"type": "text", "text": "ok"}]},
            {"role": "user", "blocks": [{"type": "text", "text": "new request"}]},
        ],
        "new request",
    ),
}
