#!/usr/bin/env python3
"""Re-check the goal-parity goldens against a Prometheus checkout.

The daemon owns the goal definition (``_human_message_from`` in
engine/agent_loop.py). This runs that function, from the checkout named by
``--prometheus-src``, on every history in tests/goal_fixtures.py and reports
any fixture whose recorded ``expected`` no longer matches. Run it with an
interpreter that can import Prometheus (its own venv):

    PYTHONPATH=<prometheus>/src <prometheus>/.venv/bin/python \\
        scripts/goal_goldens.py --prometheus-src <prometheus>/src

Exit 0: the goldens (and so the export's mirror) still match the daemon.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _fixtures() -> dict[str, tuple[str, list[dict[str, Any]], str]]:
    spec = importlib.util.spec_from_file_location(
        "goal_fixtures", ROOT / "tests" / "goal_fixtures.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fixtures: dict[str, tuple[str, list[dict[str, Any]], str]] = module.GOAL_FIXTURES
    return fixtures


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--prometheus-src", type=Path, required=True)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.prometheus_src))
    from prometheus.engine.agent_loop import _human_message_from
    from prometheus.engine.messages import (
        ConversationMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
    )

    def build(messages: list[dict[str, Any]]) -> list[Any]:
        out = []
        for m in messages:
            blocks: list[Any] = []
            for b in m["blocks"]:
                if b["type"] == "text":
                    blocks.append(TextBlock(text=b["text"]))
                elif b["type"] == "tool_use":
                    blocks.append(ToolUseBlock(id=b["id"], name=b["name"], input=b["input"]))
                elif b["type"] == "tool_result":
                    blocks.append(
                        ToolResultBlock(
                            tool_use_id=b["tool_use_id"],
                            content=b["content"],
                            is_error=b["is_error"],
                        )
                    )
            provenance = m.get("provenance", "user")
            out.append(
                ConversationMessage(
                    role=m["role"],
                    content=blocks,
                    provenance=provenance,
                    is_trusted=provenance == "user",
                )
            )
        return out

    drift = 0
    for name, (_, messages, expected) in sorted(_fixtures().items()):
        actual = _human_message_from(build(messages))
        if actual != expected:
            drift += 1
            print(f"DRIFT {name}: daemon gives {actual!r}, golden says {expected!r}")
    print(f"{len(_fixtures()) - drift} match, {drift} drifted")
    return 1 if drift else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
