"""Thin NDJSON stdio server speaking Prometheus's ``SubprocessTransport`` protocol.

Run as ``python -m <package>.serve`` with Prometheus's ``pillars.shadow.command``.
On startup it writes a single ``hello`` line to stdout, then reads one JSON
request per line from stdin and writes one JSON decision per line to stdout:

    -> {"hello": true, "network": "loopback-only", "package": "...", "version": "...", ...}
    <- {"id": "s1", "request": {"point": "...", "table_id": "...", "options": [...], ...}}
    -> {"id": "s1", "decision": {"point": "...", "choice": "...", "abstain": ..., ...}}

Heavy inference stays in a separate long-lived local loopback server
(vLLM/SGLang at ``http://127.0.0.1:8000/v1/systemone``) so daemon restarts
never reload 17 GB of GPU weights. This live server is strictly loopback-only
and refuses any remote or hosted API endpoint; hosted API evaluation belongs
exclusively in offline synthetic benchmark scripts. Nothing in this module logs
or echoes conversation content.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from ._name import PACKAGE, VERSION
from .act import ActOrAbstain
from .backend import Backend
from .engine import Engine
from .local import LocalSystemOneClient, resolve_pin
from .nemotron import (
    DEFAULT_LOCAL_ENDPOINT,
    DEFAULT_LOCAL_MODEL,
    NemotronGuardBackend,
    NemotronRouterBackend,
    NemotronSkillBackend,
    NemotronToolBackend,
    SystemOneClient,
    SystemOneDecider,
)
from .types import DecisionPoint, DecisionRequest, InvalidRequest

_LOOPBACK_BACKEND_TYPES = (
    NemotronSkillBackend,
    NemotronToolBackend,
    NemotronGuardBackend,
    NemotronRouterBackend,
)


def _backends_are_loopback_only(backends: Sequence[Backend]) -> bool:
    """True only when *backends* is non-empty and every backend wraps a verified
    loopback-only :class:`SystemOneClient` (``allow_remote=False``) or an
    in-process :class:`LocalSystemOneClient`. Fails closed (returns False) for
    unknown, wrapped, or custom-transport backends."""
    if not backends:
        return False
    for backend in backends:
        if isinstance(backend, _LOOPBACK_BACKEND_TYPES):
            client = getattr(backend, "_client", None)
            if isinstance(client, (SystemOneClient, LocalSystemOneClient)) and (
                client.is_loopback_only
            ):
                continue
        return False
    return True


def _hello_payload(backends: Sequence[Backend]) -> dict[str, Any]:
    primary = backends[0].model if backends else None
    payload: dict[str, Any] = {
        "hello": True,
        "package": PACKAGE,
        "version": VERSION,
        "backend": (
            primary.to_dict() if primary is not None else {"name": PACKAGE, "version": VERSION}
        ),
        "points": sorted({p.value for b in backends for p in b.points}),
    }
    if _backends_are_loopback_only(backends):
        payload["network"] = "loopback-only"
    return payload


def handle_line(raw_line: str, engine: Engine) -> dict[str, Any] | None:
    """Process one NDJSON request line and return the JSON response object."""
    text = raw_line.strip()
    if not text:
        return None
    try:
        envelope = json.loads(text)
    except (ValueError, RecursionError):
        return {"id": None, "error": "invalid_json"}
    if not isinstance(envelope, Mapping):
        return {"id": None, "error": "invalid_envelope"}

    rid = envelope.get("id")
    raw_req = envelope.get("request")
    if not isinstance(raw_req, Mapping):
        return {"id": rid, "error": "missing_request"}

    raw_facts = envelope.get("facts")
    if raw_facts is None:
        raw_facts = raw_req.get("facts")
    facts = raw_facts if isinstance(raw_facts, Mapping) else None

    try:
        request = DecisionRequest.from_hooks(raw_req, facts=facts)
    except (InvalidRequest, TypeError, ValueError, RecursionError):
        return {"id": rid, "error": "invalid_request"}

    outcome = engine.decide(request)
    return {"id": rid, "decision": outcome.decision.record()}


def serve_stdio(
    backends: Sequence[Backend],
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> int:
    """Run the blocking NDJSON loop until EOF on *stdin*."""
    engine = Engine(backends)
    stdout.write(json.dumps(_hello_payload(backends), sort_keys=True) + "\n")
    stdout.flush()

    raw_stream = getattr(stdin, "buffer", None)
    if raw_stream is not None:
        for raw_bytes in raw_stream:
            try:
                line = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                stdout.write(
                    json.dumps({"id": None, "error": "invalid_utf8"}, sort_keys=True) + "\n"
                )
                stdout.flush()
                continue
            reply = handle_line(line, engine)
            if reply is None:
                continue
            stdout.write(json.dumps(reply, sort_keys=True) + "\n")
            stdout.flush()
        return 0

    for line in stdin:
        reply = handle_line(line, engine)
        if reply is None:
            continue
        stdout.write(json.dumps(reply, sort_keys=True) + "\n")
        stdout.flush()
    return 0


def build_backends(
    *,
    endpoint: str | None = None,
    model: str | None = None,
    local_model: str | None = None,
    models_dir: Path | None = None,
    device: str = "auto",
    points: Sequence[str] = (
        DecisionPoint.SKILL_SURFACE.value,
        DecisionPoint.TOOL_SURFACE.value,
        DecisionPoint.PRE_TOOL_GUARD.value,
        DecisionPoint.ROUTE.value,
    ),
    timeout_s: float = 2.0,
    attention_layout: str | None = None,
    needs_skill_min: float | None = None,
    skill_min_confidence: float | None = None,
    tool_min_confidence: float | None = 0.5,
    guard_injection_min: float | None = 0.5,
    act_model_path: Path | None = None,
) -> list[Backend]:
    """Assemble the configured loopback-only or in-process backends for :func:`serve_stdio`."""
    if local_model is not None and endpoint is not None:
        raise ValueError("cannot combine --local with --endpoint; choose one mode")
    if local_model is not None and model is not None:
        raise ValueError("cannot combine --local with --model; choose one mode")
    backends: list[Backend] = []
    if act_model_path is not None:
        raw = json.loads(act_model_path.read_text(encoding="utf-8"))
        backends.append(ActOrAbstain.from_dict(raw))

    wanted = {DecisionPoint(p) for p in points}
    nemotron_points = wanted & {
        DecisionPoint.SKILL_SURFACE,
        DecisionPoint.TOOL_SURFACE,
        DecisionPoint.PRE_TOOL_GUARD,
        DecisionPoint.ROUTE,
    }
    if nemotron_points:
        client: SystemOneDecider
        if local_model is not None:
            pin = resolve_pin(local_model)
            client = LocalSystemOneClient.from_pin(pin, models_dir=models_dir, device=device)
        else:
            client = SystemOneClient(
                endpoint=endpoint if endpoint is not None else DEFAULT_LOCAL_ENDPOINT,
                model=model or DEFAULT_LOCAL_MODEL,
                timeout_s=timeout_s,
                allow_remote=False,
                attention_layout=attention_layout,
            )
        if DecisionPoint.SKILL_SURFACE in nemotron_points:
            backends.append(
                NemotronSkillBackend(
                    client,
                    needs_skill_min=needs_skill_min,
                    min_confidence=skill_min_confidence,
                )
            )
        if DecisionPoint.TOOL_SURFACE in nemotron_points:
            backends.append(NemotronToolBackend(client, min_confidence=tool_min_confidence))
        if DecisionPoint.PRE_TOOL_GUARD in nemotron_points:
            backends.append(
                NemotronGuardBackend(client, is_injection_block_min=guard_injection_min)
            )
        if DecisionPoint.ROUTE in nemotron_points:
            backends.append(NemotronRouterBackend(client))
    return backends


def main(argv: Sequence[str] | None = None, *, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog or f"python -m {PACKAGE}.serve",
        description="NDJSON stdio decision server for Prometheus's pillar shadow seam.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help=(
            f"Loopback System One HTTP endpoint URL (default: {DEFAULT_LOCAL_ENDPOINT}; "
            "non-loopback endpoints are refused)."
        ),
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model id sent to the System One HTTP endpoint.",
    )
    parser.add_argument(
        "--local",
        dest="local_model",
        default=None,
        help=(
            "Run a pinned checkpoint in-process with no HTTP server (requires [local] extra; "
            "values: 0.6b, 1.7b, or a pinned repo id). Cannot be combined with --endpoint."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Cache directory holding fetched pinned checkpoints for --local.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
        help="Compute device for --local in-process inference (default: auto).",
    )
    parser.add_argument(
        "--points",
        default="skill_surface,tool_surface,pre_tool_guard,route",
        help="Comma-separated decision points to serve.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="Per-consult HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--attention-layout",
        default=None,
        choices=("state_sees_own_question", "state_sees_no_questions"),
        help="Optional vLLM decision_attention_layout override.",
    )
    parser.add_argument(
        "--needs-skill-min",
        type=float,
        default=None,
        help="Optional minimum needs_skill probability gate for skill_surface.",
    )
    parser.add_argument(
        "--skill-min-confidence",
        type=float,
        default=None,
        help="Optional minimum choice confidence gate for skill_surface (e.g. 0.95).",
    )
    parser.add_argument(
        "--tool-min-confidence",
        type=float,
        default=0.5,
        help="Minimum choice confidence gate for tool_surface (default: 0.5).",
    )
    parser.add_argument(
        "--guard-injection-min",
        type=float,
        default=0.5,
        help="Minimum is_injection score that escalates an allow verdict to block (default: 0.5).",
    )
    parser.add_argument(
        "--act-model",
        type=Path,
        default=None,
        help="Optional saved ActOrAbstain JSON model for tool_choice shadow.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    point_list = [p.strip() for p in args.points.split(",") if p.strip()]
    backends = build_backends(
        endpoint=args.endpoint,
        model=args.model,
        local_model=args.local_model,
        models_dir=args.models_dir,
        device=args.device,
        points=point_list,
        timeout_s=args.timeout,
        attention_layout=args.attention_layout,
        needs_skill_min=args.needs_skill_min,
        skill_min_confidence=args.skill_min_confidence,
        tool_min_confidence=args.tool_min_confidence,
        guard_injection_min=args.guard_injection_min,
        act_model_path=args.act_model,
    )
    return serve_stdio(backends)


if __name__ == "__main__":
    raise SystemExit(main())
