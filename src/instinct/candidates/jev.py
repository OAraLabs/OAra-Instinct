"""Jev (TypeSafe) via OpenRouter: the reference backend.

``prepare`` sends every tune and test row once, uncached ones only, under the
$5 cap; scoring then replays the cache. So the latency and cost reported are
each decision's own recorded call, not the cache read that replayed it.
Offline, nothing is sent and a row without a cached response is an error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Final

from ..eval.harness import Item
from ..jev.backend import JevBackend
from ..jev.client import PINNED_MODEL, PROVIDER, SPEND_CAP_USD, JevClient, load_api_key
from ..jev.criteria import VERSIONS
from ..privacy import require_site_terms, site_terms_metadata
from ..types import DecisionRequest
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = True


def build(ctx: Context) -> Candidate:
    criteria = VERSIONS[ctx.setting("jev", "criteria", "v1")]
    terms_meta = site_terms_metadata() if ctx.offline else require_site_terms()
    key = None if ctx.offline else load_api_key(dotenv=Path(".env"))
    client = JevClient(
        key,
        ctx.data_dir / "jev",
        spend_cap_usd=float(ctx.setting("jev", "cap_usd", str(SPEND_CAP_USD))),
    )
    backend = JevBackend(client, criteria, require_terms=not ctx.offline)
    workers = int(ctx.setting("jev", "workers", "4"))

    def prefetch(items: Sequence[Item]) -> Mapping[str, Any]:
        step = max(1, len(items) // 20)

        def progress(done: int, total: int) -> None:
            if done % step == 0 or done == total:
                ctx.log(f"jev: {done}/{total} sent, ${client.spent_usd:.4f} spent so far")

        if client.offline:
            return {"offline": True, **terms_meta}
        report = backend.prefetch([i.request for i in items], workers=workers, progress=progress)
        return {
            **asdict(report),
            **terms_meta,
            "ledger": client.ledger,
            "provider_used": client.provider,
            "data_collection_fallback": client.data_collection_fallback,
        }

    def latency(request: DecisionRequest) -> float | None:
        result = backend.recorded(request)
        return None if result is None else result.latency_ms

    def cost(request: DecisionRequest) -> float | None:
        result = backend.recorded(request)
        return None if result is None else result.cost_usd

    return Candidate(
        "jev",
        backend,
        prepare=prefetch,
        done_score=backend.done_score,
        call_latency_ms=latency,
        call_cost_usd=cost,
        latency_label="the recorded OpenRouter call, from this Mac, network included",
        meta={
            "model": PINNED_MODEL,
            "provider": PROVIDER,
            "served": client.version,
            "criteria": criteria.key,
            "tools": list(criteria.tool_names),
            "done_levels": list(criteria.done_levels),
            "native_abstain": "none: abstain comes only from the calibrated threshold",
            **terms_meta,
        },
    )
