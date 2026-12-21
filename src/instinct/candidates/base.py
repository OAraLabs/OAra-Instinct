"""What an adapter hands the comparison: a backend plus a few optional hooks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..backend import Backend
from ..eval.harness import Item
from ..types import DecisionRequest


@dataclass(frozen=True)
class Context:
    """The rows every candidate is fitted, tuned and scored on, and where things live.

    ``train`` fits (kNN index, fine-tuning); ``tune`` shapes criteria, fits
    calibration and picks the threshold; ``test`` is scored once. All three
    have passed the privacy filter, so every candidate sees the same rows.
    """

    train: Sequence[Item]
    tune: Sequence[Item]
    test: Sequence[Item]
    catalog: Sequence[Mapping[str, str]]
    data_dir: Path
    #: Hosted and served candidates answer from their caches only.
    offline: bool
    #: Adapter-specific settings from the command line (``--set name.key=value``).
    settings: Mapping[str, str]
    log: Callable[[str], None]

    def setting(self, name: str, key: str, default: str) -> str:
        return self.settings.get(f"{name}.{key}", default)


@dataclass
class Candidate:
    """One entry in the comparison.

    Only ``name`` and ``backend`` are required. The hooks exist for what an
    engine timing can't see: a hosted call's own latency and bill, or a
    second question (the done-signal) answered from the same response.
    """

    #: How the report labels it.
    name: str
    #: The raw backend. The runner calibrates it on ``tune`` and thresholds it.
    backend: Backend
    #: False for a backend whose confidence isn't a score (the rules).
    calibrate: bool = True
    #: Aggregates only: pins, licences, vocabulary, settings.
    meta: dict[str, Any] = field(default_factory=dict)
    #: Run before scoring (fitting, a prefetch). Returns aggregates for the report.
    prepare: Callable[[Sequence[Item]], Mapping[str, Any]] | None = None
    #: "Can it reply now?" in 0..1, higher = more likely done; None if not answered.
    done_score: Callable[[DecisionRequest], float | None] | None = None
    #: Per-decision latency to report instead of the engine's (for example a
    #: hosted call's recorded time, not the cache read that replayed it).
    call_latency_ms: Callable[[DecisionRequest], float | None] | None = None
    #: Per-decision cost in USD. None: runs locally, no bill per call.
    call_cost_usd: Callable[[DecisionRequest], float | None] | None = None
    #: What the latency numbers measure.
    latency_label: str = "engine-measured, this Mac"
