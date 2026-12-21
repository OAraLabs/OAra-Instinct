"""Laya, as fine-tuned in WP-3.4, rescored on the comparison's rows. No retraining.

The weights are the configuration WP-3.4 selected on val (A), read from that
run's results file: its path and SHA-256 are checked before they load.
Needs the ``laya`` extra and the pinned checkpoint under ``data/models``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Final

from ..rules import TOOL_PREFIX
from ..types import ABSTAIN, ModelId
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = False

#: The WP-3.4 run that trained configuration A.
WP34_RESULTS = "results/wp34-20260926T033330Z.json"
MIN_COUNT = 5
MAX_WORDS = 12


def _short(description: str) -> str:
    first = " ".join(description.split()).split(". ")[0].rstrip(".")
    words = first.split()
    return " ".join(words[:MAX_WORDS]) + ("…" if len(words) > MAX_WORDS else "")


def build(ctx: Context) -> Candidate:
    import torch

    from .._name import PACKAGE
    from ..laya.backend import LayaBackend
    from ..laya.model import load_checkpoint
    from ..laya.pins import LAYA_TYPED_DECISIONS
    from ..laya.train import load_trained

    results = json.loads((ctx.data_dir / ctx.setting("laya", "results", WP34_RESULTS)).read_text())
    tuned = results["meta"]["fine_tune"]
    # The vocabulary exactly as WP-3.4 built it: first-correct labels in its train.
    recorded = [tuple(v) for v in results["meta"]["vocabulary"]]
    counts = Counter(i.label for i in ctx.train if i.label != ABSTAIN)
    descriptions = {c["id"]: c.get("description", "") for c in ctx.catalog}
    rebuilt = [
        (tool, _short(descriptions.get(tool, "")))
        for tool, n in ((label.removeprefix(TOOL_PREFIX), n) for label, n in counts.most_common())
        if n >= MIN_COUNT
    ]
    if sorted(rebuilt) != sorted(recorded):
        ctx.log("laya: train's vocabulary differs from WP-3.4's; using WP-3.4's, as trained")
    device = ctx.setting("laya", "device", "mps" if torch.backends.mps.is_available() else "cpu")
    pin = LAYA_TYPED_DECISIONS
    model, tok, cfg = load_checkpoint(pin, ctx.data_dir / "models")
    weights = Path(tuned["weights_path"])
    load_trained(model, weights, tuned["weights_sha256"])
    model.to(device)
    model.eval()
    vocab_version = results["backends"]["Laya fine-tuned (raw)"]["models"][0]["version"]
    backend = LayaBackend(
        model,
        tok,
        vocabulary=recorded,
        model_id=ModelId(f"{PACKAGE}.laya", vocab_version.split("+in.")[0]),
        max_len=int(cfg["max_len"]),
        head_max_len=int(cfg["head_max_len"]),
        device=device,
    )
    return Candidate(
        "laya",
        backend,
        meta={
            "model": f"{pin.repo}@{pin.revision}/typed-decisions",
            "license": pin.license,
            "fine_tune": "WP-3.4 configuration A (selected on val)",
            "weights_sha256": tuned["weights_sha256"],
            "device": f"{device}, fp32",
            "native_abstain": "an explicit none class",
            "training_data": "unknown: the card describes the method (RLCD), not the data",
        },
    )
