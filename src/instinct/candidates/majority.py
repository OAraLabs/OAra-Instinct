"""The floor: always the most common tool in train, at its train share."""

from __future__ import annotations

from collections import Counter
from typing import Final

from ..eval.baselines import Constant
from ..types import ABSTAIN
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = False


def build(ctx: Context) -> Candidate:
    labels = Counter(i.label for i in ctx.train if i.label != ABSTAIN)
    top, n = labels.most_common(1)[0]
    return Candidate(
        "majority",
        Constant(top, n / len(ctx.train)),
        meta={"choice": top, "train_share": n / len(ctx.train)},
    )
