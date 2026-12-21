"""The rules: a tool named in the goal. The cascade's first stage, scored alone here."""

from __future__ import annotations

from typing import Final

from ..rules import NamedOption, RulesBackend
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = False


def build(ctx: Context) -> Candidate:
    # Its confidence is a fixed 1.0 per firing rule, not a score: nothing to calibrate.
    return Candidate("rules", RulesBackend([NamedOption()]), calibrate=False)
