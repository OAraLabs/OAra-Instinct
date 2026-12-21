"""The candidates for the WP-3.4b comparison. One adapter file each, one line here.

To add a candidate:

1. write ``candidates/<module>.py`` with ``build(ctx: Context) -> Candidate``;
2. add one line to :data:`REGISTRY`;
3. run ``python -m <package>.eval.compare --candidates <name>``.

It is scored on the same rows as every other candidate (train, tune and
test after the privacy filter), calibrated on tune, and added to the same
report. Adapter modules are imported only when their candidate runs, so one
candidate's optional dependencies never stop another from being scored.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from .base import Candidate, Context

__all__ = ["REGISTRY", "Candidate", "Context", "load", "sends_off_machine"]

#: name -> adapter module in this package.
REGISTRY: dict[str, str] = {
    "majority": "majority",
    "rules": "rules",
    "knn": "knn",
    "laya": "laya",
    "jev": "jev",
    "clm": "clm",
    "stub": "stub",
}


def load(name: str) -> Callable[[Context], Candidate]:
    if name not in REGISTRY:
        raise KeyError(f"no candidate {name!r}; registered: {', '.join(REGISTRY)}")
    module = importlib.import_module(f".{REGISTRY[name]}", __package__)
    build: Callable[[Context], Candidate] = module.build
    return build


def sends_off_machine(name: str) -> bool:
    """Whether candidate *name* may send rows or goals off the machine when online.

    Fails closed (returns ``True``) if an adapter omits ``SENDS_OFF_MACHINE``.
    """
    if name not in REGISTRY:
        raise KeyError(f"no candidate {name!r}; registered: {', '.join(REGISTRY)}")
    module = importlib.import_module(f".{REGISTRY[name]}", __package__)
    flag = getattr(module, "SENDS_OFF_MACHINE", None)
    return True if not isinstance(flag, bool) else flag
