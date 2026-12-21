"""Fast, bounded, local decisions for the Prometheus daemon.

It advises; open Prometheus decides. See README.md for the principles.
"""

from ._name import PACKAGE, VERSION
from .backend import Backend
from .engine import Engine, JsonlRecorder, MemoryRecorder, Outcome, Recorder
from .rules import DescriptionOverlap, NamedOption, RulesBackend
from .types import (
    ABSTAIN,
    Answer,
    CallFact,
    Decision,
    DecisionPoint,
    DecisionRequest,
    Fact,
    InvalidAnswer,
    InvalidRequest,
    ModelId,
    Option,
)

__version__ = VERSION

__all__ = [
    "ABSTAIN",
    "PACKAGE",
    "Answer",
    "Backend",
    "CallFact",
    "Decision",
    "DecisionPoint",
    "DecisionRequest",
    "DescriptionOverlap",
    "Engine",
    "Fact",
    "InvalidAnswer",
    "InvalidRequest",
    "JsonlRecorder",
    "MemoryRecorder",
    "ModelId",
    "NamedOption",
    "Option",
    "Outcome",
    "Recorder",
    "RulesBackend",
    "__version__",
]
