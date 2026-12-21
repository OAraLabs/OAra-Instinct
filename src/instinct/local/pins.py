"""Pinned local checkpoints for single-process inference.

Only the exact Apache-2.0 checkpoints listed here can be fetched or loaded by
the single-process runtime: each file is pinned by Hugging Face repo, full
40-char commit SHA, SHA-256 digest, and exact byte size, verified on disk
before every load via :func:`..embed.pins.verify`.

Nothing in this package downloads or executes model-repo Python files
(``serve_*.py``, ``trust_remote_code``): only ``config.json``, the tokenizer
files, and ``model.safetensors`` are pinned and loaded strictly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from .._name import DISTRIBUTION
from ..embed.pins import ModelPin, PinError, PinnedFile

#: Section key inside the upstream checkpoint's config.json carrying head dims.
CONFIG_META_KEY: Final = "oara_instinct"

#: 0.6B dual-encoder + multi-head decision model (~1.24 GB total, Apache-2.0).
DECISION_0_6B: Final = ModelPin(
    repo="OAraLabs/OAra-Instinct-0.6B",
    revision="d7b2fe89bc7930d0f1ec1383291041e77785504c",
    license="apache-2.0",
    files=(
        PinnedFile(
            "config.json",
            "02de0121b12df40bebefd33e5279d12750d8e8a1d1b4bda454678cac5d94d9bc",
            1_948,
        ),
        PinnedFile(
            "tokenizer.json",
            "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
            11_422_650,
        ),
        PinnedFile(
            "tokenizer_config.json",
            "04b1682c59acbd057f4c9072297faa73d56fc9de053094c659cdb4c464f58f86",
            694,
        ),
        PinnedFile(
            "model.safetensors",
            "af5618fa143783537c2e17e78c1e1d03e22c10bfb2d8b53b2d628fda1c3cf070",
            1_223_678_632,
        ),
    ),
    pooling="attention",
    max_length=1024,
    # 0.6B Safetensors weights + tokenizer (~1.24 GB); declared above 500 MB baseline.
    max_total_bytes=1_500_000_000,
)

#: 1.7B dual-encoder + multi-head decision model (~3.56 GB total, Apache-2.0).
DECISION_1_7B: Final = ModelPin(
    repo="OAraLabs/OAra-Instinct-1.7B",
    revision="e386b6e59c2679dd09157e43311be110ca88fa73",
    license="apache-2.0",
    files=(
        PinnedFile(
            "config.json",
            "3f43523588dea5bff30bca6a97a196eb3412a2eefb03b5065f642656835cd011",
            1_948,
        ),
        PinnedFile(
            "tokenizer.json",
            "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
            11_422_650,
        ),
        PinnedFile(
            "tokenizer_config.json",
            "04b1682c59acbd057f4c9072297faa73d56fc9de053094c659cdb4c464f58f86",
            694,
        ),
        PinnedFile(
            "model.safetensors",
            "596eb99802e86e335f57a83f0437c5a65b827cb8a3e9836ffa9598d0ea165051",
            3_550_397_544,
        ),
    ),
    pooling="attention",
    max_length=1024,
    # 1.7B Safetensors weights + tokenizer (~3.56 GB); declared under HARD_CEILING_BYTES.
    max_total_bytes=3_800_000_000,
)

LOCAL_PINS: Final[dict[str, ModelPin]] = {
    "0.6b": DECISION_0_6B,
    "1.7b": DECISION_1_7B,
}

_PIN_BY_KEY: Final[dict[str, ModelPin]] = {
    "0.6b": DECISION_0_6B,
    "1.7b": DECISION_1_7B,
    DECISION_0_6B.repo.lower(): DECISION_0_6B,
    DECISION_1_7B.repo.lower(): DECISION_1_7B,
}


def default_models_dir() -> Path:
    """Default cache root for pinned local checkpoints."""
    return Path.home() / ".cache" / DISTRIBUTION / "models"


def resolve_pin(name: str) -> ModelPin:
    """Resolve a pinned local checkpoint by alias (``0.6b``, ``1.7b``) or repo id.

    Refuses arbitrary paths or unpinned repositories with :class:`PinError`.
    """
    key = name.strip().lower()
    pin = _PIN_BY_KEY.get(key)
    if pin is None:
        supported = ", ".join(sorted(LOCAL_PINS))
        raise PinError(
            f"unknown or unpinned local model {name!r}; "
            f"only pinned models are supported ({supported})"
        )
    return pin
