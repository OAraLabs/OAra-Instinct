"""The pinned Laya checkpoint.

convaiinnovations/laya, the ``typed-decisions`` checkpoint, at one commit.
Licence confirmed before anything was downloaded (2026-09-25), from the hub
itself at this revision: the card metadata and the tag both say
``apache-2.0``. The backbone, answerdotai/ModernBERT-large, is Apache-2.0
too. Only the files needed to run it are pinned: the weights (safetensors, so
loading runs no code), the encoder config, the tokenizer and the head
config. The repo also ships Python (rl_common.py, rl_agent_api.py). None of
it is downloaded or run: ``laya/model.py`` re-implements the head from its
documented architecture and loads the weights strictly.

Its 842.6 MB is over the embedding baseline's 500 MB budget, so this pin
declares a 1 GB ceiling for WP-3.4.
"""

from __future__ import annotations

from typing import Final

from ..embed.pins import ModelPin, PinnedFile

LAYA_TYPED_DECISIONS: Final = ModelPin(
    repo="convaiinnovations/laya",
    revision="55cf4c4ebb4ebe31b2550e8bdf3bd21b99753851",
    license="apache-2.0",
    files=(
        PinnedFile(
            "typed-decisions/model.safetensors",
            "4fa56de72383a9d3efa9cfa78955733c81b9fc8067a587ca4beb82c78107a24e",
            842_609_220,
        ),
        PinnedFile(
            "typed-decisions/encoder/config.json",
            "5268d24ad3b77c8151de5dcb0762ba4391619aad9ab0bda33e36fb083cfeae6d",
            2_084,
        ),
        PinnedFile(
            "typed-decisions/rl_agent_config.json",
            "ebf0cd524d92342a6be5e48e9fca3d7c2babfb5a56ccd79d2171ef5d8c7f7be8",
            847,
        ),
        PinnedFile(
            "typed-decisions/tokenizer/tokenizer.json",
            "6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30",
            3_583_228,
        ),
        PinnedFile(
            "typed-decisions/tokenizer/tokenizer_config.json",
            "08d4cf3ac4dca381759441b85b91a6d40e688471dcd33d15d6649eb0a9a854d1",
            337,
        ),
    ),
    pooling="markers",
    max_length=1024,
    max_total_bytes=1_000_000_000,
)
