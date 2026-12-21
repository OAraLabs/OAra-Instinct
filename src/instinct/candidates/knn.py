"""The plain embeddings baseline (WP-3.3): kNN over bge-small-en-v1.5, fitted on train.

With structured result facts, k=15 and temperature 0.05, as WP-3.3 fixed them
before any number was seen. Needs the ``embed`` extra and the pinned model
under ``data/models``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any, Final

from ..eval.harness import Item
from .base import Candidate, Context

SENDS_OFF_MACHINE: Final[bool] = False


def build(ctx: Context) -> Candidate:
    import onnxruntime

    from ..embed.encoder import OnnxEncoder
    from ..embed.knn import KnnBackend
    from ..embed.pins import BGE_SMALL_EN_V15, model_dir

    pin = BGE_SMALL_EN_V15
    k = int(ctx.setting("knn", "k", "15"))
    temperature = float(ctx.setting("knn", "temperature", "0.05"))
    encoder = OnnxEncoder(pin, model_dir(pin, ctx.data_dir / "models"))
    knn = KnnBackend(encoder, k=k, temperature=temperature)

    def fit(_: Sequence[Item]) -> Mapping[str, Any]:
        started = time.perf_counter()
        knn.fit([(item.request, item.label) for item in ctx.train])
        return {
            "fitted_on": "train",
            "rows": len(ctx.train),
            "seconds": round(time.perf_counter() - started, 1),
        }

    return Candidate(
        "knn",
        knn,
        prepare=fit,
        meta={
            "model": f"{pin.repo}@{pin.revision}",
            "license": pin.license,
            "runtime": f"onnxruntime {onnxruntime.__version__}, CPU",
            "k": k,
            "temperature": temperature,
            "native_abstain": "an explicit abstain class trained on none-correct rows",
        },
    )
