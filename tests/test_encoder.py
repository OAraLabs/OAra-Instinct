"""The real encoder. Runs only where the pinned model has been fetched."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from instinct.embed.pins import BGE_SMALL_EN_V15, model_dir

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = model_dir(BGE_SMALL_EN_V15, ROOT / "data" / "models")

pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "onnx" / "model.onnx").is_file(), reason="pinned model not fetched"
)


@pytest.mark.model
def test_encodes_to_unit_vectors_of_the_model_width() -> None:
    from instinct.embed.encoder import OnnxEncoder

    encoder = OnnxEncoder(BGE_SMALL_EN_V15, MODEL_DIR)
    vectors = encoder.encode(["run the test suite", "run pytest", "what a lovely day"])
    assert vectors.shape == (3, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4)
    assert vectors[0] @ vectors[1] > vectors[0] @ vectors[2]
    again = encoder.encode(["run the test suite"])
    assert np.allclose(again[0], vectors[0], atol=1e-5)
    assert encoder.model_id == f"{BGE_SMALL_EN_V15.repo}@{BGE_SMALL_EN_V15.revision[:12]}"
