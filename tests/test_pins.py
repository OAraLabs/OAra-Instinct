"""Model pinning: repo, revision, SHA-256, licence, size. Fetched once, verified always."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pytest

from instinct.embed.pins import (
    ALLOWED_LICENSES,
    BGE_SMALL_EN_V15,
    MAX_TOTAL_BYTES,
    ModelPin,
    PinError,
    PinnedFile,
    fetch,
    verify,
)

BODY = b"pretend these are weights"


def _pin(**overrides: object) -> ModelPin:
    fields: dict[str, object] = {
        "repo": "org/model",
        "revision": "a" * 40,
        "license": "mit",
        "files": (PinnedFile("onnx/model.onnx", hashlib.sha256(BODY).hexdigest(), len(BODY)),),
    }
    fields.update(overrides)
    return ModelPin(**fields)  # type: ignore[arg-type]


class FakeHub:
    def __init__(self, body: bytes = BODY) -> None:
        self.body = body
        self.urls: list[str] = []

    def __call__(self, url: str) -> io.BytesIO:
        self.urls.append(url)
        return io.BytesIO(self.body)


def test_the_shipped_pin_is_complete_and_within_policy() -> None:
    pin = BGE_SMALL_EN_V15
    assert re.fullmatch(r"[0-9a-f]{40}", pin.revision)
    assert pin.license in ALLOWED_LICENSES
    assert pin.total_size < MAX_TOTAL_BYTES
    for f in pin.files:
        assert re.fullmatch(r"[0-9a-f]{64}", f.sha256)
        assert f.size > 0


def test_fetch_downloads_the_pinned_revision_and_verifies(tmp_path: Path) -> None:
    hub = FakeHub()
    target = fetch(_pin(), tmp_path, opener=hub)
    assert hub.urls == [f"https://huggingface.co/org/model/resolve/{'a' * 40}/onnx/model.onnx"]
    assert (target / "onnx" / "model.onnx").read_bytes() == BODY
    verify(_pin(), target)
    fetch(_pin(), tmp_path, opener=hub)
    assert len(hub.urls) == 1  # already there and verified: no second download


def test_a_hash_mismatch_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(PinError, match="sha256"):
        fetch(_pin(), tmp_path, opener=FakeHub(b"tampered weights!!!!!!!!!"))
    assert not any(p.is_file() for p in tmp_path.rglob("*"))


def test_a_licence_outside_apache_and_mit_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PinError, match="licen"):
        fetch(_pin(license="cc-by-nc-4.0"), tmp_path, opener=FakeHub())


def test_a_model_over_the_size_limit_is_refused(tmp_path: Path) -> None:
    big = (PinnedFile("m.onnx", "0" * 64, MAX_TOTAL_BYTES + 1),)
    with pytest.raises(PinError, match="size"):
        fetch(_pin(files=big), tmp_path, opener=FakeHub())


def test_verify_catches_a_file_changed_after_download(tmp_path: Path) -> None:
    target = fetch(_pin(), tmp_path, opener=FakeHub())
    (target / "onnx" / "model.onnx").write_bytes(b"changed")
    with pytest.raises(PinError):
        verify(_pin(), target)


def test_the_laya_pin_is_apache_licensed_pinned_and_within_its_declared_ceiling() -> None:
    from instinct.embed.pins import HARD_CEILING_BYTES
    from instinct.laya.pins import LAYA_TYPED_DECISIONS as pin

    assert pin.repo == "convaiinnovations/laya"
    assert re.fullmatch(r"[0-9a-f]{40}", pin.revision)
    assert pin.license == "apache-2.0"
    assert all(re.fullmatch(r"[0-9a-f]{64}", f.sha256) for f in pin.files)
    assert pin.total_size <= pin.max_total_bytes <= HARD_CEILING_BYTES
    assert {f.path for f in pin.files} >= {
        "typed-decisions/model.safetensors",
        "typed-decisions/encoder/config.json",
        "typed-decisions/tokenizer/tokenizer.json",
    }


def test_no_pin_can_raise_its_ceiling_past_the_hard_cap(tmp_path: Path) -> None:
    from instinct.embed.pins import HARD_CEILING_BYTES

    with pytest.raises(PinError, match="ceiling"):
        fetch(_pin(max_total_bytes=HARD_CEILING_BYTES + 1), tmp_path, opener=FakeHub())
