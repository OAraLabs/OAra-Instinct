"""Pinned local models: repo, revision, SHA-256 and licence, checked every time.

A model is named by a Hugging Face repo **and** a commit, and each file by
its SHA-256 and size. :func:`fetch` downloads the pinned revision once, over
HTTPS, straight from ``resolve/<revision>/<path>``: no hub client and no
floating ``main``. Every file is hashed before it is kept, and
:func:`verify` hashes it again before every load. Policy, enforced here:

- licence Apache-2.0 or MIT only;
- ~500 MB total by default (the embedding baseline's budget). A pin may
  declare its own ceiling (``max_total_bytes``, with the reason beside it),
  never above ``HARD_CEILING_BYTES``;
- local inference only: nothing here talks to anything but the download
  URL, and only when a file is missing.
"""

from __future__ import annotations

import hashlib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final

ALLOWED_LICENSES: Final = frozenset({"apache-2.0", "mit"})
MAX_TOTAL_BYTES: Final = 500 * 1024 * 1024
# Covers up to the pinned 1.7B BF16/FP16 Safetensors checkpoint (~3.56 GB)
# while still bounding any single pinned download.
HARD_CEILING_BYTES: Final = 4 * 1024 * 1024 * 1024
_CHUNK = 1 << 20

Opener = Callable[[str], IO[bytes]]


class PinError(RuntimeError):
    """A model file isn't what the pin says, or the pin breaks policy."""


@dataclass(frozen=True, slots=True)
class PinnedFile:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class ModelPin:
    repo: str
    #: A full commit hash, never a branch.
    revision: str
    #: As the repo's model card declares it (SPDX-style, lowercase).
    license: str
    files: tuple[PinnedFile, ...]
    #: How token vectors become one vector: "cls" or "mean".
    pooling: str = "cls"
    max_length: int = 256
    #: Size budget for this pin. Raising it needs a stated reason.
    max_total_bytes: int = MAX_TOTAL_BYTES

    @property
    def total_size(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def model_id(self) -> str:
        return f"{self.repo}@{self.revision[:12]}"


#: BAAI/bge-small-en-v1.5: 33M parameters, 384 dimensions, MIT. CLS pooling
#: per its 1_Pooling/config.json. The ONNX export is the repo's own. The
#: tokenizer's hash was taken on first download and cross-checked against
#: the git blob id the hub reports for this revision (688882a7…).
BGE_SMALL_EN_V15: Final = ModelPin(
    repo="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    license="mit",
    files=(
        PinnedFile(
            "onnx/model.onnx",
            "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            133_093_490,
        ),
        PinnedFile(
            "tokenizer.json",
            "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            711_396,
        ),
    ),
    pooling="cls",
    max_length=256,
)


def model_dir(pin: ModelPin, root: Path) -> Path:
    return Path(root) / pin.repo.replace("/", "__") / pin.revision


def _check_policy(pin: ModelPin) -> None:
    if pin.license.lower() not in ALLOWED_LICENSES:
        raise PinError(f"{pin.repo}: licence {pin.license!r} is not Apache-2.0 or MIT")
    if pin.max_total_bytes > HARD_CEILING_BYTES:
        raise PinError(
            f"{pin.repo}: declared ceiling {pin.max_total_bytes:,} B is over the hard cap"
        )
    if pin.total_size > pin.max_total_bytes:
        raise PinError(f"{pin.repo}: total size {pin.total_size:,} B is over its limit")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(pin: ModelPin, directory: Path) -> None:
    """Hash every pinned file. Raises :class:`PinError` on any difference."""
    _check_policy(pin)
    for f in pin.files:
        path = Path(directory) / f.path
        if not path.is_file():
            raise PinError(f"{f.path}: missing")
        size = path.stat().st_size
        if size != f.size:
            raise PinError(f"{f.path}: size {size} != pinned {f.size}")
        digest = _sha256(path)
        if digest != f.sha256:
            raise PinError(f"{f.path}: sha256 {digest} != pinned {f.sha256}")


def _open(url: str) -> IO[bytes]:
    response: IO[bytes] = urllib.request.urlopen(url, timeout=60)
    return response


def fetch(pin: ModelPin, root: Path, *, opener: Opener = _open) -> Path:
    """Download whatever is missing, verify everything, return the directory."""
    _check_policy(pin)
    target = model_dir(pin, root)
    for f in pin.files:
        path = target / f.path
        if path.is_file() and path.stat().st_size == f.size and _sha256(path) == f.sha256:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        url = f"https://huggingface.co/{pin.repo}/resolve/{pin.revision}/{f.path}"
        digest, size = hashlib.sha256(), 0
        try:
            with opener(url) as response, part.open("wb") as out:
                for chunk in iter(lambda: response.read(_CHUNK), b""):
                    size += len(chunk)
                    if size > f.size:
                        raise PinError(f"{f.path}: larger than pinned {f.size:,} B")
                    digest.update(chunk)
                    out.write(chunk)
            if digest.hexdigest() != f.sha256 or size != f.size:
                raise PinError(
                    f"{f.path}: sha256 {digest.hexdigest()} ({size} B) != pinned "
                    f"{f.sha256} ({f.size} B)"
                )
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    verify(pin, target)
    return target
