#!/usr/bin/env python3
"""Pre-commit guard: refuse any data file.

The tool-selection corpus is real user data. It lives only in the gitignored
``data/`` directory on local machines: never in git, never in a PR. This
check reads what is STAGED (the index blob, not the working tree) and
refuses the commit when any staged file:

- sits under a directory named ``data``;
- has a data extension (databases, JSON/JSONL/CSV, arrays, model weights,
  archives);
- is a SQLite database, whatever its name;
- is a corpus bundle, whatever its name (its header line);
- is larger than 2 MiB.

Stdlib only and Python 3.9+, because the hook runs whatever ``python3`` is on
PATH. Enable once per clone: ``git config core.hooksPath scripts/hooks``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import PurePosixPath

DATA_DIRS = frozenset({"data"})
DATA_SUFFIXES = frozenset(
    {
        # databases
        ".db",
        ".sqlite",
        ".sqlite3",
        ".db-wal",
        ".db-shm",
        ".wal",
        ".shm",
        # rows
        ".json",
        ".jsonl",
        ".ndjson",
        ".csv",
        ".tsv",
        ".parquet",
        ".arrow",
        ".feather",
        # arrays and model weights
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".onnx",
        ".safetensors",
        ".bin",
        ".pt",
        ".pth",
        ".gguf",
        ".h5",
        # archives
        ".gz",
        ".zst",
        ".xz",
        ".bz2",
        ".zip",
        ".tar",
        ".7z",
    }
)
SQLITE_MAGIC = b"SQLite format 3\x00"
# The first line of every corpus bundle (corpus/export.py, BUNDLE_FORMAT).
CORPUS_HEADER = re.compile(rb'"format"\s*:\s*"tool-choice-corpus/')
MAX_BYTES = 2 * 1024 * 1024


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def staged_paths() -> list[str]:
    out = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def problems(path: str, blob: bytes) -> list[str]:
    found = []
    pure = PurePosixPath(path)
    if any(part.lower() in DATA_DIRS for part in pure.parts[:-1]):
        found.append("is under a data/ directory")
    suffixes = [s.lower() for s in pure.suffixes]
    if any(s in DATA_SUFFIXES for s in suffixes):
        found.append(f"has a data extension ({''.join(pure.suffixes)})")
    if blob.startswith(SQLITE_MAGIC):
        found.append("is a SQLite database")
    if CORPUS_HEADER.search(blob):
        found.append("is a corpus bundle")
    if len(blob) > MAX_BYTES:
        found.append(f"is {len(blob):,} bytes (limit {MAX_BYTES:,})")
    return found


def main() -> int:
    refused = []
    for path in staged_paths():
        blob = _git("cat-file", "-p", f":{path}")
        for problem in problems(path, blob):
            refused.append(f"  {path}: {problem}")
    if refused:
        print("Refusing to commit data files:", file=sys.stderr)
        print("\n".join(refused), file=sys.stderr)
        print(
            "The corpus and anything derived from it stay in the gitignored data/ "
            "directory. Unstage these files; never bypass this check.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
