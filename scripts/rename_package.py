#!/usr/bin/env python3
"""Rename the package: one command.

The name is pending a trademark check. It is written in exactly one place
that the code reads (``[project] name`` in pyproject.toml); ``src/`` never
spells it (``tests/test_name.py`` enforces that). What Python still ties to
it is the source directory and the tests' imports, so this script:

1. rewrites ``[project] name`` in pyproject.toml;
2. moves ``src/<old>`` to ``src/<new>``;
3. rewrites whole-word mentions in ``tests/`` and ``scripts/``.

Prose (README, docs) is left to a human: a report dated before a rename
should keep the name it was written under.

Usage: python scripts/rename_package.py <new_name>
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path.cwd()


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]*", argv[0]):
        print("usage: rename_package.py <new_name>  (lowercase identifier)", file=sys.stderr)
        return 2
    new = argv[0]
    pyproject = ROOT / "pyproject.toml"
    old = str(tomllib.loads(pyproject.read_text())["project"]["name"])
    if old == new:
        print(f"already named {new}")
        return 0
    src_old, src_new = ROOT / "src" / old, ROOT / "src" / new
    if not src_old.is_dir() or src_new.exists():
        print(f"expected src/{old} and no src/{new}", file=sys.stderr)
        return 1

    text = pyproject.read_text()
    text, n = re.subn(
        rf'(?m)^(name\s*=\s*")({re.escape(old)})(")', rf"\g<1>{new}\g<3>", text, count=1
    )
    if n != 1:
        print("could not find [project] name in pyproject.toml", file=sys.stderr)
        return 1
    pyproject.write_text(text)
    src_old.rename(src_new)

    word = re.compile(rf"\b{re.escape(old)}\b")
    changed = 0
    for folder in ("tests", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            body = path.read_text(encoding="utf-8")
            updated = word.sub(new, body)
            if updated != body:
                path.write_text(updated, encoding="utf-8")
                changed += 1
    print(f"renamed {old} -> {new}: pyproject, src/{new}, {changed} files in tests/ and scripts/")
    print("then: uv sync, and review README/docs prose by hand")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
