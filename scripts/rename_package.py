#!/usr/bin/env python3
"""Rename the import package: one command.

The package name lives in ``pyproject.toml``; ``src/`` never spells it
(``tests/test_name.py`` enforces that). What Python still ties to it is the
source directory, hatchling package config, console script target, and the
tests' imports, so this script:

1. rewrites ``pyproject.toml`` (``[project] name`` suffix if matching,
   ``[project.scripts]``, and ``[tool.hatch.build.targets.*]``);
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


def _current_package(meta: dict[str, object]) -> str:
    hatch = meta.get("tool", {})
    if isinstance(hatch, dict):
        build = hatch.get("hatch", {})
        if isinstance(build, dict):
            targets = build.get("build", {})
            if isinstance(targets, dict):
                wheel = targets.get("targets", {})
                if isinstance(wheel, dict):
                    w = wheel.get("wheel", {})
                    if isinstance(w, dict):
                        pkgs = w.get("packages")
                        if isinstance(pkgs, list) and pkgs and isinstance(pkgs[0], str):
                            return Path(pkgs[0]).name
    proj = meta.get("project", {})
    if isinstance(proj, dict) and isinstance(proj.get("name"), str):
        return str(proj["name"]).replace("-", "_")
    raise RuntimeError("could not determine current package name from pyproject.toml")


def main(argv: list[str]) -> int:
    if len(argv) != 1 or not re.fullmatch(r"[a-z][a-z0-9_]*", argv[0]):
        print("usage: rename_package.py <new_name>  (lowercase identifier)", file=sys.stderr)
        return 2
    new = argv[0]
    pyproject = ROOT / "pyproject.toml"
    meta = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    old = _current_package(meta)
    if old == new:
        print(f"already named {new}")
        return 0
    src_old, src_new = ROOT / "src" / old, ROOT / "src" / new
    if not src_old.is_dir() or src_new.exists():
        print(f"expected src/{old} and no src/{new}", file=sys.stderr)
        return 1

    text = pyproject.read_text(encoding="utf-8")
    dist_old = str(meta["project"]["name"])
    old_dash = old.replace("_", "-")
    new_dash = new.replace("_", "-")
    if dist_old in {old, old_dash}:
        dist_new = new_dash
    elif dist_old.endswith(f"-{old_dash}"):
        dist_new = dist_old[: -len(old_dash)] + new_dash
    else:
        dist_new = new_dash
    text, n = re.subn(
        rf'(?m)^(name\s*=\s*")({re.escape(dist_old)})(")',
        rf"\g<1>{dist_new}\g<3>",
        text,
        count=1,
    )
    if n != 1:
        print("could not find [project] name in pyproject.toml", file=sys.stderr)
        return 1
    text = text.replace(f'"{dist_old}"', f'"{dist_new}"')
    text = re.sub(rf"(?m)^{re.escape(dist_old)}(\s*=\s*)", rf"{dist_new}\1", text)
    text = text.replace(f'"{old}.', f'"{new}.')
    text = text.replace(f'"src/{old}"', f'"src/{new}"')
    pyproject.write_text(text, encoding="utf-8")
    src_old.rename(src_new)

    dist_word = re.compile(rf"\b{re.escape(dist_old)}\b")
    word = re.compile(rf"\b{re.escape(old)}\b")
    changed = 0
    for folder in ("tests", "scripts"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            body = path.read_text(encoding="utf-8")
            updated = dist_word.sub(dist_new, body)
            updated = word.sub(new, updated)
            if updated != body:
                path.write_text(updated, encoding="utf-8")
                changed += 1
    print(f"renamed {old} -> {new}: pyproject, src/{new}, {changed} files in tests/ and scripts/")
    print("then: uv sync, and review README/docs prose by hand")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
