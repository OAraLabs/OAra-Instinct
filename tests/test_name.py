"""The package name lives in pyproject.toml; src/ never spells it."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

from instinct._name import PACKAGE

ROOT = Path(__file__).resolve().parents[1]


def _project_name() -> str:
    return str(tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["name"])


def test_runtime_name_is_the_project_name() -> None:
    assert _project_name().replace("-", "_") == PACKAGE


def test_src_never_spells_the_package_name() -> None:
    word = re.compile(re.escape(_project_name()), re.IGNORECASE)
    offenders = [
        str(path.relative_to(ROOT))
        for path in (ROOT / "src").rglob("*")
        if path.is_file()
        and path.suffix in {".py", ".pyi", ".toml", ".json", ".md", ".txt"}
        and word.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_rename_script_moves_the_package_and_rewrites_every_mention(tmp_path: Path) -> None:
    copy = tmp_path / "repo"
    for part in ("pyproject.toml", "src", "tests", "scripts"):
        source = ROOT / part
        if source.is_dir():
            shutil.copytree(source, copy / part, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            copy.mkdir(exist_ok=True)
            shutil.copy2(source, copy / part)
    subprocess.run(
        [sys.executable, "scripts/rename_package.py", "renamed_pkg"],
        cwd=copy,
        check=True,
        capture_output=True,
    )
    assert (copy / "src" / "renamed_pkg").is_dir()
    assert not (copy / "src" / PACKAGE).exists()
    old = re.compile(rf"\b{re.escape(PACKAGE)}\b")
    leftovers = [
        str(p.relative_to(copy))
        for p in [copy / "pyproject.toml", *(copy / "tests").rglob("*.py")]
        if old.search(p.read_text(encoding="utf-8"))
    ]
    assert leftovers == []
