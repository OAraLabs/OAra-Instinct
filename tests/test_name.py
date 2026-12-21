"""The package name lives in pyproject.toml; src/ never spells it."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

from instinct._name import PACKAGE

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _project_name() -> str:
    return str(_pyproject()["project"]["name"])


def test_runtime_name_matches_wheel_package_and_console_script() -> None:
    cfg = _pyproject()
    wheel_pkgs = cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"]
    assert wheel_pkgs == [f"src/{PACKAGE}"]
    scripts = cfg["project"]["scripts"]
    assert scripts[_project_name()] == f"{PACKAGE}.cli:main"


#: External upstream Hugging Face checkpoint identifiers pinned in local/pins.py
#: (immutable upstream repo IDs and checkpoint config.json key; never renamed).
_UPSTREAM_PIN_LITERALS = (
    "OAraLabs/OAra-Instinct-0.6B",
    "OAraLabs/OAra-Instinct-1.7B",
    '"oara_instinct"',
)


def test_src_never_spells_the_package_or_distribution_name() -> None:
    patterns = [
        re.compile(re.escape(PACKAGE), re.IGNORECASE),
        re.compile(re.escape(_project_name()), re.IGNORECASE),
    ]
    pins_rel = Path("src") / PACKAGE / "local" / "pins.py"
    offenders: list[str] = []
    for path in (ROOT / "src").rglob("*"):
        if not path.is_file() or path.suffix not in {
            ".py",
            ".pyi",
            ".toml",
            ".json",
            ".md",
            ".txt",
        }:
            continue
        text = path.read_text(encoding="utf-8")
        if path.relative_to(ROOT) == pins_rel:
            for literal in _UPSTREAM_PIN_LITERALS:
                text = text.replace(literal, "")
        if any(pat.search(text) for pat in patterns):
            offenders.append(str(path.relative_to(ROOT)))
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
    renamed_cfg = tomllib.loads((copy / "pyproject.toml").read_text(encoding="utf-8"))
    new_dist = renamed_cfg["project"]["name"]
    assert new_dist.endswith("-renamed-pkg") or new_dist == "renamed-pkg"
    assert renamed_cfg["project"]["scripts"][new_dist] == "renamed_pkg.cli:main"
    assert renamed_cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "src/renamed_pkg"
    ]
    assert f'"{new_dist}"' in (copy / "tests" / "test_cli.py").read_text(encoding="utf-8")
    old = re.compile(rf"\b{re.escape(PACKAGE)}\b")
    leftovers = [
        str(p.relative_to(copy))
        for p in [copy / "pyproject.toml", *(copy / "tests").rglob("*.py")]
        if old.search(p.read_text(encoding="utf-8"))
    ]
    assert leftovers == []
