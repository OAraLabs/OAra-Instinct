"""Tests for the oara-instinct CLI entrypoint and zero-dependency PyPI packaging."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from instinct import cli, serve
from instinct._name import DISTRIBUTION, VERSION

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_packaging_metadata_and_zero_core_dependencies() -> None:
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    proj = cfg["project"]
    assert proj["name"] == "oara-instinct"
    assert proj["dependencies"] == []
    assert proj["scripts"]["oara-instinct"] == "instinct.cli:main"
    assert cfg["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/instinct"]

    sdist_include = cfg["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    assert "src/instinct" in sdist_include
    assert "LICENSE" in sdist_include
    assert "NOTICE" in sdist_include
    assert not any(str(item).startswith("data") for item in sdist_include)


def test_cli_help_version_and_unknown_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "serve" in out

    assert cli.main(["--help"]) == 0
    assert "serve" in capsys.readouterr().out

    assert cli.main(["--version"]) == 0
    ver = capsys.readouterr().out.strip()
    assert ver == f"{DISTRIBUTION} {VERSION}"

    assert cli.main(["bogus"]) == 2
    err = capsys.readouterr().err
    assert "unknown command" in err


def test_cli_serve_forwards_args_and_prog(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], str | None]] = []

    def _fake_serve_main(argv: Any = None, *, prog: str | None = None) -> int:
        seen.append((list(argv or []), prog))
        return 0

    monkeypatch.setattr(serve, "main", _fake_serve_main)
    rc = cli.main(["serve", "--endpoint", "http://127.0.0.1:8097/v1/systemone", "--model", "m1"])
    assert rc == 0
    assert seen == [
        (
            ["--endpoint", "http://127.0.0.1:8097/v1/systemone", "--model", "m1"],
            f"{DISTRIBUTION} serve",
        )
    ]


def test_cli_serve_runs_stdio_handshake_end_to_end() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "instinct.cli",
            "serve",
            "--endpoint",
            "http://127.0.0.1:8097/v1/systemone",
        ],
        input="",
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    hello = json.loads(proc.stdout.strip())
    assert hello["hello"] is True
    assert hello["network"] == "loopback-only"
    assert hello["package"] == "instinct"
