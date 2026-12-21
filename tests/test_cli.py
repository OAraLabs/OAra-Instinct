"""Tests for the oara-instinct CLI entrypoint and zero-dependency PyPI packaging."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from instinct import _name, cli, serve
from instinct._name import DISTRIBUTION, PACKAGE, VERSION
from instinct.nemotron import SystemOneConfigError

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
    assert "serve" in capsys.readouterr().out

    for flag in ("-h", "--help"):
        assert cli.main([flag]) == 0
        assert "serve" in capsys.readouterr().out

    for flag in ("-V", "--version"):
        assert cli.main([flag]) == 0
        ver = capsys.readouterr().out.strip()
        assert ver == f"{DISTRIBUTION} {VERSION}"

    with pytest.raises(SystemExit) as exc_help:
        cli.main(["serve", "--help"])
    assert exc_help.value.code == 0
    assert "--endpoint" in capsys.readouterr().out

    assert cli.main(["bogus"]) == 2
    assert "unknown command" in capsys.readouterr().err

    with pytest.raises(SystemOneConfigError, match="non-loopback"):
        cli.main(["serve", "--endpoint", "https://example.invalid/v1/systemone"])


def test_editable_distribution_fallback_resolves_via_entry_points(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from importlib import metadata

    class _FakeEP:
        module = f"{PACKAGE}.cli"

    class _FakeDist:
        def __init__(self) -> None:
            self.entry_points = (_FakeEP(),)
            self.metadata = {"Name": "oara-instinct"}

    monkeypatch.setattr(metadata, "packages_distributions", lambda: {})
    monkeypatch.setattr(metadata, "distributions", lambda: [_FakeDist()])
    assert _name._distribution() == "oara-instinct"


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
