"""The pre-commit guard: no data file ever reaches git."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from instinct.corpus.export import BUNDLE_FORMAT

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_no_data.py"
HOOK = ROOT / "scripts" / "hooks" / "pre-commit"


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    return tmp_path


def _stage(repo: Path, rel: str, content: bytes) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    _git(repo, "add", "-f", rel)


def _check(repo: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(CHECKER)], cwd=repo, capture_output=True, text=True)


def test_clean_source_passes(repo: Path) -> None:
    _stage(repo, "src/pkg/mod.py", b"x = 1\n")
    _stage(repo, "README.md", b"# hi\n")
    result = _check(repo)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        ("data/corpus/tool_choice.jsonl", b"{}\n"),
        ("data/notes.txt", b"anything under data/ is data\n"),
        ("nested/data/x.py", b"x = 1\n"),
        ("exports/rows.jsonl", b"{}\n"),
        ("exports/snap.db", b"not even sqlite\n"),
        ("model/model.onnx", b"\x08\x07"),
        ("stats.json", b"{}"),
        ("rows.csv", b"a,b\n"),
    ],
)
def test_data_paths_and_extensions_are_refused(repo: Path, rel: str, content: bytes) -> None:
    _stage(repo, rel, content)
    result = _check(repo)
    assert result.returncode == 1
    assert rel in result.stderr


def test_a_sqlite_file_is_refused_whatever_its_name(repo: Path) -> None:
    _stage(repo, "docs/innocent.txt", b"SQLite format 3\x00" + b"\x00" * 100)
    result = _check(repo)
    assert result.returncode == 1
    assert "SQLite" in result.stderr


def test_a_corpus_bundle_is_refused_whatever_its_name(repo: Path) -> None:
    # The header line every bundle starts with. Built, not spelled, so this
    # test file is not itself refused.
    header = json.dumps({"format": BUNDLE_FORMAT, "kind": "header"}) + "\n"
    _stage(repo, "docs/results.md", header.encode())
    result = _check(repo)
    assert result.returncode == 1
    assert "corpus" in result.stderr


def test_a_large_file_is_refused(repo: Path) -> None:
    _stage(repo, "docs/big.md", b"a" * (2 * 1024 * 1024 + 1))
    result = _check(repo)
    assert result.returncode == 1


def test_it_checks_the_staged_blob_not_the_working_tree(repo: Path) -> None:
    _stage(repo, "docs/note.md", b"SQLite format 3\x00")
    (repo / "docs" / "note.md").write_text("clean now, but the index still holds the db\n")
    assert _check(repo).returncode == 1


def test_the_hook_runs_the_checker_and_is_executable() -> None:
    assert HOOK.is_file()
    assert os.stat(HOOK).st_mode & stat.S_IXUSR
    assert "check_no_data.py" in HOOK.read_text()


def test_the_repo_ignores_data() -> None:
    result = subprocess.run(
        ["git", "check-ignore", "-q", "data/corpus/tool_choice.jsonl"], cwd=ROOT
    )
    assert result.returncode == 0
