"""The pre-commit guard: no secret or private address ever reaches git.

Every key-shaped value here is generated at run time (``secrets``), so this
file holds nothing that its own scan, or the hook, would refuse.
"""

from __future__ import annotations

import importlib.util
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts" / "check_no_secrets.py"
DATA_CHECKER = ROOT / "scripts" / "check_no_data.py"
HOOK = ROOT / "scripts" / "hooks" / "pre-commit"

# Characters that spell none of the placeholder words (test, fake, your-key,
# xxxx ...), so a random value is never exempted by chance.
SAFE = "bgijqwzBGIJQWZ123456789"
HEX = "123456789abcdef"  # no 0: a run of zeros is a placeholder


def _rand(n: int, alphabet: str = SAFE) -> str:
    return "".join(secrets.choice(alphabet) for _ in range(n))


# Pattern name -> a fresh value that pattern must refuse.
FAKES: dict[str, Callable[[], str]] = {
    "OpenRouter API key": lambda: "sk-or-v1-" + _rand(64, HEX),
    "Anthropic API key": lambda: "sk-ant-api03-" + _rand(40),
    "sk- API key": lambda: "sk-proj-" + _rand(40),
    "sk_live/sk_test key": lambda: "sk_" + "live_" + _rand(24),
    "GitHub token": lambda: "ghp_" + _rand(36),
    "Hugging Face token": lambda: "hf_" + _rand(34),
    "AWS access key": lambda: "AKIA" + _rand(16, "BGIJQWZ123456789"),
    "Google API key": lambda: "AIza" + _rand(35),
    "xAI API key": lambda: "xai-" + _rand(30),
    "Slack token": lambda: "xoxb-" + _rand(30),
    "o1_ plan key": lambda: "o1_" + _rand(30),
    "Alibaba workspace endpoint": lambda: (
        "ws-" + _rand(14, "bgijqwz123456789") + ".cn-beijing.maas.aliyuncs.com"
    ),
    "secret assigned to a credential name": lambda: "api_key" + ' = "' + _rand(40) + '"',
    "Telegram bot token": lambda: _rand(10, "123456789") + ":" + _rand(35),
    "private key material": lambda: "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----",
    "user SSH key path": lambda: "/home/" + _rand(6, "bgijqwz") + "/.ssh/id_" + "rsa",
    "100.x.x.x address": lambda: "100." + ".".join(str(secrets.randbelow(256)) for _ in "abc"),
}


def _env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in {"GIT_DIR", "GIT_INDEX_FILE"}}
    # Throwaway repos must not inherit this machine's git config: a global
    # hooksPath, commit signing or diff.renames=false would change what they do.
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, env=_env(), check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.invalid")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "diff.renames", "true")
    return tmp_path


def _stage(repo: Path, rel: str, content: bytes) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    _git(repo, "add", "-f", rel)


def _check(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECKER), *args], cwd=repo, env=_env(), capture_output=True, text=True
    )


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_no_secrets", CHECKER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_clean_files_pass(repo: Path) -> None:
    _stage(repo, "src/pkg/mod.py", b"x = 1\n")
    _stage(repo, "README.md", b"# hi\n")
    result = _check(repo)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


@pytest.mark.parametrize("name", list(FAKES))
def test_each_shape_is_refused_by_file_line_and_name_only(repo: Path, name: str) -> None:
    value = FAKES[name]()
    _stage(repo, "docs/notes.md", f"# notes\nqzv_marker {value}\n".encode())
    result = _check(repo)
    out = result.stdout + result.stderr
    # Booleans first, so a failing assert never quotes the value either.
    printed_value = value in out
    assert result.returncode == 1, out.replace(value, "<VALUE>")
    assert f"  docs/notes.md:2: {name}" in result.stderr.splitlines()
    assert not printed_value, "the value was printed"
    assert "qzv_marker" not in out, "the line was printed"


@pytest.mark.parametrize(
    "value",
    [
        "sk-or-v1-" + "your-key-here-" + "q" * 20,
        "sk-ant-" + "api03-EXAMPLE" + "q" * 30,
        "ghp_" + "x" * 36,
        "api_key: " + "redacted" + "q" * 30,
        "sk-or-v1-" + "0" * 64,
    ],
    ids=["your-key", "example", "xxxx", "redacted", "zeros"],
)
def test_placeholders_pass(repo: Path, value: str) -> None:
    _stage(repo, "docs/setup.md", f"Set it like this: {value}\n".encode())
    result = _check(repo)
    assert result.returncode == 0, result.stderr


def test_a_placeholder_word_never_exempts_an_address(repo: Path) -> None:
    _stage(repo, "docs/example.md", f"example host: {FAKES['100.x.x.x address']()}\n".encode())
    result = _check(repo)
    assert result.returncode == 1
    assert "  docs/example.md:1: 100.x.x.x address" in result.stderr.splitlines()


def test_a_word_elsewhere_on_the_line_does_not_exempt_a_real_key(repo: Path) -> None:
    # Prometheus's hook checks placeholders against the whole line. This checks
    # the matched token, so "test" in a comment cannot wave a real key through.
    key = FAKES["OpenRouter API key"]()
    _stage(repo, "tests/test_x.py", f'KEY = "{key}"  # the test fixture\n'.encode())
    result = _check(repo)
    assert result.returncode == 1
    assert "  tests/test_x.py:1: OpenRouter API key" in result.stderr.splitlines()


@pytest.mark.parametrize(
    "rel", [".env", ".env.local", ".env,", ".envrc", "config/prod.env", "deploy/.env/vars"]
)
def test_env_files_are_refused_by_name(repo: Path, rel: str) -> None:
    _stage(repo, rel, b"nothing secret in here\n")
    result = _check(repo)
    assert result.returncode == 1
    assert f"  {rel}: named like an env file" in result.stderr.splitlines()


def test_a_renamed_and_edited_file_is_scanned(repo: Path) -> None:
    body = "".join(f"setting_{i} = {i}\n" for i in range(10))
    _stage(repo, "settings.py", body.encode())
    _git(repo, "commit", "-q", "-m", "clean")
    _git(repo, "mv", "settings.py", "config.py")
    (repo / "config.py").write_text(body + f'token = "{FAKES["GitHub token"]()}"\n')
    _git(repo, "add", "config.py")
    assert _git(repo, "diff", "--cached", "--name-status").startswith("R")
    result = _check(repo)
    assert result.returncode == 1
    assert "  config.py:11: GitHub token" in result.stderr.splitlines()


def test_a_staged_deletion_is_not_an_error(repo: Path) -> None:
    _stage(repo, "old.py", b"x = 1\n")
    _git(repo, "commit", "-q", "-m", "c")
    _git(repo, "rm", "-q", "old.py")
    result = _check(repo)
    assert result.returncode == 0, result.stderr


def test_it_checks_the_staged_blob_not_the_working_tree(repo: Path) -> None:
    _stage(repo, "docs/note.md", FAKES["Slack token"]().encode())
    (repo / "docs" / "note.md").write_text("clean now, but the index still holds the token\n")
    assert _check(repo).returncode == 1


def test_binary_content_is_scanned(repo: Path) -> None:
    _stage(repo, "assets/logo.png", b"\x00\xff" + FAKES["AWS access key"]().encode() + b"\x00")
    result = _check(repo)
    assert result.returncode == 1
    assert "  assets/logo.png:1: AWS access key" in result.stderr.splitlines()


def test_outside_a_repo_it_refuses_and_says_it_did_not_run(tmp_path: Path) -> None:
    env = _env()
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path.parent)
    result = subprocess.run(
        [sys.executable, str(CHECKER)], cwd=tmp_path, env=env, capture_output=True, text=True
    )
    assert result.returncode == 2
    assert "did not run" in result.stderr


def test_the_self_test_passes_and_every_pattern_has_a_fake() -> None:
    module = _load()
    assert module.self_test() is None
    assert {name for name, _pattern, _exempt in module.PATTERNS} == set(FAKES)


def test_a_broken_pattern_fails_the_self_test_and_nothing_is_scanned(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load()
    never = re.compile(r"(?!)")
    monkeypatch.setattr(
        module,
        "PATTERNS",
        tuple(
            (name, never if name == "GitHub token" else pattern, exempt)
            for name, pattern, exempt in module.PATTERNS
        ),
    )
    assert "GitHub token" in module.self_test()
    assert module.main([]) == 2
    assert "did not run" in capsys.readouterr().err


def _hooked_repo(tmp_path: Path) -> Path:
    """A throwaway repo with both checkers and the hook, enabled as the README says."""
    repo = tmp_path / "r"
    (repo / "scripts" / "hooks").mkdir(parents=True)
    shutil.copy2(CHECKER, repo / "scripts" / CHECKER.name)
    shutil.copy2(DATA_CHECKER, repo / "scripts" / DATA_CHECKER.name)
    shutil.copy2(HOOK, repo / "scripts" / "hooks" / "pre-commit")
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "core.hooksPath", "scripts/hooks")
    return repo


def _commit(repo: Path) -> subprocess.CompletedProcess[str]:
    # The hook runs `python3` from PATH: make that this interpreter, never
    # whichever other Python is installed.
    shim = repo.parent / "bin" / "python3"
    shim.parent.mkdir(exist_ok=True)
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    shim.chmod(0o755)
    env = _env()
    env["PATH"] = f"{shim.parent}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["git", "commit", "-q", "-m", "x"], cwd=repo, env=env, capture_output=True, text=True
    )


def test_the_hook_runs_the_data_check_then_the_secret_check(tmp_path: Path) -> None:
    repo = _hooked_repo(tmp_path)
    token = FAKES["Hugging Face token"]()

    (repo / "notes.md").write_text(f"see {token}\n")
    _git(repo, "add", "notes.md")
    refused = _commit(repo)
    printed_token = token in refused.stdout + refused.stderr
    assert refused.returncode != 0
    assert "  notes.md:1: Hugging Face token" in refused.stderr.splitlines()
    assert not printed_token

    # A file that fails both checks stops at the first: data comes first.
    _git(repo, "rm", "-q", "--cached", "notes.md")
    (repo / "rows.jsonl").write_text(f'{{"t": "{token}"}}\n')
    _git(repo, "add", "-f", "rows.jsonl")
    both = _commit(repo)
    assert both.returncode != 0
    assert "Refusing to commit data files" in both.stderr
    assert "Refusing to commit secrets" not in both.stderr

    _git(repo, "rm", "-q", "--cached", "rows.jsonl")
    (repo / "ok.py").write_text("x = 1\n")
    _git(repo, "add", "ok.py")
    clean = _commit(repo)
    assert clean.returncode == 0, clean.stderr


def test_the_repo_itself_is_clean() -> None:
    """Whole files are scanned, so any existing hit would block the next edit of
    its file. There is none, which is why ALLOWLIST is empty."""
    result = subprocess.run(
        [sys.executable, str(CHECKER), "--all"], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


def test_the_repo_ignores_env_files() -> None:
    for name in (".env", ".env,", ".env.local"):
        ignored = subprocess.run(["git", "check-ignore", "-q", name], cwd=ROOT)
        assert ignored.returncode == 0, name


def test_the_hook_runs_both_checkers_data_first() -> None:
    assert os.stat(HOOK).st_mode & stat.S_IXUSR
    text = HOOK.read_text()
    assert text.index("check_no_data.py") < text.index("check_no_secrets.py")
