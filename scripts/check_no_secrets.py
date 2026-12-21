#!/usr/bin/env python3
"""Pre-commit guard: refuse secrets and private addresses.

Runs after ``scripts/check_no_data.py`` (see ``scripts/hooks/pre-commit``).
Like it, this reads what is STAGED (the index blob, not the working tree),
whole files and docs included, and refuses the commit when a staged file:

- is named like an env file (``.env``, ``.env.local``, ``.env,``, ``prod.env``,
  in any path part): refused by name, whatever it holds, because
  ``git add -f`` skips .gitignore;
- holds a credential: an OpenRouter, Anthropic or other ``sk-`` key; a GitHub,
  Hugging Face, AWS, Google, xAI, Slack or Telegram token; private key
  material; a user's SSH key path; a long opaque value assigned to a
  credential name;
- holds a ``100.x.x.x`` address (the range Tailscale hands out).

A hit prints the file, the line number and the pattern's name. Never the
line: a terminal, and whatever captures it, is no place for a key either.

Placeholders (``test``, ``fake``, ``your-key`` ...) are exempt for credential
shapes only, and judged on the matched token, not the whole line, so a real
key never hides behind a word elsewhere on its line. Addresses and env-file
names have no exemption.

Fails closed. Before scanning, every pattern must flag its control and a
placeholder must pass (the self-test). A self-test failure or any git error
exits 2 and says the scan did not run; it never reads as clean. Renamed files
are scanned: the staged list keeps every status except deletions.

Modeled on the secret scan in Prometheus's ``.githooks/pre-commit``. Stdlib
only and Python 3.9+, because the hook runs whatever ``python3`` is on PATH.
``--all`` scans every file in the index instead of the staged changes.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import PurePosixPath

# (name, pattern, placeholders exempt?). No pattern matches its own source
# text: this file is scanned like any other.
PATTERNS: tuple[tuple[str, re.Pattern[str], bool], ...] = (
    ("OpenRouter API key", re.compile(r"sk-or-[A-Za-z0-9_-]{20,}"), True),
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"), True),
    ("sk- API key", re.compile(r"sk-(?!or-|ant-)[A-Za-z0-9_-]{32,}"), True),
    # Not exempt: "test" is part of these keys' own prefix.
    ("sk_live/sk_test key", re.compile(r"sk[-_](?:live|test)[_A-Za-z0-9]+"), False),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"), True),
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{30,}"), True),
    ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}"), True),
    ("Google API key", re.compile(r"AIza[A-Za-z0-9_-]{30,}"), True),
    ("xAI API key", re.compile(r"xai-[A-Za-z0-9]{20,}"), True),
    ("Slack token", re.compile(r"xox[baprs]-[A-Za-z0-9-]{20,}"), True),
    ("o1_ plan key", re.compile(r"o1_[A-Za-z0-9_-]{20,}"), True),
    (
        "Alibaba workspace endpoint",
        re.compile(r"ws-[a-z0-9]{12,}\.[a-z0-9-]+\.maas\.aliyuncs\.com"),
        True,
    ),
    (
        "secret assigned to a credential name",
        re.compile(
            r"(?:api[_-]?key|api[_-]?token|auth[_-]?token|access[_-]?token|bearer|secret"
            r"|password|passwd)[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9+/=_-]{32,}",
            re.IGNORECASE,
        ),
        True,
    ),
    ("Telegram bot token", re.compile(r"[0-9]{8,}:[A-Za-z0-9_-]{30,}"), False),
    (
        "private key material",
        re.compile(r"BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED )?PRIVATE KEY|PRIVATE KEY-{5}"),
        False,
    ),
    ("user SSH key path", re.compile(r"/(?:home|Users)/[^/\s]+/\.ssh/id_"), False),
    (
        "100.x.x.x address",
        re.compile(r"(?<![0-9])100\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}(?![0-9])"),
        False,
    ),
)

# Obvious non-secrets: fixtures and doc placeholders. Exempt for credential
# shapes only, checked on the matched token. Prometheus's list, except eight
# zeros where it has four: a random 64-hex key holds "0000" about once in a
# thousand keys, and that one would pass.
PLACEHOLDER = re.compile(
    r"test|fake|example|dummy|placeholder|sample|redacted|never|your[-_]?(?:key|token)"
    r"|xxxx|0{8}",
    re.IGNORECASE,
)

# Known-safe strings that look like a hit: one regex each, with a comment
# saying why. They are masked out of the line and the patterns run again, so a
# real secret on the same line still blocks. Empty: the tree has no false hits.
ALLOWLIST: tuple[re.Pattern[str], ...] = ()

# .env, .env.local, .env, (a typo that happened), .envrc, prod.env ...
ENV_NAME = re.compile(r"^\.env|\.env$", re.IGNORECASE)


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def _paths(out: bytes) -> list[str]:
    return [p for p in out.decode("utf-8", "surrogateescape").split("\0") if p]


def staged_paths() -> list[str]:
    # d = every status except deletions, so renamed and copied files are scanned.
    return _paths(_git("diff", "--cached", "--name-only", "--diff-filter=d", "-z"))


def indexed_paths() -> list[str]:
    return _paths(_git("ls-files", "--cached", "-z"))


def env_named(path: str) -> bool:
    return any(ENV_NAME.search(part) for part in PurePosixPath(path).parts)


def hits(text: str) -> Iterator[tuple[int, str]]:
    """(line number, pattern name) per flagged line and pattern. Never the text."""
    for lineno, line in enumerate(text.split("\n"), 1):
        masked = line
        for allowed in ALLOWLIST:
            masked = allowed.sub("", masked)
        for name, pattern, exempt in PATTERNS:
            for match in pattern.finditer(masked):
                if not (exempt and PLACEHOLDER.search(match.group(0))):
                    yield lineno, name
                    break


def _controls() -> dict[str, str]:
    """A string each pattern must flag. Built from parts, so this file holds
    nothing its own scan would flag."""
    tail = "Q7bZ2wJ9gB4qW6jZ8iG3bQ5wJ1gZ7bQ9w"  # spells no placeholder word
    return {
        "OpenRouter API key": "sk-or-v1-" + "3b9f" * 16,
        "Anthropic API key": "sk-ant-api03-" + tail,
        "sk- API key": "sk-proj-" + tail,
        "sk_live/sk_test key": "sk_" + "live_" + tail,
        "GitHub token": "ghp_" + tail,
        "Hugging Face token": "hf_" + tail,
        "AWS access key": "AKIA" + "Q7BZ2WJ9GB4QW6JZ",
        "Google API key": "AIza" + tail,
        "xAI API key": "xai-" + tail,
        "Slack token": "xoxb-" + tail,
        "o1_ plan key": "o1_" + tail,
        "Alibaba workspace endpoint": "ws-" + "q7bz2wj9gb4q" + ".cn-beijing.maas.aliyuncs.com",
        "secret assigned to a credential name": "api_key" + ' = "' + tail + '"',
        "Telegram bot token": "123456789" + ":" + tail,
        "private key material": "-----BEGIN " + "OPENSSH PRIVATE KEY" + "-----",
        "user SSH key path": "/Users/" + "someone/.ssh/id_ed25519",
        "100.x.x.x address": "100." + "101.102.103",
    }


def self_test() -> str | None:
    """None when the scanner works; otherwise what failed. Runs before every scan."""
    controls = _controls()
    for name, _pattern, _exempt in PATTERNS:
        if (1, name) not in set(hits(controls.get(name, ""))):
            return f"{name!r} did not flag its control"
    if any(hits("x = 1  # an ordinary line")):
        return "an ordinary line was flagged"
    if any(hits("sk-or-v1-" + "your-key-here-" + "q" * 12)):
        return "a placeholder was not exempt"
    if not any(hits("example: " + controls["100.x.x.x address"])):
        return "a placeholder word exempted an address"
    return None


def _did_not_run(why: str) -> int:
    print(
        f"Secret scan did not run: {why}. Refusing the commit, because nothing is "
        "known about what it would add.",
        file=sys.stderr,
    )
    return 2


def main(argv: list[str]) -> int:
    failure = self_test()
    if failure is not None:
        return _did_not_run(f"self-test failed, {failure}")
    refused = []
    try:
        for path in indexed_paths() if "--all" in argv else staged_paths():
            if env_named(path):
                refused.append(f"  {path}: named like an env file")
                continue
            text = _git("cat-file", "blob", f":{path}").decode("latin-1")
            refused.extend(f"  {path}:{lineno}: {name}" for lineno, name in hits(text))
    except (OSError, subprocess.CalledProcessError) as exc:
        return _did_not_run(f"{type(exc).__name__}: {exc}")
    if refused:
        print("Refusing to commit secrets or private addresses:", file=sys.stderr)
        print("\n".join(refused), file=sys.stderr)
        print(
            "Take these out of the staged files: keys live in the gitignored .env, "
            "hosts go by their SSH alias. If a hit is not a secret, add a narrow "
            "ALLOWLIST entry to scripts/check_no_secrets.py saying why. Never bypass this check.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
