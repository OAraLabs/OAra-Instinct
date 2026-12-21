"""The default filter for rows that may leave the machine. Synthetic text only."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from instinct._name import PACKAGE
from instinct.privacy import (
    DEFAULT_TERMS_PATH,
    TERMS_ENV,
    PrivacyTermsInvalid,
    PrivacyTermsMissing,
    filter_rows,
    load_site_terms,
    resolve_terms_path,
    screen,
)


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Patel accepted, send the paperwork",
        "update the tracker for the hiring manager before noon",
        "base salary $350,000 plus a sign-on bonus",
        "offer is $325k base with equity incentives",
        "send the offer letter to the final candidate",
        "client wants the shortlist by Friday",
        "reach her at jane@company.example regarding the client offer",
        "she earned a Ph.D. in distributed systems in June",
        "interview the candidate for the client team opening",
        "confirm the signing bonus and annual compensation range",
    ],
)
def test_sensitive_rows_are_dropped(text: str) -> None:
    result = screen(text)
    assert not result.keep
    assert result.reasons  # codes only, never the text


def test_extra_terms_file_drops_matching_row(tmp_path: Path) -> None:
    terms = tmp_path / "privacy_terms.txt"
    terms.write_text(
        "# Site-specific terms\n"
        "[strong]\n"
        "project-falcon\n"
        "re:\\bsecret[- ]codename\\b\n"
        "[weak]\n"
        "acmecorp\n",
        encoding="utf-8",
    )
    dropped_plain = screen("ship the project-falcon deck today", terms_path=terms)
    assert not dropped_plain.keep
    assert "sensitive_term" in dropped_plain.reasons

    dropped_regex = screen("review the secret-codename roadmap", terms_path=terms)
    assert not dropped_regex.keep
    assert "sensitive_term" in dropped_regex.reasons

    dropped_weak = screen("acmecorp client follow-up", terms_path=terms)
    assert not dropped_weak.keep
    assert "sensitive_context" in dropped_weak.reasons

    kept_single_weak = screen("check the acmecorp lint config", terms_path=terms)
    assert kept_single_weak.keep

    kept_unrelated = screen("fix the failing test in README.md", terms_path=terms)
    assert kept_unrelated.keep


def test_terms_path_resolves_from_env_or_repo_root_not_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert f"{PACKAGE.upper()}_PRIVACY_TERMS" == TERMS_ENV
    monkeypatch.delenv(TERMS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    # Default path stays anchored to repo root even when CWD changes.
    assert resolve_terms_path() == DEFAULT_TERMS_PATH
    assert resolve_terms_path().is_absolute()

    custom = tmp_path / "custom_terms.txt"
    monkeypatch.setenv(TERMS_ENV, str(custom))
    assert resolve_terms_path() == custom


def test_require_terms_fails_closed_when_missing_and_records_sha256_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing_terms.txt"
    monkeypatch.setenv(TERMS_ENV, str(missing))

    with pytest.raises(PrivacyTermsMissing, match=TERMS_ENV):
        screen("ordinary dev task", require_terms=True)

    with pytest.raises(PrivacyTermsMissing, match=TERMS_ENV):
        filter_rows([{"id": "1", "split": "test", "goal": "ordinary dev task"}], require_terms=True)

    # Local-only (require_terms=False) still runs cleanly without the file.
    kept, stats = filter_rows(
        [{"id": "1", "split": "test", "goal": "ordinary dev task"}],
        require_terms=False,
    )
    assert len(kept) == 1
    assert stats["site_terms_loaded"] is False
    assert stats["site_terms_sha256"] is None

    # Once present, site terms load via env var and record sha256 (never contents).
    terms = tmp_path / "site_terms.txt"
    raw = "[strong]\nproject-orchid\n"
    terms.write_text(raw, encoding="utf-8")
    expected_sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    monkeypatch.setenv(TERMS_ENV, str(terms))

    kept2, stats2 = filter_rows(
        [
            {"id": "1", "split": "test", "goal": "ordinary dev task"},
            {"id": "2", "split": "test", "goal": "ship project-orchid now"},
        ],
        require_terms=True,
    )
    assert [r["id"] for r in kept2] == ["1"]
    assert stats2["dropped"] == {"test": 1}
    assert stats2["site_terms_loaded"] is True
    assert stats2["site_terms_sha256"] == expected_sha
    assert "project-orchid" not in str(stats2)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "email me at alice@example.com when the build is green",
            "email me at [email] when the build is green",
        ),
        ("call 555-123-4567 when the deploy is done", "call [phone] when the deploy is done"),
        ("text +1 (555) 123-4567 if it fails", "text [phone] if it fails"),
    ],
)
def test_emails_and_phones_are_redacted_in_rows_that_stay(text: str, expected: str) -> None:
    result = screen(text)
    assert result.keep
    assert result.text == expected


@pytest.mark.parametrize(
    "text",
    [
        "fix the failing test in README.md",
        "resume the paused coding run",
        "the API client returns 500 on /health",
        "score each candidate in the computer-use table",
        "Jev costs $0.042 per million tokens",
        "bump the version to 0.9.4 and tag it",
    ],
)
def test_ordinary_dev_rows_pass_untouched(text: str) -> None:
    result = screen(text)
    assert result.keep
    assert result.text == text
    assert not result.reasons


def test_blank_env_falls_back_and_directory_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(TERMS_ENV, "   ")
    assert resolve_terms_path() == DEFAULT_TERMS_PATH

    # String path input works via Path(...).expanduser().
    sample = tmp_path / "str_terms.txt"
    sample.write_text("[strong]\nproject-maple\n", encoding="utf-8")
    assert resolve_terms_path(str(sample)) == sample

    # Directory instead of a file fails closed when required, and returns empty when optional.
    monkeypatch.setenv(TERMS_ENV, str(tmp_path))
    with pytest.raises(PrivacyTermsMissing):
        load_site_terms(required=True)
    assert load_site_terms(required=False).loaded is False


def test_malformed_empty_and_invalid_terms_files_fail_closed_without_leaking_contents(
    tmp_path: Path,
) -> None:
    # 1. Empty or comments-only file fails closed when required and reports loaded=False.
    empty = tmp_path / "empty.txt"
    empty.write_text("# comment only\n\n", encoding="utf-8")
    optional = load_site_terms(empty, required=False)
    assert optional.loaded is False
    with pytest.raises(PrivacyTermsInvalid, match="no patterns"):
        load_site_terms(empty, required=True)

    # 2. Unrecognized section header raises content-free PrivacyTermsInvalid.
    bad_hdr = tmp_path / "bad_header.txt"
    bad_hdr.write_text("[strnog]\nproject-maple\n", encoding="utf-8")
    with pytest.raises(PrivacyTermsInvalid) as exc_hdr:
        load_site_terms(bad_hdr, required=True)
    assert "strnog" not in str(exc_hdr.value)
    assert "project-maple" not in str(exc_hdr.value)

    # 3. Malformed regex raises content-free PrivacyTermsInvalid (no re.error.pattern leak).
    bad_re = tmp_path / "bad_regex.txt"
    bad_re.write_text("[strong]\nproject-maple\nre:[unclosed\n", encoding="utf-8")
    with pytest.raises(PrivacyTermsInvalid) as exc_re:
        load_site_terms(bad_re, required=True)
    assert "project-maple" not in str(exc_re.value)
    assert "unclosed" not in str(exc_re.value)
    assert exc_re.value.__cause__ is None

    # 4. Invalid UTF-8 raises content-free PrivacyTermsInvalid (no UnicodeDecodeError.object leak).
    bad_utf8 = tmp_path / "bad_utf8.txt"
    bad_utf8.write_bytes(b"[strong]\nproject-maple\n\xff\xfe\n")
    with pytest.raises(PrivacyTermsInvalid) as exc_utf8:
        load_site_terms(bad_utf8, required=True)
    assert "project-maple" not in str(exc_utf8.value)
    assert exc_utf8.value.__cause__ is None
