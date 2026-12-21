"""The default filter for rows that may leave the machine. Synthetic text only."""

from __future__ import annotations

from pathlib import Path

import pytest

from instinct.privacy import screen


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
