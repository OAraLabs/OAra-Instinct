"""The deterministic rules backend."""

from __future__ import annotations

import pytest

from instinct._name import PACKAGE
from instinct.rules import DescriptionOverlap, NamedOption, RulesBackend
from instinct.types import ABSTAIN, DecisionPoint, DecisionRequest, Option

OPTIONS = (
    Option("bash", "Run a shell command in the workspace"),
    Option("read_file", "Read the contents of a file from disk"),
    Option("web_search", "Search the web for current information"),
)


def _request(goal: str, options: tuple[Option, ...] = OPTIONS) -> DecisionRequest:
    return DecisionRequest(
        point=DecisionPoint.TOOL_CHOICE, table_id="t", options=options, goal=goal
    )


@pytest.mark.parametrize(
    ("goal", "expected"),
    [
        ("run it in bash please", "bash"),
        ("use READ_FILE on the config", "read_file"),
        ("read file config.yaml", "read_file"),  # the id with underscores as spaces
    ],
)
def test_named_option_picks_the_one_option_the_goal_names(goal: str, expected: str) -> None:
    answer = NamedOption().apply(_request(goal))
    assert answer is not None
    assert answer.choice == expected
    assert answer.reason == "rules.named"


@pytest.mark.parametrize(
    "goal",
    [
        "nothing relevant here",
        "bash or web search, you decide",  # two options named: ambiguous
    ],
)
def test_named_option_passes_unless_exactly_one_is_named(goal: str) -> None:
    assert NamedOption().apply(_request(goal)) is None


def test_named_option_matches_the_name_inside_a_tool_choice_id() -> None:
    # hooks/1.0 tool_choice options are tool:<name>; a person says the name.
    options = (Option("tool:bash", "Run"), Option("tool:read_file", "Read"))
    answer = NamedOption().apply(_request("read file config.yaml", options))
    assert answer is not None
    assert answer.choice == "tool:read_file"


def test_named_option_does_not_match_inside_a_word() -> None:
    assert NamedOption().apply(_request("I felt bashful")) is None


def test_overlap_is_prometheus_rulechooser_scoring() -> None:
    # Goal words longer than two characters, counted once each against the
    # description; confidence = min(1, score / 10). computer/chooser.py.
    answer = DescriptionOverlap().apply(_request("search the web for flights"))
    assert answer is not None
    assert answer.choice == "web_search"
    # 'search', 'the', 'web', 'for' overlap (4); 'flights' does not.
    assert answer.confidence == pytest.approx(0.4)
    assert answer.reason == "rules.overlap"


def test_overlap_preferences_dominate_in_order() -> None:
    rule = DescriptionOverlap(prefer=("shell",))
    answer = rule.apply(_request("search the web for the contents"))
    assert answer is not None
    assert answer.choice == "bash"


def test_overlap_passes_when_nothing_matches() -> None:
    assert DescriptionOverlap().apply(_request("zzz qqq")) is None


def test_overlap_ties_go_to_the_first_option_in_table_order() -> None:
    options = (Option("a", "alpha thing"), Option("b", "alpha thing"))
    answer = DescriptionOverlap().apply(_request("alpha", options))
    assert answer is not None
    assert answer.choice == "a"


def test_backend_first_answering_rule_wins_else_abstains() -> None:
    backend = RulesBackend([NamedOption(), DescriptionOverlap()])
    assert backend.answer(_request("run bash")).reason == "rules.named"
    assert backend.answer(_request("search the web")).reason == "rules.overlap"
    abstain = backend.answer(_request("zzz"))
    assert abstain.choice == ABSTAIN
    assert abstain.reason == "rules.no_match"


def test_backend_abstains_on_an_empty_table() -> None:
    answer = RulesBackend([NamedOption()]).answer(_request("run bash", options=()))
    assert answer.choice == ABSTAIN
    assert answer.reason == "rules.empty_table"


def test_backend_name_derives_from_the_package_and_version_tracks_the_rules() -> None:
    a = RulesBackend([NamedOption()])
    b = RulesBackend([NamedOption(), DescriptionOverlap()])
    c = RulesBackend([NamedOption(), DescriptionOverlap(prefer=("shell",))])
    assert a.model.name == f"{PACKAGE}.rules"
    assert len({a.model.version, b.model.version, c.model.version}) == 3
    assert RulesBackend([NamedOption()]).model == a.model  # deterministic
