import pytest

from app.contracts import AgentName
from app.routing import RouterAnswer, decide, has_inline_text, keyword_route
from evals.routing import CASES, evaluate_keywords, is_right
from tests.conftest import routed

NOTES = "The team met on Monday to review the release. Payments are finished and search is two weeks late."


def test_the_model_decides(ask, models):
    models.parsed[RouterAnswer] = routed("coding", reason="You asked for code.")
    name, data = ask("Reverse a list")[0]

    assert (name, data) == ("route", {"agent": "coding", "routeReason": "You asked for code.", "team": []})


def test_keywords_decide_when_the_model_fails(ask):
    assert ask("Write a Python script")[0][1]["agent"] == "coding"


def test_a_burger_recipe_goes_to_general():
    assert keyword_route("McAloo Tikki burger recipe", False).agent == AgentName.GENERAL


@pytest.mark.parametrize(
    "message",
    [
        f'Summarise this document: "{NOTES}"',
        f"Summarise the following: {NOTES}",
        f"Summarise this file\n\n{NOTES}",
        f"What does this document say?\n```\n{NOTES}\n```",
    ],
)
def test_text_inside_the_message_needs_no_documents(message):
    """Seen on the live site: the router sent quoted text to the knowledge agent, which asked for a document."""
    assert has_inline_text(message)
    wrong = routed("knowledge", needs_documents=True)
    assert decide(wrong, message, has_documents=False).agent == AgentName.GENERAL
    assert keyword_route(message, False).agent == AgentName.GENERAL


def test_a_question_about_files_without_files_is_explained(ask, models):
    models.parsed[RouterAnswer] = routed("knowledge", needs_documents=True)
    done = ask("What does my contract say about notice?")[-1][1]

    assert done["agent"] == "knowledge"
    assert "No documents are attached" in done["answer"]


@pytest.mark.parametrize(
    ("suggested", "documents", "team"),
    [
        (("coding", "planning"), False, ["planning", "coding"]),  # always in the order that works
        (("coding", "knowledge"), True, ["knowledge", "planning", "coding"]),
        (("knowledge", "planning", "coding"), False, ["planning", "coding"]),  # nothing to read
        (("general", "research", "planning"), False, ["research", "planning"]),
        (("general", "coding"), False, []),
        (("planning", "planning"), False, []),
        ((), False, []),
    ],
)
def test_the_code_decides_which_teams_are_possible(suggested, documents, team):
    route = decide(routed(*suggested), "Do it", documents)
    assert [agent.value for agent in route.team] == team
    assert route.agent == (AgentName(team[-1]) if team else route.agent)


def test_an_unsure_router_says_so():
    route = decide(routed("coding", reason="It looks like code.", sure=False), "table", False)
    assert (
        route.reason == "It looks like code. If this isn't what you meant, you can choose an agent yourself."
    )


@pytest.mark.parametrize("agent", list(AgentName))
def test_every_agent_has_cases(agent):
    expected = [case["expect"] for case in CASES]
    assert sum(agent.value in e.get("agents", e.get("team")) for e in expected) >= 7


def test_keyword_routing_stays_good_enough():
    results = evaluate_keywords()
    assert sum(is_right(case, route) for case, route in results) / len(results) >= 0.88  # measured: 53 of 59
