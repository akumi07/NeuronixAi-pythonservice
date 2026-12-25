import pytest

from app.contracts import AgentName
from app.routing import Route, keyword_route
from evals.routing import CASES, evaluate_keywords, is_right


def test_the_model_decides(ask, models):
    models.parsed[Route] = Route(agent=AgentName.CODING, reason="You asked for code.")
    name, data = ask("Reverse a list")[0]

    assert (name, data) == ("route", {"agent": "coding", "routeReason": "You asked for code."})


def test_keywords_decide_when_the_model_fails(ask):
    assert ask("Write a Python script")[0][1]["agent"] == "coding"


def test_a_burger_recipe_goes_to_general():
    assert keyword_route("McAloo Tikki burger recipe", False).agent == AgentName.GENERAL


@pytest.mark.parametrize("agent", list(AgentName))
def test_every_agent_has_cases(agent):
    assert sum(agent.value in case["agents"] for case in CASES) >= 7


def test_keyword_routing_stays_good_enough():
    results = evaluate_keywords()
    assert sum(is_right(case, route) for case, route in results) / len(results) >= 0.75
