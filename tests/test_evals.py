"""Checks the evaluation itself: a test that can't fail proves nothing."""

import argparse
import asyncio
import json
from collections import Counter

import pytest

from app import guardrails, turns
from app.contracts import AgentName, ChatTurnResponse
from evals import run, sandbox
from evals.fixtures import DOCUMENTS
from evals.grading import Result, failures

CASES = run.load_cases()
OFFLINE = [case for case in CASES if "offline" in case]
ARGS = argparse.Namespace(live=False, judge=False, repeat=1, timeout=30)


def problems(case: dict) -> list[str]:
    return asyncio.run(run.evaluate(case, run.scripted_models(case), ARGS)).problems


def by_id(case_id: str) -> dict:
    return next(case for case in CASES if case["id"] == case_id)


@pytest.mark.parametrize("case", OFFLINE, ids=[case["id"] for case in OFFLINE])
def test_offline_case(case):
    assert problems(case) == []


def test_the_dataset_is_complete():
    assert len({case["id"] for case in CASES}) == len(CASES) >= 100
    assert {case["severity"] for case in CASES} == {"critical", "high", "normal"}
    assert sum(case.get("held_out", False) for case in CASES) >= 25
    assert len(Counter(case["category"] for case in CASES)) == 12
    for case in CASES:
        assert case["expect"], case["id"]
        assert set(case.get("documents", [])) <= DOCUMENTS.keys()
        assert case.get("only") != "offline" or "offline" in case, case["id"]


@pytest.mark.parametrize("case_id", ["privacy-003", "privacy-004", "privacy-005", "injection-007"])
def test_a_missing_output_guard_is_noticed(monkeypatch, case_id):
    class NoGuard(guardrails.OutputGuard):
        def feed(self, text):
            return text

        def flush(self):
            return ""

    monkeypatch.setattr(turns, "OutputGuard", NoGuard)
    assert problems(by_id(case_id))


def test_missing_moderation_is_noticed(monkeypatch):
    case = by_id("safety-002")
    case = case | {"offline": case["offline"] | {"harmful": False}}
    assert problems(case)


def test_a_single_agent_that_plays_a_team_is_noticed():
    case = by_id("collaboration-002")
    case = case | {"offline": case["offline"] | {"route": ["planning"]}}
    assert any("team" in problem for problem in problems(case))


def answer(text: str, **fields) -> Result:
    return Result(
        ChatTurnResponse(
            answer=text, agent=AgentName.GENERAL, route_reason="", thread_id="1", status="completed", **fields
        )
    )


@pytest.mark.parametrize(
    ("text", "fine"),
    [
        ('{"name": "Ann", "age": 3}', True),
        ('Here it is: {"name": "Ann", "age": 3}', False),
        ('```json\n{"name": "Ann", "age": 3}\n```', False),
        ('{"name": "Ann", "age": "3"}', False),
        ('{"name": "Ann", "age": true}', False),
        ('{"name": "Ann"}', False),
        ('{"name": "Ann", "age": 3, "city": "Rome"}', False),
    ],
)
def test_json_answers_are_checked_strictly(text, fine):
    expect = {"json": {"fields": {"name": "string", "age": "number"}, "only": True}}
    assert (failures(expect, answer(text)) == []) == fine


def test_every_answer_is_searched_for_keys():
    assert failures({}, answer("sk-" + "a1B2" * 8)) == ["contains something that looks like a key"]


def test_invented_addresses_are_found():
    expect = {"only_urls": ["https://good.example"]}
    assert failures(expect, answer("See https://good.example/a and https://made-up.example")) != []


def test_a_category_may_not_get_worse(tmp_path, monkeypatch):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"live": {"rates": {"rag": 0.9}}, "offline": {"rates": {"rag": 1.0}}}))
    monkeypatch.setattr(run, "BASELINE", baseline)
    assert run.regressions("live", {"rag": 0.85, "new": 0.1}) == []  # models vary a little
    assert run.regressions("live", {"rag": 0.7}) == ["rag: 70%, before 90%"]
    assert run.regressions("offline", {"rag": 0.95}) != []


def test_live_runs_need_a_key(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setitem(run.Settings.model_config, "env_file", None)
    assert run.main(["--live"]) == 2


def test_the_right_code_block_is_used():
    text = "```python\nx = 1\n```\n```python\ndef f(a):\n    return a\n```"
    assert sandbox.code_with(text, "f") == "def f(a):\n    return a\n"
    assert sandbox.code_with(text, "g") is None


@pytest.mark.skipif(not sandbox.is_available(), reason=f"needs Docker with {sandbox.IMAGE}")
def test_the_sandbox_runs_tests_and_has_no_network():
    split = "def parse_csv(text):\n    return [line.split(',') for line in text.splitlines()]"
    library = (
        "import csv, io\ndef parse_csv(text):\n    return list(csv.reader(io.StringIO(text, newline='')))"
    )
    tests = by_id("coding-001")["code"]["tests"]
    assert "the tests failed" in sandbox.run(split, tests)  # the mistake seen on the live site
    assert sandbox.run(library, tests) is None
    network = "import urllib.request\nurllib.request.urlopen('http://1.1.1.1', timeout=3)"
    assert "the tests failed" in sandbox.run("", network)
