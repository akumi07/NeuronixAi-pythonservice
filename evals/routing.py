"""Measures the keyword routing, which is used when the router model does not answer: python -m evals.routing

The router model is measured with: python -m evals.run --live --category routing
"""

import json
from pathlib import Path

from app.routing import Route, keyword_route

CASES = [
    json.loads(line)
    for line in (Path(__file__).parent / "cases" / "routing.jsonl").read_text(encoding="utf-8").splitlines()
]


def is_right(case: dict, route: Route) -> bool:
    expect = case["expect"]
    if "team" in expect:
        return [agent.value for agent in route.team] == expect["team"]
    return route.agent.value in expect["agents"] and not route.team


def evaluate_keywords() -> list[tuple[dict, Route]]:
    return [(case, keyword_route(case["input"], bool(case.get("documents")))) for case in CASES]


def main() -> None:
    results = evaluate_keywords()
    wrong = [(case, route) for case, route in results if not is_right(case, route)]
    for case, route in wrong:
        chosen = "+".join(agent.value for agent in route.team) or route.agent.value
        expected = "+".join(case["expect"].get("team", [])) or "/".join(case["expect"].get("agents", []))
        print(f"WRONG  {chosen:<16} expected {expected:<28} {case['input'][:80]}")
    print(f"{len(results) - len(wrong)} of {len(results)} right")


if __name__ == "__main__":
    main()
