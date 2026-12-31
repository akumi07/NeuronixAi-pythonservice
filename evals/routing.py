"""Measures how often the right agent is chosen.

python -m evals.routing            keyword routing, free
python -m evals.routing --model    the real router model; needs OPENAI_API_KEY and costs well under one cent
"""

import asyncio
import json
import sys
from pathlib import Path

from app.config import get_settings
from app.llm import AiUnavailable, OpenAiModels
from app.routing import Route, ask_model, keyword_route

CASES = [
    json.loads(line)
    for line in Path(__file__).with_name("routing.jsonl").read_text(encoding="utf-8").splitlines()
]


def is_right(case: dict, route: Route) -> bool:
    if "team" in case:
        return [agent.value for agent in route.team] == case["team"]
    return route.agent.value in case["agents"] and not route.team


def expected(case: dict) -> str:
    return "+".join(case["team"]) if "team" in case else "/".join(case["agents"])


def chosen(route: Route) -> str:
    return "+".join(agent.value for agent in route.team) or route.agent.value


def evaluate_keywords() -> list[tuple[dict, Route]]:
    return [(case, keyword_route(case["message"], case["documents"])) for case in CASES]


async def evaluate_model() -> list[tuple[dict, Route]]:
    models = OpenAiModels(get_settings())
    return [(case, await ask_model(models, case["message"], case["documents"], [])) for case in CASES]


def main() -> None:
    try:
        results = asyncio.run(evaluate_model()) if "--model" in sys.argv else evaluate_keywords()
    except AiUnavailable as error:
        sys.exit(f"The router model failed: {error}")
    wrong = [(case, route) for case, route in results if not is_right(case, route)]
    for case, route in wrong:
        print(f"WRONG  {chosen(route):<16} expected {expected(case):<16} {case['message'][:90]}")
    print(f"{len(results) - len(wrong)} of {len(results)} right")


if __name__ == "__main__":
    main()
