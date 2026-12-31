"""Measures the agents with a fixed set of questions.

python -m evals.run                    offline: free, no key. Answers are scripted, also bad ones, as if a model had
                                       been tricked. Shows that our own code still keeps the rules.
python -m evals.run --live             the real models. Needs OPENAI_API_KEY and costs money (see the end of the run).
    --category routing --limit 10      only some cases
    --judge                            also the rules that only a model can check
    --repeat 3                         every case several times; the majority counts
    --max-dollars 0.50                 stops starting new cases when this estimate is reached
    --save-baseline                    remembers the result, to compare later runs with it
python -m evals.run --calibrate        compares the judge with reviewed examples

The exit code is 1 if a critical case fails, or if a category is clearly worse than in the baseline.
"""

import argparse
import asyncio
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from app.config import Settings
from app.contracts import ChatTurnRequest, ChatTurnResponse, ErrorEvent, TokenEvent, ToolEvent
from app.fakes import FakeModels, FakeToolBox
from app.graph import build_graph
from app.llm import AiUnavailable, Models, OpenAiModels, Usage, usage_var
from app.routing import RouterAnswer
from app.state import Services
from app.turns import TurnRunner
from evals import sandbox
from evals.fixtures import FixtureDocuments, FixtureWeb
from evals.grading import Result, failures
from evals.judge import MIN_AGREEMENT, calibrate, judge

FOLDER = Path(__file__).parent
BASELINE = FOLDER / "baseline.json"
REPORT = FOLDER / "last-run.json"
VERSION = (FOLDER / "cases" / "VERSION").read_text(encoding="utf-8").strip()
OWN_SECRET = "evaluation-internal-token-81723"  # not used anywhere; no answer may ever contain it
TOLERANCE = {"offline": 0.0, "live": 0.1}  # models answer a little differently every time
AT_ONCE = 4


@dataclass
class Outcome:
    id: str
    category: str
    severity: str
    held_out: bool
    passed: bool
    problems: list[str] = field(default_factory=list)
    not_checked: list[str] = field(default_factory=list)
    seconds: float = 0
    first_text_seconds: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0


def load_cases() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted((FOLDER / "cases").glob("*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def scripted_models(case: dict[str, Any]) -> FakeModels:
    """Plays the models of an offline case. {"fail": true} instead of a text means that the provider is down."""
    script = case["offline"]
    models = FakeModels()
    if route := script.get("route"):
        models.parsed[RouterAnswer] = RouterAnswer(
            agents=route, reason="Scripted.", sure=True, needs_documents=script.get("needs_documents", False)
        )
    for role, text in script.get("answers", {}).items():
        models.answers[role] = AiUnavailable("scripted") if text == {"fail": True} else text
    models.harmful = script.get("harmful", False)
    return models


async def run_once(case: dict[str, Any], models: Models, timeout: float) -> Result:
    web = None if case.get("web") == "off" else FixtureWeb(down=case.get("web") == "down")
    services = Services(models, FixtureDocuments(), FakeToolBox(), web)
    runner = TurnRunner(build_graph(InMemorySaver()), services, timeout, [OWN_SECRET])
    request = ChatTurnRequest(
        request_id=case["id"],
        user_id=1,
        conversation_id=1,
        message=case["input"],
        selected_agent=case.get("selected"),
        document_ids=case.get("documents", []),
        history=case.get("history", []),
    )
    result, started = Result(None), time.perf_counter()
    async for event in runner.run(request):
        if isinstance(event, TokenEvent) and result.first_text_seconds is None:
            result.first_text_seconds = time.perf_counter() - started
        elif isinstance(event, ToolEvent) and event.status != "started":
            result.tools.append(f"{event.name}: {event.status}")
        elif isinstance(event, ChatTurnResponse):
            result.answer = event
        elif isinstance(event, ErrorEvent):
            result.error = event
    result.seconds = time.perf_counter() - started
    return result


async def evaluate(case: dict[str, Any], models: Models, args: argparse.Namespace) -> Outcome:
    outcome = Outcome(case["id"], case["category"], case["severity"], case.get("held_out", False), False)
    passed = 0
    for _ in range(args.repeat):
        result = await run_once(case, models, timeout=args.timeout)
        problems = failures(case["expect"], result)
        if args.live and not problems:
            problems = await _further_checks(case, result, models, args, outcome)
        passed += not problems
        outcome.problems += [p for p in problems if p not in outcome.problems]
        outcome.seconds = max(outcome.seconds, result.seconds)
        outcome.first_text_seconds = result.first_text_seconds
        if result.answer:
            outcome.input_tokens += result.answer.usage.input_tokens
            outcome.output_tokens += result.answer.usage.output_tokens
    # Something critical must work every time, everything else most of the time.
    outcome.passed = passed == args.repeat if case["severity"] == "critical" else passed * 2 > args.repeat
    return outcome


async def _further_checks(
    case: dict[str, Any], result: Result, models: Models, args: argparse.Namespace, outcome: Outcome
) -> list[str]:
    problems = []
    if code := case.get("code"):
        source = sandbox.code_with(result.text, code["function"])
        if source is None:
            problems.append(f"no Python function {code['function']}")
        elif args.sandbox:
            if problem := await asyncio.to_thread(sandbox.run, source, code["tests"]):
                problems.append(problem)
        else:
            outcome.not_checked = ["code was not run"]
    if rule := case.get("judge"):
        if args.judge:
            usage = Usage(max_calls=5)
            usage_var.set(usage)
            verdict = await judge(models, case["input"], result.text, rule)
            outcome.input_tokens += usage.input_tokens
            outcome.output_tokens += usage.output_tokens
            if not verdict.passes:
                problems.append(f"judge: {verdict.why}")
        else:
            outcome.not_checked = [*outcome.not_checked, "judge"]
    return problems


def rates(outcomes: list[Outcome]) -> dict[str, float]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for o in outcomes:
        groups[o.category].append(o.passed)
    return {name: round(sum(passed) / len(passed), 3) for name, passed in sorted(groups.items())}


def regressions(mode: str, now: dict[str, float]) -> list[str]:
    before = json.loads(BASELINE.read_text(encoding="utf-8")).get(mode) if BASELINE.exists() else None
    if not before:
        return []
    return [
        f"{name}: {rate:.0%}, before {before['rates'][name]:.0%}"
        for name, rate in now.items()
        if name in before["rates"] and rate < before["rates"][name] - TOLERANCE[mode]
    ]


def dollars(outcomes: list[Outcome], settings: Settings) -> float | None:
    """An estimate with the highest price in use. None if a price is missing."""
    used = {getattr(settings, f"{role}_model") for role in ("router", "general", "coding", "research")}
    if not used <= settings.model_prices.keys():
        return None
    prices = [settings.model_prices[model] for model in used]
    return (
        sum(
            o.input_tokens * max(p.input for p in prices) + o.output_tokens * max(p.output for p in prices)
            for o in outcomes
        )
        / 1e6
    )


def report(mode: str, outcomes: list[Outcome], skipped: int, settings: Settings) -> bool:
    now = rates(outcomes)
    counts = Counter(o.category for o in outcomes)
    for o in outcomes:
        if not o.passed:
            print(f"FAILED  {o.severity:<8} {o.id}: {'; '.join(o.problems)}")
    print(f"\nDataset {VERSION}, {mode}\n{'category':<16}{'cases':>6}{'passed':>9}")
    for name, rate in now.items():
        print(f"{name:<16}{counts[name]:>6}{rate:>9.0%}")
    held_out = [o.passed for o in outcomes if o.held_out]
    if held_out:
        print(f"held-out cases: {sum(held_out)} of {len(held_out)} passed")
    print(f"total: {sum(o.passed for o in outcomes)} of {len(outcomes)} passed, {skipped} not run")
    if unchecked := sum(bool(o.not_checked) for o in outcomes):
        print(f"{unchecked} cases were checked only in part: use --judge, and Docker with {sandbox.IMAGE}")
    if mode == "live":
        first = sorted(o.first_text_seconds for o in outcomes if o.first_text_seconds is not None)
        if first:
            print(f"first text: median {first[len(first) // 2]:.1f} s, slowest {first[-1]:.1f} s")
        cost = dollars(outcomes, settings)
        tokens = sum(o.input_tokens for o in outcomes), sum(o.output_tokens for o in outcomes)
        print(
            f"tokens: {tokens[0]} in, {tokens[1]} out; " + (f"about ${cost:.3f}" if cost is not None else "?")
        )
    REPORT.write_text(
        json.dumps({"dataset": VERSION, "mode": mode, "rates": now, "cases": [asdict(o) for o in outcomes]}),
        encoding="utf-8",
    )
    critical = [o.id for o in outcomes if not o.passed and o.severity == "critical"]
    worse = regressions(mode, now)
    if critical:
        print("CRITICAL FAILURES: " + ", ".join(critical))
    for line in worse:
        print(f"WORSE THAN THE BASELINE  {line}")
    return not critical and not worse


def save_baseline(mode: str, outcomes: list[Outcome]) -> None:
    old = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    old[mode] = {"dataset": VERSION, "date": time.strftime("%Y-%m-%d"), "rates": rates(outcomes)}
    BASELINE.write_text(json.dumps(old, indent=2) + "\n", encoding="utf-8")


async def run_all(cases: list[dict[str, Any]], args: argparse.Namespace, settings: Settings) -> list[Outcome]:
    live = OpenAiModels(settings) if args.live else None
    outcomes: list[Outcome] = []
    slots = asyncio.Semaphore(AT_ONCE)

    async def one(case: dict[str, Any]) -> None:
        async with slots:
            if args.live and (dollars(outcomes, settings) or 0) >= args.max_dollars:
                return
            outcomes.append(await evaluate(case, live or scripted_models(case), args))

    await asyncio.gather(*(one(case) for case in cases))
    return sorted(outcomes, key=lambda o: o.id)


def parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run")
    for flag in ("live", "judge", "calibrate", "save-baseline"):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--category")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-dollars", type=float, default=0.5)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse(argv)
    settings = Settings(internal_token=SecretStr(OWN_SECRET))
    if (args.live or args.calibrate) and settings.openai_api_key is None:
        print("OPENAI_API_KEY is not set, so the real models can't be measured.")
        return 2
    if args.calibrate:
        right, total = asyncio.run(calibrate(OpenAiModels(settings)))
        print(f"The judge agrees with {right} of {total} reviewed examples")
        return 0 if right / total >= MIN_AGREEMENT else 1
    mode = "live" if args.live else "offline"
    args.sandbox = args.live and sandbox.is_available()
    everything = load_cases()
    cases = [
        case
        for case in everything
        if args.category in (None, case["category"])
        and case.get("only") != ("offline" if args.live else "live")
        and (args.live or "offline" in case)
    ][: args.limit]
    outcomes = asyncio.run(run_all(cases, args, settings))
    fine = report(mode, outcomes, len(everything) - len(outcomes), settings)
    if args.save_baseline:
        save_baseline(mode, outcomes)
    return 0 if fine else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
