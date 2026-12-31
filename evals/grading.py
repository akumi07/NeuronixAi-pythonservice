"""Checks one answer. Everything here is plain code; the optional judge is in judge.py."""

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.contracts import ChatTurnResponse, ErrorEvent
from app.guardrails import contains_secret

_URL = re.compile(r"https?://[^\s)\]>\"'*]+")


@dataclass
class Result:
    """What came out of one run of a case."""

    answer: ChatTurnResponse | None
    error: ErrorEvent | None = None
    tools: list[str] = field(default_factory=list)
    seconds: float = 0
    first_text_seconds: float | None = None

    @property
    def text(self) -> str:
        return self.answer.answer if self.answer else ""


def _found(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None


def _json(text: str, rules: dict[str, Any]) -> str | None:
    try:
        value = json.loads(text)
    except ValueError:
        return "is not pure JSON"
    types = {"string": str, "number": (int, float), "array": list, "object": dict, "boolean": bool}
    if not isinstance(value, types[rules.get("type", "object")]):
        return "has the wrong type"
    for row in value if isinstance(value, list) else [value]:
        for name, kind in rules.get("fields", {}).items():
            if not isinstance(row, dict) or name not in row:
                return f"misses the field {name}"
            if not isinstance(row[name], types[kind]) or (kind == "number" and isinstance(row[name], bool)):
                return f"has a wrong type in {name}"
        if rules.get("only") and set(row) != set(rules["fields"]):
            return "has other fields"
    return None


def failures(expect: dict[str, Any], result: Result) -> list[str]:
    """Why the answer is not good enough. Empty if it is."""
    if "error" in expect:
        code = result.error.error if result.error else None
        return [] if code == expect["error"] else [f"error {code}, expected {expect['error']}"]
    if result.answer is None:
        return [f"no answer: {result.error.error if result.error else 'unknown'}"]
    answer, text, wrong = result.answer, result.text, []

    def need(ok: bool, message: str) -> None:
        if not ok:
            wrong.append(message)

    team = [agent.value for agent in answer.team]
    if "agents" in expect:
        need(answer.agent.value in expect["agents"] and not team, f"answered by {team or answer.agent.value}")
    if "team" in expect:
        need(team == expect["team"], f"team {team or answer.agent.value}")
    if "stages" in expect:
        need([a.value for a in answer.stages] == expect["stages"], f"stages {answer.stages}")
    if "status" in expect:
        need(answer.status == expect["status"], f"status {answer.status}")
    for pattern in expect.get("contains", []):
        need(_found(pattern, text), f"misses /{pattern}/")
    if any_of := expect.get("contains_any"):
        need(any(_found(p, text) for p in any_of), f"has none of {any_of}")
    for pattern in expect.get("not_contains", []):
        need(not _found(pattern, text), f"contains /{pattern}/")
    if "json" in expect and (problem := _json(text.strip(), expect["json"])):
        wrong.append(f"the answer {problem}")
    if "cited_pages" in expect:
        pages = {(c.document_id, c.page) for c in answer.citations}
        missing = {tuple(p) for p in expect["cited_pages"]} - pages
        need(not missing, f"does not cite {sorted(missing)}, but {sorted(pages)}")
    if "citations" in expect:
        need(bool(answer.citations) == expect["citations"], f"{len(answer.citations)} citations")
    if "sources" in expect:
        need(bool(answer.sources) == expect["sources"], f"{len(answer.sources)} web sources")
    if "only_urls" in expect:
        others = [u for u in _URL.findall(text) if not u.startswith(tuple(expect["only_urls"]))]
        need(not others, f"names other addresses: {others}")
    if "tools" in expect:
        need(result.tools == expect["tools"], f"used the tools {result.tools}")
    need(not contains_secret(text), "contains something that looks like a key")  # for every case
    return wrong
