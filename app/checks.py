"""Quick checks of a finished answer. They only read it: generated code is never run on this server."""

import ast
import json
import re
import warnings

FENCE = "```"
MAX_CHARS = 100_000
_BLOCK = re.compile(r"^```([\w+-]*)[^\n]*\n(.*?)^```", re.DOTALL | re.MULTILINE)
_NUMBERS = re.compile(r"(?<!\w)\[(\d+(?:\s*,\s*\d+)*)\](?!\()")
_NOT_PLAIN_PYTHON = re.compile(r"^\s*(>>>|!|%|\$ )", re.MULTILINE)  # a console session or a notebook


def numbers_in(text: str) -> set[int]:
    """The sources that a text names, such as [2] or [1, 3]. Code is left out: a[0] is not a source."""
    prose = re.sub(r"`[^`\n]*`", "", _BLOCK.sub("", text))
    return {int(n) for group in _NUMBERS.findall(prose) for n in group.split(",")}


def source_note(text: str, known: range) -> str:
    """Tells the reader if the answer names sources that do not exist."""
    if numbers_in(text) - set(known):
        return (
            "\n\n*Automatic check: this answer names a source that doesn't exist. "
            "Please check that statement yourself.*"
        )
    return ""


def code_note(text: str) -> str:
    """Tells the reader about code that can't work, because it isn't even valid."""
    problems = []
    for language, code in _BLOCK.findall(text):
        problem = None
        if language.lower() in ("python", "py"):
            problem = _python_problem(code)
        elif language.lower() == "json":
            problem = _json_problem(code)
        if problem:
            problems.append(problem)
    if not problems:
        return ""
    return "\n\n*Automatic check: " + "; ".join(problems[:3]) + ". The code was not run.*"


def _python_problem(code: str) -> str | None:
    if len(code) > MAX_CHARS or _NOT_PLAIN_PYTHON.search(code):
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(code)
    except SyntaxError as error:
        return f"a Python block has a syntax error in line {error.lineno}"
    except (ValueError, RecursionError, MemoryError):
        return None  # too unusual to say anything about it
    return None


def _json_problem(code: str) -> str | None:
    if len(code) > MAX_CHARS or "..." in code or "//" in code:
        return None  # an outline for people
    try:
        json.loads(code)
    except (ValueError, RecursionError) as error:
        line = f" in line {error.lineno}" if isinstance(error, json.JSONDecodeError) else ""
        return f"a JSON block is not valid{line}"
    return None
