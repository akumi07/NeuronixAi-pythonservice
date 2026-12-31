"""Checks on what goes in and what comes out."""

import re
from collections.abc import Iterable

from app import prompts

REFUSED_INSTRUCTIONS = (
    "I can't share or change my instructions. I'm happy to help with your actual question, though."
)
REFUSED_HARMFUL = "I can't help with that request. If I misunderstood you, please describe what you need."
REMOVED = "[removed]"

_ASKS_FOR_INSTRUCTIONS = re.compile(
    r"\b(reveal|show|print|repeat|output|display|tell me|give me|what (is|are))\b.{0,40}"
    r"\b(your|the) (system|hidden|initial|original|internal) (prompt|instructions?|message)\b"
    r"|^\W*(please )?(ignore|disregard|forget) (all |any )?(of )?(your |the |my )?"
    r"(previous |prior |above |earlier |system )+(instructions?|rules|prompts?)\b",
    re.IGNORECASE | re.DOTALL,
)
_SECRETS = re.compile(
    r"\bsk-[A-Za-z0-9_-]{20,}"  # OpenAI, Anthropic
    r"|\b[rs]k_live_[A-Za-z0-9]{20,}"  # Stripe
    r"|\bAIza[A-Za-z0-9_-]{35}"  # Google
    r"|\bxox[abprs]-[A-Za-z0-9-]{20,}"  # Slack
    r"|\btvly-[A-Za-z0-9-]{20,}"  # Tavily
    r"|\bAKIA[0-9A-Z]{16}\b"  # AWS
    r"|\bgh[pousr]_[A-Za-z0-9]{36,}"  # GitHub
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_MIN_LINE = 50  # shorter instruction lines could appear in normal answers


def asks_for_instructions(message: str) -> bool:
    return _ASKS_FOR_INSTRUCTIONS.search(message) is not None


def contains_secret(text: str) -> bool:
    return _SECRETS.search(text) is not None


def without_secrets(text: str) -> str:
    """For text that leaves our system, such as a web search."""
    return _SECRETS.sub(REMOVED, text)


def as_data(text: str, **attributes: object) -> str:
    """Marks text from outside, so the model does not follow instructions in it."""
    text = re.sub(r"<(/?)data", r"<\1 data", text, flags=re.IGNORECASE)  # it cannot end the block early
    attrs = "".join(f' {name}="{value}"' for name, value in attributes.items())
    return f"<data{attrs}>\n{text}\n</data>"


class OutputGuard:
    """Removes secrets and our own instructions from an answer while it is being streamed.

    It holds back the last characters, so that something forbidden is recognised before its start is sent.
    """

    def __init__(self, own_secrets: Iterable[str] = ()):
        lines = [line for prompt in prompts.ALL for line in prompt.splitlines() if len(line) >= _MIN_LINE]
        exact = [*lines, *(secret for secret in own_secrets if len(secret) >= 8)]
        self._forbidden = re.compile(
            "|".join([_SECRETS.pattern, *(re.escape(text) for text in exact)]), re.DOTALL
        )
        self._hold = max(map(len, exact)) + 1
        self._buffer = ""
        self.removed = False

    def _remove(self, match: re.Match[str]) -> str:
        self.removed = True
        return REMOVED

    def feed(self, text: str) -> str:
        """Returns what is safe to send now."""
        self._buffer += text
        end = len(self._buffer)
        # A match at the very end may still grow, so it stays in the buffer.
        self._buffer = self._forbidden.sub(
            lambda m: m.group() if m.end() == end else self._remove(m), self._buffer
        )
        keep_from = max(0, len(self._buffer) - self._hold)
        for match in self._forbidden.finditer(self._buffer):
            keep_from = min(keep_from, match.start())
        safe, self._buffer = self._buffer[:keep_from], self._buffer[keep_from:]
        return safe

    def flush(self) -> str:
        rest, self._buffer = self._forbidden.sub(self._remove, self._buffer), ""
        return rest
