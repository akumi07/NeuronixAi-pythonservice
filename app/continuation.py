"""Goes on with an answer that was stopped, instead of writing it again.

Java sends the text of the unfinished part. Complete lines of it are kept if the agent only needs the conversation to
go on. Knowledge and research start their part again, because they look things up first and their numbers [1] could
then mean something else.
"""

from contextvars import ContextVar

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from app import prompts
from app.contracts import AgentName

CAN_GO_ON = frozenset({AgentName.GENERAL, AgentName.PLANNING, AgentName.CODING})
MIN_CHARS = 200  # shorter beginnings are not worth keeping


class Unfinished:
    """The text to go on from. It is used once, by the first agent that answers."""

    def __init__(self, text: str = ""):
        self._text = text

    def __bool__(self) -> bool:
        return bool(self._text)

    def take(self) -> str:
        text, self._text = self._text, ""
        return text


unfinished_var: ContextVar[Unfinished] = ContextVar("unfinished")


def is_going_on() -> bool:
    return bool(unfinished_var.get(None))


def take_unfinished() -> str:
    unfinished = unfinished_var.get(None)
    return unfinished.take() if unfinished else ""


def reusable(partial: str, agent: AgentName | None, heading: str = "") -> str:
    """The beginning of the partial text that can be kept. It ends with a complete line."""
    if agent not in CAN_GO_ON or not partial.startswith(heading):
        return ""
    kept = partial[: partial.rfind("\n") + 1]
    return kept if len(kept) - len(heading) >= MIN_CHARS else ""


def go_on_from(text: str) -> list[AnyMessage]:
    return [AIMessage(text), HumanMessage(prompts.GO_ON)]


def utf16_length(text: str) -> int:
    """The length as Java and JavaScript count it: some characters, such as emojis, count twice."""
    return len(text.encode("utf-16-le")) // 2
