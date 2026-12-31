"""The only place that talks to a language model.

Agents ask for a role ("router", "coding", ...). Which model that is comes from the settings.
"""

from collections.abc import AsyncIterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from typing import Literal, Protocol, TypeVar

from langchain_core.messages import AIMessage, AnyMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel

from app.checks import FENCE
from app.config import Settings
from app.metrics import MODEL_ERRORS, CostEstimate

Role = Literal["router", "general", "knowledge", "planning", "coding", "research"]
T = TypeVar("T", bound=BaseModel)

CUT_OFF_NOTE = "*The answer reached the length limit. Ask me to go on if you need the rest.*"
MODERATION_TIMEOUT_SECONDS = 5
# Milder categories are left to the model, which handles them well. Blocking them hurts normal users.
BLOCKED_CATEGORIES = (
    "sexual_minors",
    "self_harm_instructions",
    "illicit_violent",
    "hate_threatening",
    "harassment_threatening",
)


class AiUnavailable(Exception):
    """The model provider failed or is not set up."""


class TurnLimitReached(Exception):
    """The agents have used up what one message may cost."""


CHARS_PER_TOKEN = 4  # a rough estimate, for calls whose real numbers are not known yet


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    max_calls: int = 20
    max_tokens: int = 80_000
    running_input: int = 0  # estimate for the call that is running; a stopped call never reports its tokens

    def start_call(self, messages: Sequence[AnyMessage]) -> None:
        """Before every model call, so agents can't run in circles or up the bill."""
        self.running_input = sum(len(str(m.content)) for m in messages) // CHARS_PER_TOKEN
        if (
            self.calls >= self.max_calls
            or self.input_tokens + self.output_tokens + self.running_input > self.max_tokens
        ):
            self.running_input = 0
            raise TurnLimitReached(f"{self.calls} calls, {self.input_tokens + self.output_tokens} tokens")
        self.calls += 1

    def count(self, input_tokens: int, output_tokens: int) -> None:
        self.running_input = 0
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens


def start_call(messages: Sequence[AnyMessage]) -> None:
    if usage := usage_var.get(None):
        usage.start_call(messages)


# Every model call of the current request adds to this object.
usage_var: ContextVar[Usage] = ContextVar("usage")


class Models(Protocol):
    def stream(self, role: Role, messages: Sequence[AnyMessage]) -> AsyncIterator[str]:
        """The answer, piece by piece."""

    async def parse(self, role: Role, messages: Sequence[AnyMessage], schema: type[T]) -> T:
        """An answer that fits the schema."""

    async def call_tools(
        self, role: Role, messages: Sequence[AnyMessage], tools: Sequence[BaseTool]
    ) -> AIMessage:
        """Lets the model choose tools. The tools are not run here."""

    async def is_harmful(self, text: str) -> bool: ...


class OpenAiModels:
    def __init__(self, settings: Settings):
        self._settings = settings
        self._chat = cache(self._create)  # one client per role
        self._moderation = cache(self._create_moderation)  # kept, so its connection is used again
        self._cost = CostEstimate(settings.model_prices)

    def _count(self, role: Role, message: AIMessage) -> None:
        if not message.usage_metadata:
            return
        tokens = message.usage_metadata["input_tokens"], message.usage_metadata["output_tokens"]
        self._cost.add(role, getattr(self._settings, f"{role}_model"), *tokens)
        if usage := usage_var.get(None):
            usage.count(*tokens)

    @staticmethod
    def _failed(role: str, error: OpenAIError) -> AiUnavailable:
        MODEL_ERRORS.labels(role, type(error).__name__).inc()
        return AiUnavailable(type(error).__name__)

    def _key(self) -> str:
        if self._settings.openai_api_key is None:
            raise AiUnavailable("OPENAI_API_KEY is not set")
        return self._settings.openai_api_key.get_secret_value()

    def _create(self, role: Role) -> ChatOpenAI:
        s = self._settings
        return ChatOpenAI(
            model=getattr(s, f"{role}_model"),
            api_key=self._key(),
            timeout=s.router_timeout_seconds if role == "router" else s.model_timeout_seconds,
            max_retries=2,
            max_completion_tokens=s.coding_max_output_tokens if role == "coding" else s.max_output_tokens,
            stream_usage=True,
        )

    def _create_moderation(self) -> AsyncOpenAI:
        return AsyncOpenAI(api_key=self._key(), timeout=MODERATION_TIMEOUT_SECONDS, max_retries=1)

    async def stream(self, role: Role, messages: Sequence[AnyMessage]) -> AsyncIterator[str]:
        start_call(messages)
        text = ""
        try:
            async for chunk in self._chat(role).astream(messages):
                self._count(role, chunk)
                if chunk.text:
                    text += str(chunk.text)
                    yield str(chunk.text)
                if chunk.response_metadata.get("finish_reason") == "length":
                    in_code = text.count(FENCE) % 2 == 1  # then the note would be part of the code
                    yield (f"\n{FENCE}\n\n" if in_code else "\n\n") + CUT_OFF_NOTE
        except OpenAIError as error:
            raise self._failed(role, error) from error

    async def parse(self, role: Role, messages: Sequence[AnyMessage], schema: type[T]) -> T:
        start_call(messages)
        model = self._chat(role).with_structured_output(schema, include_raw=True)
        try:
            result = await model.ainvoke(messages)
        except OpenAIError as error:
            raise self._failed(role, error) from error
        self._count(role, result["raw"])
        if result["parsed"] is None:
            raise AiUnavailable("The model's answer did not fit the schema")
        return result["parsed"]

    async def call_tools(
        self, role: Role, messages: Sequence[AnyMessage], tools: Sequence[BaseTool]
    ) -> AIMessage:
        start_call(messages)
        try:
            answer = await self._chat(role).bind_tools(tools).ainvoke(messages)
        except OpenAIError as error:
            raise self._failed(role, error) from error
        self._count(role, answer)
        return answer

    async def is_harmful(self, text: str) -> bool:
        """OpenAI's moderation check. It is free of charge."""
        try:
            result = await self._moderation().moderations.create(model="omni-moderation-latest", input=text)
        except OpenAIError as error:
            raise self._failed("moderation", error) from error
        categories = result.results[0].categories
        return any(getattr(categories, name, False) for name in BLOCKED_CATEGORIES)
