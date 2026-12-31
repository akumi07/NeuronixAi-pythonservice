import asyncio

import pytest
from langchain_core.messages import AIMessageChunk, HumanMessage

from app.config import Settings
from app.llm import OpenAiModels


@pytest.mark.parametrize(
    ("text", "end"), [("```py\nx = 1", "\n```\n\n*The answer"), ("Text", "\n\n*The answer")]
)
def test_the_length_note_is_never_inside_the_code(text, end):
    class Model:
        async def astream(self, _):
            yield AIMessageChunk(text)
            yield AIMessageChunk("", response_metadata={"finish_reason": "length"})

    models = OpenAiModels(Settings(internal_token="x"))
    models._chat = lambda role: Model()

    async def answer():
        return "".join([part async for part in models.stream("coding", [HumanMessage("Hi")])])

    assert asyncio.run(answer()).startswith(text + end)
