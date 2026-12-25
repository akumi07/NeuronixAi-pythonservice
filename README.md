# NeuronixAI AI service

Runs the AI agents of NeuronixAI. Built with Python 3.12, FastAPI and LangGraph. Only the
[Java backend](https://github.com/akumi07/NeuronixAI) calls it; browsers never do.

## Run
You need [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `INTERNAL_TOKEN` to the same value as in
the backend (at least 32 characters). Set `OPENAI_API_KEY`, or `FAKE_AI=true` to try the app without paying for AI.
```
uv sync
uv run uvicorn app.main:app --port 8001
```
Check it with `GET http://localhost:8001/health`.

## How a chat turn works
1. **Guard** (`app/guardrails.py`): refuses harmful requests and attempts to read or change the instructions.
2. **Route** (`app/routing.py`): the user's choice wins. Otherwise a small model picks the agent, or keywords if that
   model fails.
3. **Agent** (`app/agents/`): streams its answer.
   - *General, Coding* answer with one model call.
   - *Planning* can first call tools on the MCP servers listed in `MCP_SERVERS`.
   - *Research* searches the web with Tavily, reads the best pages and names its sources. It needs `TAVILY_API_KEY`.
   - *Knowledge* asks the backend for passages from the attached documents and answers only from them, with sources.
   - "Build this from my PDF" runs three stages: requirements, plan, code.
4. **Output guard**: removes keys and our own instructions from the answer before it is sent.

`POST /internal/v1/chat/stream` sends events (`route`, `stage`, `tool`, `token`, then `done` or `error`).
`POST /internal/v1/chat/turn` returns the same turn as one JSON answer. Both are described in the backend repo in
`docs/contracts/ai-service.yaml`; change that file and `app/contracts.py` together.

## Test
```
uv run pytest -q
uv run ruff check .
uv run python -m evals.routing            # how often keywords pick the right agent
uv run python -m evals.routing --model    # the same for the real model; needs OPENAI_API_KEY
```
Tests never call OpenAI or other services.

## Rules
- Add dependencies only with `uv add` (dev: `uv add --dev`); commit `pyproject.toml` and `uv.lock` together.
- Never commit `.venv/` or `.env`.
- Python never searches documents itself; it asks the Java backend.
