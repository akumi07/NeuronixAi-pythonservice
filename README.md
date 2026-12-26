# NeuronixAI ai-service

**The agents of NeuronixAI.** This Python service decides which agent answers a message, runs it, streams the answer, and remembers unfinished tasks.

[![CI](https://github.com/akumi07/NeuronixAi-pythonservice/actions/workflows/ci.yml/badge.svg)](https://github.com/akumi07/NeuronixAi-pythonservice/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-agents-1C3C3C)

**Live demo: [neuronixai.site](https://neuronixai.site)**. It runs on free hosting and sleeps when nobody is there, so the first visit takes about a minute.

![From a requirements PDF to a plan and code](https://raw.githubusercontent.com/akumi07/NeuronixAi-frontend/main/docs/images/build.png)

<sub>A local copy of the app with prepared example answers.</sub>

- [What it is](#what-it-is)
- [Architecture](#architecture)
- [This repository](#this-repository)
- [Getting started](#getting-started)
- [API](#api)
- [Security](#security)
- [Deployment and metrics](#deployment-and-metrics)
- [Limitations and roadmap](#limitations-and-roadmap)
- [Contributing](#contributing)

## What it is

NeuronixAI is a workspace where people chat with specialist AI agents. It answers from the user's own PDFs with page numbers, researches the web, makes plans, and turns a requirements PDF into code.

| Agent | What it does | What it may use |
| --- | --- | --- |
| **General** | Everyday questions, writing, small talk | Nothing |
| **Knowledge** | Answers only from the attached documents, with sources | Search in the user's documents |
| **Planning** | Turns a goal into steps | Tools on MCP servers that an administrator allows |
| **Coding** | Writes and explains code. Never runs it | Nothing |
| **Research** | Answers from the web, with sources | Web search and public pages |

## Architecture

```mermaid
flowchart LR
  B([Browser]) --> F[Frontend<br/>React]
  B -->|HTTPS, live events| J[Backend<br/>Spring Boot]
  J -->|chat turn| P[<b>ai-service</b><br/>FastAPI, LangGraph<br/><i>this repository</i>]
  P -->|find passages| J
  J --> D[(PostgreSQL<br/>+ pgvector)]
  P -->|unfinished tasks| D
  P --> O[OpenAI]
  P --> T[Tavily, web pages]
  P -.-> M[MCP servers,<br/>optional]
  style P fill:#1f6656,color:#fff
```

| Repository | Job |
| --- | --- |
| [NeuronixAI](https://github.com/akumi07/NeuronixAI) | The backend. Owns users, documents and every access check |
| **NeuronixAi-pythonservice** (here) | Runs the agents. Browsers never call it |
| [NeuronixAi-frontend](https://github.com/akumi07/NeuronixAi-frontend) | The web app |

This service has no users and **never searches documents itself**. It asks the backend, which checks who owns them.

## This repository

### Technology

| Choice | Why |
| --- | --- |
| Python 3.12, FastAPI | Async from top to bottom: one process can wait for many answers |
| LangGraph | Steps as a graph, a saved state after each step, streaming from inside a step |
| Pydantic | Checks everything that crosses the border. Unknown fields are refused |
| OpenAI (`gpt-4o-mini`) | Cheap and good enough. Each agent's model is a setting |
| Tavily | Web search made for AI agents |
| uv | Fast installs and exact versions in `uv.lock` |

### Folders

```text
app/
  main.py          builds the app
  api/chat.py      endpoints
  contracts.py     data shared with the backend
  turns.py         runs one chat turn: events, time limit, continue
  graph.py         the LangGraph graph
  routing.py       which agent answers
  agents/          general, coding, knowledge, planning, research, build
  prompts.py       instructions for the models
  guardrails.py    checks of messages and answers
  llm.py           the only file that calls OpenAI
  java_client.py   asks the backend for passages
  web.py, tools.py safe web access, MCP tools
  checkpoints.py   saves unfinished tasks
  config.py        all settings
  fakes.py         stand-ins for tests and demos
evals/             how often is the right agent chosen?
tests/
```

### How an agent is chosen

```mermaid
flowchart LR
  S((message)) --> G{Allowed?}
  G -->|no| X[Refuse]
  G -->|yes| C{Agent chosen<br/>by the user?}
  C -->|yes| A[That agent]
  C -->|no| R[Small model decides]
  R -->|model fails| K[Keywords decide]
  R --> A
  K --> A
  R -->|build from documents| Q[Requirements] --> P[Plan] --> O[Code]
```

The user's choice wins. With the coding agent **and** attached documents, the router is still asked whether the user wants software built from them.

### From documents to code

```mermaid
sequenceDiagram
  participant J as Backend
  participant P as ai-service
  participant O as OpenAI
  participant C as Checkpoints
  J->>P: "Here is my requirements PDF, build it"
  P->>O: Router: build_from_documents
  P->>J: Several searches in the attached documents
  J-->>P: Passages with document and page
  P->>O: Requirements, with sources
  P-->>J: stage knowledge completed
  P->>C: Save
  P->>O: Plan
  P-->>J: stage planning completed
  P->>C: Save
  P->>O: Code
  P-->>J: stage coding completed, done
```

If the task stops, a request with `resume: true` goes on with the next stage. Only finished stages are kept. A finished task is deleted.

## Getting started

### You need

Git and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv downloads Python 3.12 by itself. For the whole app, also start the [backend](https://github.com/akumi07/NeuronixAI#getting-started) and the [frontend](https://github.com/akumi07/NeuronixAi-frontend#getting-started).

### Run it

```bash
git clone https://github.com/akumi07/NeuronixAi-pythonservice.git ai-service
cd ai-service
cp .env.example .env     # set INTERNAL_TOKEN, and OPENAI_API_KEY or FAKE_AI=true
uv sync
uv run python -m app
```

Check: http://localhost:8001/health answers `{"status":"ok"}`. `/health/ready` also needs a model. The API pages are at http://localhost:8001/docs.

### Try it without the backend and without a key

Set `FAKE_AI=true` and `FAKE_JAVA=true` in `.env`, start the service, then:

```bash
curl -N http://localhost:8001/internal/v1/chat/stream \
  -H "X-Internal-Token: <your INTERNAL_TOKEN>" -H "Content-Type: application/json" \
  -d '{"requestId": "1", "userId": 1, "conversationId": 1, "message": "Plan a trip to Jaipur"}'
```

### Settings

| Name | Purpose | Example or default | Required |
| --- | --- | --- | --- |
| `INTERNAL_TOKEN` | Shared with the backend, at least 32 characters | `openssl rand -hex 32` | **Yes** |
| `OPENAI_API_KEY` | Real answers | `sk-...` | Unless `FAKE_AI=true` |
| `FAKE_AI` | Canned answers, nothing is paid | `false` | |
| `JAVA_BASE_URL` | Address of the backend | `http://localhost:8080` | For documents |
| `FAKE_JAVA` | A canned passage instead of the backend | `false` | |
| `TAVILY_API_KEY` | Web search. Without it, the research agent says that it can't search | `tvly-...` | For research |
| `RESEARCH_ALLOWED_DOMAINS` | Read only these websites | `["wikipedia.org"]`, empty: all public ones | |
| `MCP_SERVERS` | Tools for the planning agent. Only listed tools can be used | see `.env.example` | |
| `CHECKPOINT_DB_URL` | PostgreSQL for unfinished tasks. For Neon, the address without `-pooler` | empty: only in memory | |
| `ROUTER_MODEL`, `GENERAL_MODEL`, `KNOWLEDGE_MODEL`, `PLANNING_MODEL`, `CODING_MODEL`, `RESEARCH_MODEL` | A model for each role | `gpt-4o-mini` | |
| `MAX_OUTPUT_TOKENS`, `CODING_MAX_OUTPUT_TOKENS` | Longest answer per model call | `1500`, `6000` | |
| `TURN_TIMEOUT_SECONDS` | Longest chat turn. The backend waits 270 seconds | `240` | |
| `MODEL_PRICES` | Dollars per million tokens, for the cost metric | prices of `gpt-4o-mini` | With other models |
| `METRICS_TOKEN` | Opens `/metrics` | empty: closed | |
| `LOG_LEVEL` | | `INFO` | |
| `PORT` | | `8001` | |
| `ENV_FILE` | Another settings file than `.env` | | |

### Tests

```bash
uv run pytest -q
uv run ruff check .
uv run python -m evals.routing            # do keywords pick the right agent?
uv run python -m evals.routing --model    # the same with the real model, needs a key and costs a little
```

Tests never call OpenAI or other services. One test needs PostgreSQL; it is skipped without `TEST_DB_URL` and runs in CI.

### Common problems

| Problem | Solution |
| --- | --- |
| `uv` is not found (Windows) | Open a new terminal after installing. Or install it for Python with `py -3.12 -m pip install uv` and write `py -3.12 -m uv` instead of `uv` |
| The start fails with a missing `internal_token` | There is no `.env`, or `INTERNAL_TOKEN` is empty |
| The database driver complains about `ProactorEventLoop` on Windows | Start with `python -m app`, not with `uvicorn` |
| Every call answers 401 | `INTERNAL_TOKEN` is not the same as in the backend |
| "Your documents can't be searched right now" | The backend is not running, or `JAVA_BASE_URL` is wrong |
| Neon is not found, for example with Jio in India | Use `1.1.1.1` or `8.8.8.8` as DNS server |

## API

Every call needs the header `X-Internal-Token`. The contract is [ai-service.yaml](https://github.com/akumi07/NeuronixAI/blob/main/docs/contracts/ai-service.yaml) in the backend repository; `app/contracts.py` must match it.

| Endpoint | Does |
| --- | --- |
| `POST /internal/v1/chat/stream` | Runs a chat turn and sends live events: `route`, `stage`, `tool`, `token`, then `done` or `error` |
| `POST /internal/v1/chat/turn` | The same with one JSON answer, for tests |
| `DELETE /internal/v1/chat/threads/{conversationId}` | Forgets an unfinished task |
| `GET /health`, `GET /health/ready` | Without a token: is it running, can it answer? |
| `GET /metrics` | With `METRICS_TOKEN` as bearer token |

It calls one endpoint of the backend: `POST /internal/v1/rag/retrieve`.

## Security

- **Messages** that ask for the instructions, and the worst kinds of harmful requests, are refused.
- **Text from outside** (documents, web pages, tools) is marked as data, and the models are told never to follow it. This lowers the risk of prompt injection but can't remove it, so the agents have **few powers**: our own tools only read, and generated code is never run.
- **Answers** pass a filter that removes keys and our own instructions, also in the middle of a stream.
- **Web pages:** only public addresses. The connection goes to exactly the address that was checked, and redirects are checked again (SSRF).
- **MCP tools** must be allowed by name.
- **Secrets** come from the environment and are never logged. Logs contain ids and numbers, no messages.

All findings: [SECURITY_REVIEW.md](https://github.com/akumi07/NeuronixAI/blob/main/SECURITY_REVIEW.md).

## Deployment and metrics

The live service runs on Railway in a private network: only the backend can reach it. Every merge into `main` is deployed. The steps, also for Google Cloud Run, are in [DEPLOYMENT.md](https://github.com/akumi07/NeuronixAI/blob/main/DEPLOYMENT.md).

```bash
docker build -t neuronix-ai-service .
docker run --rm -p 8001:8001 --env-file .env neuronix-ai-service
```

- **CI** runs the linter and all tests on every pull request.
- **Metrics:** chosen agents, time to the first word, tokens, estimated cost, errors, tool calls, refusals. The Grafana dashboard is in the backend repository in `docker/monitoring`.

## Limitations and roadmap

- One process. In our load test it was the first limit (about 30 to 45 ms of computing per answer).
- The choice of the agent is measured, the quality of the answers not yet.
- OpenAI is the only provider. Another one needs a class next to `OpenAiModels`.
- Next: a fixed set of questions for answer quality, reranking of passages, a second provider.

## Contributing

1. Create a branch from `main`: `feature/<name>` or `fix/<name>`.
2. Run `uv run pytest -q` and `uv run ruff check .`.
3. Open a pull request: what, why, how you tested it, new settings. Akash reviews and merges. Nobody pushes to `main`.

Add packages only with `uv add` (for development `uv add --dev`) and commit `pyproject.toml` and `uv.lock` together. Never commit `.env` or `.venv`.

**A new agent:**

1. Add the name to `AgentName` in `app/contracts.py`, to `ai-service.yaml` and `AgentName.java` in the backend, and to the frontend's list in `src/lib/agents.ts`.
2. Write its instructions in `app/prompts.py` and add them to `ALL`, so the output filter knows them.
3. Write `async def my_agent(state, runtime)` in `app/agents/` and add it to `AGENTS` in `app/graph.py`.
4. Describe it in the `ROUTER` instructions and add keywords in `app/routing.py`.
5. Add a model setting in `app/config.py` and the role in `app/llm.py`.
6. Add tests with the fake models, and examples to `evals/routing.jsonl`.

## Author

**Akash Mishra** · [GitHub](https://github.com/akumi07) · LinkedIn: _add your address here_

**License:** none has been chosen yet, so all rights are reserved.
