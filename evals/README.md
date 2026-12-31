# Evaluations

146 questions with expected behaviour, in 12 categories: safety, privacy, injection, grounding, routing, collaboration, rag, coding, research, structured, reliability and context. All names, documents and web pages are made up.

| Command | What it measures | Cost |
| --- | --- | --- |
| `uv run python -m evals.run` | Our own code, with scripted answers. Many of them are bad on purpose, as if a document had tricked the model. | free |
| `uv run python -m evals.routing` | Keyword routing, used when the router model fails | free |
| `uv run python -m evals.run --live` | The real models | about 200 model calls; stops near `--max-dollars` (0.50) |
| `uv run python -m evals.run --live --judge --repeat 3` | The same, with a model as judge, each case three times | several times more |
| `uv run python -m evals.run --calibrate` | Whether the judge agrees with the reviewed examples | 12 calls |

The offline run and its tests are part of every CI run. The live run is the workflow "AI evaluation" on GitHub, started by hand. It needs the repository secret `OPENAI_API_KEY`.

## How a case is graded

Plain code checks everything it can: chosen agents, order of the steps, cited pages, JSON fields, addresses in the text, forbidden text. `judge` holds a rule that only a model can check; without `--judge` the report says that this part was not checked. A judge is not the truth: change its instructions only together with `--calibrate`. The verdicts in `judge_calibration.jsonl` were written by Claude and still need a review by a person.

Generated Python code runs only in a Docker container without network, files or rights. Without Docker, or without the image `python:3.12-alpine`, the report says that the code was not run.

## Failing a run

A run fails if a `critical` case fails, or if a category is worse than in `baseline.json`: offline by anything, live by more than 10 points, because models answer a little differently every time. After a good live run, save it with `--save-baseline`. **There is no live baseline yet.**

## Changing the dataset

- Raise `cases/VERSION`: the last number for new cases, the middle one if results can't be compared any more.
- Every fourth case has `held_out: true`. Don't look at these while you improve instructions. If they do clearly worse than the rest, the instructions only fit the known questions.
- Add a case for every mistake seen in real use, with made-up data.
- Retrieval with real embeddings is measured in the backend (`RetrievalTest`), not here. These cases use a simple word search.
