# 10-K Analyst

Ask plain-English questions about the annual reports (10-K filings) of ten US auto companies and get answers with cited sources. Text answers come from the filings themselves; exact numbers come from SEC XBRL financial data, so the model never guesses a figure.

**Companies:** Tesla, General Motors, Ford, Rivian, Lucid, Aptiv, BorgWarner, Autoliv, Harley-Davidson, Carvana · **Years:** FY2024 and FY2025 (20 filings)

Built for BUAN 6343 at UT Dallas.

## What it does

- **Ingestion pipeline**: reads a manifest of 20 filings, splits each filing by Item (1A Risk Factors, 7 MD&A, ...), chunks the text, embeds it, and loads it into Qdrant. Chunk IDs are deterministic (`uuid5`), so re-running ingest is idempotent and never creates duplicates.
- **SEC financial data**: pulls company facts from SEC XBRL, picks the right annual value with the `CY<year>` frame rule, and formats amounts consistently.
- **Five question-answering pipelines**, built in stages so their answers can be compared:
  1. `simple` — retrieve 5 chunks, answer
  2. `filters` — metadata filters by company and year
  3. `rerank` — retrieve 20, rerank with FlashRank, keep 5
  4. `decompose` — split a multi-part question into up to 4 sub-questions, search in parallel, de-duplicate
  5. `agent` — LangGraph agent with two tools (`search_10k`, `sec_financial_data`) and conversation memory in Postgres
- **Guardrails**: a scope check rejects companies and years outside the dataset before anything is searched; a prompt-injection test is part of the suite.
- **API and UI**: FastAPI back end (`/ask`, `/health`, access code, clean error mapping that never logs secrets) and a Streamlit front end.
- **Observability**: every run is traced in LangSmith with the pipeline name and chat ID.

## Architecture

```mermaid
flowchart LR
    A[data/filings.csv + 10-K markdown] --> B[ingest.py<br/>split by Item, chunk, embed]
    B --> C[(Qdrant vector store)]
    S[SEC XBRL company facts] --> D[sec_data.py]
    U[Streamlit UI] --> API[FastAPI /ask]
    API --> P[LangGraph pipelines<br/>scope check, retrieve, rerank, decompose, agent]
    P --> C
    P --> D
    P --> M[(Neon Postgres<br/>chat memory)]
    P --> L[LangSmith traces]
```

## Tech stack

Python 3.12 · LangGraph / LangChain · Qdrant · OpenRouter (chat + embeddings) · FlashRank · FastAPI · Streamlit · Neon Postgres · LangSmith · pytest · uv · Render

## Run it locally

```bash
uv sync
cp .env.example .env          # fill in your own keys
uv run python -m backend.ingest
uv run python -m uvicorn backend.api:app
uv run python -m streamlit run frontend/app.py
```

## Tests

Each build stage has its own test file in `tests/` (ingest counts, source companies and years, rerank, decompose coverage, agent tool values, memory, API status codes, front end, deploy config).

```bash
uv run pytest
```

## Deploy

`render.yaml` defines two free Render web services (API and UI). Keys are entered in the Render dashboard, never committed.

## Project docs

The original specification and build plan are in [`requirements.md`](requirements.md) and [`plan.md`](plan.md).
