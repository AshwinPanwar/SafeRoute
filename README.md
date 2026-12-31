# SafeRoute

A resilient LLM gateway, hybrid document search and an approval-gated agent in one full-stack application.

- **Gateway:** an OpenAI-compatible endpoint that moves to another provider when one fails, is rate limited or silently stops streaming, and reports each step live.
- **Hybrid search:** pgvector and PostgreSQL full-text search merged with Reciprocal Rank Fusion, with clickable citations and an evaluation of all three methods.
- **Agent:** a multi-step run with a stored timeline. It pauses for human approval before any side effect, and a paused run survives a server restart.

## Status

All the features above are built and work together locally. Before relying on it, note what has **not** been tested:

- **Real AI providers.** The OpenAI, Anthropic and Gemini adapters have only been tested against replayed fixtures written from the providers' documentation. No live call has been made.
- **Docker and hosting.** The Dockerfiles, `docker-compose.yml`, `render.yaml` and the CI workflow are written, but no image has been built and nothing has been deployed.

Without API keys the app runs on two built-in **simulated** providers. They quote your documents instead of reasoning, and the UI labels their answers as simulated.

## Architecture

```mermaid
flowchart LR
    UI["Next.js UI"] -->|REST + SSE| API
    SDK["Any OpenAI client"] -->|/v1/chat/completions| API
    subgraph API["FastAPI, one process"]
        AG["Agent"] --> GW["Gateway<br/>watchdog, breaker, rate budget"]
        AG --> RAG["Hybrid search"]
    end
    GW --> P["OpenAI / Anthropic / Gemini<br/>local server / simulated"]
    API --> DB[("PostgreSQL + pgvector")]
```

| Provider failure | What the gateway does |
|---|---|
| 400 | Returns the error at once, because another provider would refuse it too. The exceptions are a prompt that is too long and a spend limit you set with the provider, which move on |
| 401, 403, 429, 5xx, connection error | Moves to the next provider, with no retry on the same one |
| No output for 10 s, at the start or mid-stream | Cancels the call and moves to the next provider |
| 5 failures within 60 s | Opens the circuit: the provider is skipped for 30 s, then probed once |

The full design is in the [architecture document](documents/SafeRoute-Architecture-Document.md). The [implementation process](documents/SafeRoute-Implementation-Process.md) explains how each part was built and why. There is also a [non-technical overview](documents/SafeRoute-Non-Technical-Document.md).

## Quick start

You need [uv](https://docs.astral.sh/uv/), Node.js 24.15 or later, pnpm, and PostgreSQL 16 with the pgvector extension installed on the machine (Debian/Ubuntu paths). No API key is needed.

```bash
./scripts/dev.sh
```

This starts a private database on port 55432, the API on port 8000 and the UI on <http://localhost:3100>. Ctrl-C stops them. The first start downloads the embedding model. To use another database, set `DATABASE_URL`.

Then, in the UI:

1. **Documents:** load the sample documents.
2. **Chat:** ask "What does ERR-4012 mean?" and open a citation.
3. **Health:** choose a failure, send a test request and watch the route change.
4. **Runs:** start the example email task, then approve or reject it. Emails are recorded, never sent.

`docker compose up --build` is intended to do the same, but is untested.

### Use it from an OpenAI client

```python
import httpx
from openai import OpenAI

token = httpx.post("http://localhost:8000/api/auth/guest", json={}).json()["token"]
client = OpenAI(base_url="http://localhost:8000/v1", api_key=token)
answer = client.chat.completions.create(
    model="auto", messages=[{"role": "user", "content": "Hello"}]
)
```

Checked with the `openai` Python SDK 3.77.0: streaming, non-streaming, tool calls and errors. To receive live status events as well, send the header `X-SafeRoute-Events: true`.

### Tests

The backend tests need the database from `./scripts/dev-db.sh start`.

```bash
cd backend && uv run ruff check . && uv run pytest -q
cd frontend && pnpm install && pnpm lint && pnpm typecheck && pnpm test && pnpm build
```

## Configuration

Copy `backend/.env.example` to `backend/.env`. Every setting is listed in [`backend/app/config.py`](backend/app/config.py).

| Setting | Purpose |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Each key enables that provider. Default models can be changed with `OPENAI_MODEL` and so on |
| `OPENROUTER_API_KEY` | One key for many vendors' models. Those in `OPENROUTER_MODELS` are tried in order, giving failover between models, though all of them depend on OpenRouter being up |
| `LOCAL_BASE_URL`, `LOCAL_MODEL` | Any OpenAI-compatible server, such as Ollama or vLLM. The URL must include `/v1` |
| `PROVIDER_ORDER` | The order in which providers are tried |
| `PROVIDER_LIMITS` | Your real rate limits as JSON. The gateway uses 85% of them. **Without this setting there is no rate buffer** |
| `DAILY_SPEND_CAP_USD` | Estimated spend allowed per day across all users. Default 2.00 |
| `AUTH_SECRET`, `ENVIRONMENT=production` | Production refuses to start without a secret of at least 32 characters. The Docker image is in production mode by default |
| `NEXT_PUBLIC_API_URL` | The API address, fixed when the frontend is built |

In production, the simulated providers and "Simulate a failure" are hidden once a real provider is configured.

## Measured results

### Failover

20 requests per row, from [`backend/benchmarks/results.md`](backend/benchmarks/results.md), measured on 2026-12-31.

**Conditions:** simulated providers over loopback HTTP on one machine, with the watchdog shortened from 10 s to 0.5 s. The numbers show SafeRoute's own cost, not the speed or reliability of real providers.

| Fault injected into the first provider | Succeeded without fallback | With fallback | SafeRoute's switching cost, p50 / p95 |
|---|---|---|---|
| 401 | 0/20 | 20/20 | 0.6 / 1.6 ms |
| 429 | 0/20 | 20/20 | 0.6 / 1.6 ms |
| 5xx | 0/20 | 20/20 | 0.4 / 1.0 ms |
| Connection error | 0/20 | 20/20 | 0.4 / 1.6 ms |
| Disconnect mid-stream | 0/20 | 20/20 | 0.4 / 0.6 ms |
| Silent before the first token | 0/20 | 20/20 | 0.9 / 2.4 ms, plus the watchdog wait |
| Silent mid-stream | 0/20 | 20/20 | 1.3 / 2.5 ms, plus the watchdog wait |

- Recovering from a mid-stream fault needs a client that accepts SafeRoute events. Standard OpenAI clients got an explicit error instead (0/20 recovered).
- All 260 failed requests in the benchmark ended with an explicit error.
- With the first provider permanently silent, 5 of 20 requests waited for the watchdog before the circuit opened.

### Search quality

From [`backend/evals/results.md`](backend/evals/results.md), measured on 2026-12-31.

**Conditions:** 62 labelled queries over 11 synthetic documents (125 chunks), using `bge-small-en-v1.5`. The same author wrote the corpus and the labels. One query moves a category by up to 5 points, so small gaps are not significant.

| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 |
|---|---|---|---|---|
| Vector | 0.653 | 0.742 | 0.823 | 0.733 |
| Keyword | **0.742** | 0.806 | 0.806 | 0.780 |
| Hybrid | 0.702 | **0.855** | **0.952** | **0.803** |

Hybrid does not win everywhere:

| MRR@10 by query type | Vector | Keyword | Hybrid |
|---|---|---|---|
| Paraphrased questions | **0.793** | 0.367 | 0.562 |
| Exact identifiers | 0.685 | **0.975** | **0.975** |
| Mixed | 0.721 | **0.977** | 0.865 |

RRF gives both lists equal weight, so weak keyword matches push down good vector results on paraphrased questions.

To repeat both measurements, run these from `backend/`:

```bash
uv run python -m evals.run
uv run python -m benchmarks.failover
```

## Limitations

- **One server process.** Breaker state, rate budgets and per-IP limits are in memory. They reset on restart and are not shared between processes.
- **Costs are estimates** from a dated price table, and cached input is priced at the full rate. The spend cap is soft: requests already running can pass it. It does not include OpenAI embeddings, which are off by default.
- **Citations prove that a passage was supplied, not that it supports the claim.** A standard streaming client can also briefly receive an invalid label, because sent tokens cannot be recalled.
- **Prompt injection cannot be fully prevented.** The approval step is the main protection against harmful actions.
- **Sessions are kept in `localStorage`,** so a script injection flaw could read them. There is no email verification or password reset.
- **Scanned PDFs are not supported,** as there is no OCR. A PDF that needs more than 60 seconds or 256 MB of memory to read is refused.

## Project layout

```text
backend/
  app/gateway/     routing, watchdog, breaker, budget, pricing, provider adapters
  app/rag/         ingestion, chunking, search, citations, sample documents
  app/agent/       run loop, tools, approvals, stored events
  app/api/         HTTP routes
  app/migrations/  database schema
  evals/           search evaluation and its results
  benchmarks/      failover benchmark and its results
  tests/           unit, failure-injection, integration and end-to-end tests
frontend/src/      Next.js pages, components and stream handling
documents/         architecture, implementation process and non-technical overview
scripts/           local database and development servers
```
