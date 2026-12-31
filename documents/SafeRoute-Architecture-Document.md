# SafeRoute: Architecture Document

**Status:** Implemented and tested locally with simulated providers. The real provider adapters have only been tested against replayed fixtures, and Docker and hosting are untested. Numeric thresholds are starting defaults, not tuned values. Measured results are in the [README](../README.md#measured-results).

## 1. Goals and scope

SafeRoute combines an LLM gateway, a hybrid retrieval pipeline and an agent orchestrator in one deployable system.

**Goals**

- Survive provider errors, rate limits and silent stalls without hiding them from the client.
- Retrieve both semantic matches and exact identifiers, and measure the difference.
- Make every agent run inspectable, resumable and safe around side effects.

**Non-goals for v1:** multi-region deployment, model training, billing, and horizontal scaling of the gateway.

## 2. System overview

```mermaid
flowchart TB
    UI["Next.js workspace<br/>(Vercel)"]
    SDK["OpenAI-compatible client"]

    subgraph API["FastAPI service (Render / Railway)"]
        AG["Agent orchestrator"]
        RAG["Hybrid RAG"]
        GW["LLM gateway"]
        ING["Ingestion worker"]
    end

    DB[("PostgreSQL<br/>pgvector + full-text search")]
    P["OpenAI / Anthropic / Gemini<br/>+ mock provider"]
    EMB["Embedding model"]

    UI -->|REST + SSE| API
    SDK -->|/v1/chat/completions| GW
    AG --> RAG
    AG --> GW
    GW --> P
    GW -->|logs| DB
    RAG --> DB
    RAG --> EMB
    ING --> EMB
    ING --> DB
    AG -->|run state| DB
```

The backend is a **modular monolith**: one deployable service with strict module boundaries. The agent uses the gateway and RAG through internal interfaces, so either could be extracted later.

The browser connects directly to FastAPI for SSE, which avoids serverless duration limits on long streams.

| Layer | Technology |
|---|---|
| Frontend | Next.js App Router, TypeScript, Tailwind CSS |
| Backend | Python, FastAPI, Pydantic, httpx |
| Data | PostgreSQL with `pgvector` and built-in full-text search |
| Hosting | Vercel, Render or Railway, Neon or Supabase, Docker |

## 3. LLM gateway

### 3.1 Request flow

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant A as Provider A
    participant B as Provider B

    C->>G: POST /v1/chat/completions (stream)
    G->>G: Validate, check breaker and rate budget
    G-->>C: trying_provider (A)
    G->>A: Stream request
    Note over G,A: No token before the deadline
    G-->>C: watchdog_timeout
    G->>A: Cancel
    G-->>C: switching_provider (B)
    G->>B: Stream request
    B-->>G: Tokens
    G-->>C: streaming + tokens
    G-->>C: done
    G->>G: Log request and attempts
```

### 3.2 Provider adapters

Each adapter translates the common request to its provider's format, normalises streamed chunks and usage, and maps failures to a shared error type. Adapters contain no retry or routing logic.

The **mock provider** implements the same interface and can return chosen errors, stall before or after the first token, or disconnect. It powers automated tests, the "Simulate Failure" control and repeatable benchmarks. Its failure mode and breaker state are kept per user, so one demo visitor cannot affect another. In production it is hidden once a real provider is configured.

Anthropic signs its hidden reasoning together with everything before it, and rejects it if that part changes. Instructions added later in a conversation are therefore sent in place, not moved to the top, and old reasoning is left out when the passages for a new question change the prompt.

The OpenAI adapter also serves any OpenAI-compatible server, such as vLLM or Ollama, as the `local` provider.

### 3.3 Error policy

There are no same-provider retries, including after a watchdog timeout. Each provider is attempted at most once per request. Retrying a stalled provider could cost the user another full deadline, while switching gives a faster and more predictable recovery.

| Failure | Action for this request | Effect on provider state |
|---|---|---|
| 400, malformed request, or one that cannot be written as JSON | Return to client immediately | None |
| 400, context length exceeded | Try a provider with a larger context window; return 503 if there is none | None |
| 401 / 403, or model not found | Try next provider | Mark `misconfigured`; log an error; skip until config changes or restart |
| 429, or a spend limit set by the owner | Try next provider | Cool down for `Retry-After`, or a default period |
| Tools offered to a model that cannot use them | Skip to next provider | None |
| 5xx, connection error | Try next provider | Count as circuit breaker failure |
| Watchdog timeout | Cancel, then try next provider | Count as circuit breaker failure |
| Empty answer | Try next provider | None, because an unusual prompt can cause it |
| Client disconnects | Cancel upstream call | None |
| No provider left | Return 503 with an attempt summary | None |

An overall request deadline, 90s by default, caps the total time spent across all attempts.

### 3.4 Silent-stream watchdog

Two deadlines apply, both configurable per model:

- **First token:** default 10s. Reasoning models may need longer.
- **Between tokens:** default 10s, reset by each chunk that shows progress.

Text, tool-call fragments and **hidden reasoning** count as progress. Reasoning is never forwarded to the client, but it proves that the provider is working. Keep-alive messages and usage reports do not count.

Adapters ask Anthropic and Gemini for reasoning summaries for this purpose. OpenAI's Chat Completions stream does not appear to expose reasoning, so the default OpenAI model runs with reasoning turned off.

### 3.5 Failover after partial output

A second provider cannot reliably continue the first provider's text, so behaviour depends on what the client has already received:

| Situation | Behaviour |
|---|---|
| No token sent | Switch provider; the answer is unaffected |
| Tokens sent, client opted into SafeRoute events | Send `stream_reset`; client clears the partial answer; restart on next provider |
| Tokens sent, standard OpenAI client | End with an explicit error, because the client cannot interpret a reset |

### 3.6 Status events

Clients opt in with `X-SafeRoute-Events: true`. Without it, the stream contains only OpenAI-compatible chunks, so existing SDKs keep working.

Status events: `trying_provider`, `watchdog_timeout`, `switching_provider`, `stream_reset`, `streaming`, `done`, `failed`. When documents are used, `sources` arrives before the answer and `citations` after it.

```text
event: status
data: {"type":"switching_provider","from":"openai","to":"anthropic","reason":"watchdog_timeout"}
```

### 3.7 Circuit breaker

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: 5 failures within 60s
    Open --> HalfOpen: after 30s
    HalfOpen --> Closed: probe succeeds
    HalfOpen --> Open: probe fails
```

Half-Open permits one probe at a time, so recovering providers are not flooded.

### 3.8 Rate-limit buffer

Each provider has request-per-minute and token-per-minute budgets set at 85% of its real limits. The gateway reserves estimated tokens before a call and corrects the figure from reported usage afterwards. A provider without budget is skipped. Real limits differ by account, so they must be set in `PROVIDER_LIMITS`; a provider without an entry has no buffer.

### 3.9 State and scaling

Breaker and budget state is held in memory behind a `StateStore` interface. **v1 therefore runs a single worker process.** State resets on restart. Running several workers requires a shared implementation, such as Redis with atomic updates.

## 4. Hybrid RAG pipeline

### 4.1 Ingestion

```mermaid
flowchart LR
    U["Upload<br/>PDF / Markdown"] --> E["Extract text<br/>+ page numbers"] --> C["Chunk"] --> M["Embed"] --> S[("Store")]
```

- Status is saved as `queued → processing → ready` or `failed`, with an error message.
- Chunks follow headings and paragraphs, targeting about 500 tokens with a 50-token overlap.
- Each chunk keeps its page, heading and character offsets for citations.
- A content hash prevents duplicate ingestion.
- Each PDF is read in a separate process, limited to 60 seconds and 256 MB. A hostile file can only end that process, and its document is marked `failed`.
- The number of attempts is saved. A document that ends the server three times is marked `failed` instead of being tried again.
- One worker processes the queue. It takes turns between users, so a large batch does not hold up everyone else.
- Each user can store 25 documents. Each document is limited to 10 MB, 500 pages, 1,000,000 characters and 2,000 chunks.
- Scanned PDFs without a text layer are rejected in v1, as there is no OCR.

### 4.2 Retrieval

```mermaid
flowchart LR
    Q["Query"] --> D["Dense: pgvector<br/>top 20"]
    Q --> K["Keyword: full-text<br/>top 20"]
    D --> R["RRF"]
    K --> R
    R --> T["Top 5 + citations"]
```

Results are merged with Reciprocal Rank Fusion:

```text
score(d) = Σ 1 / (k + rank_i(d)),  k = 60
```

RRF uses ranks rather than raw scores, so cosine distance and text-search scores do not need to be normalised.

**Design notes**

- PostgreSQL's `ts_rank` is **not BM25**: it has no corpus-wide term rarity weighting. This design describes it as full-text search. A BM25 extension is a possible upgrade.
- Each chunk has two full-text columns: `search_vector_en` (`english`) for ordinary prose, and `search_vector_simple` (`simple`), which avoids stemming and helps preserve identifiers. Both are generated from `text`.
- A chunk matches if either column matches. Its keyword score is the higher of the two, plus one point for each exact identifier it contains, because `ts_rank` ignores how rare a term is. This gives **one** keyword ranking, so keyword search is not counted twice in RRF.
- PostgreSQL's parser splits codes such as `ERR-4012`, so identifiers in the query are matched as phrases.
- Vector search is an **exact scan of the user's own chunks**. HNSW filters by user only after walking the shared index, and pgvector 0.6 cannot continue the scan: in a forced test it returned 2 of 20 rows. The upload limits keep the scan affordable, at about 190 ms for a user's maximum of 50,000 chunks on a development machine.
- Embeddings use `BAAI/bge-small-en-v1.5` (384 dimensions), which runs inside the API process. It needs no key and adds no cost or outside dependency. OpenAI `text-embedding-3` models can be used instead, after re-embedding.
- There is no reranker. See section 13.
- Queries must use the same embedding model as the stored chunks. Embeddings **cannot fail over between providers**; if embedding fails, retrieval degrades to keyword-only and reports it.

### 4.3 Citations

The model receives chunks with numbered labels and cites them as `[1]`. The backend checks that each label refers to a supplied chunk and removes any that do not. Code and indexes such as `a[1]` or `my_list[1]` are left alone. This proves the source exists, not that it supports the claim.

### 4.4 Evaluation

A versioned set of labelled queries covers semantic questions, exact identifiers and mixed queries. The script compares vector-only, keyword-only and hybrid retrieval using **Recall@K** and **MRR**, reported overall and per category. Results are published even where hybrid does not win.

On the first set (62 queries, 11 synthetic documents), hybrid had the best overall Recall@3, Recall@5 and MRR. Vector-only was better on paraphrased questions, and keyword-only ranked mixed queries better.

## 5. Agent orchestrator

### 5.1 Run states

```mermaid
stateDiagram-v2
    [*] --> Running
    Running --> AwaitingApproval: side-effect tool requested
    AwaitingApproval --> Running: approved or rejected
    AwaitingApproval --> Expired: approval times out
    Running --> Completed
    Running --> Failed: error or limit reached
    Completed --> [*]
    Failed --> [*]
    Expired --> [*]
```

The loop calls the model, validates the requested tool call, executes or pauses, saves the result and repeats. State is saved after every step, so a paused run survives a restart. A rejection is returned to the model as a tool result, letting it change course.

Each step, its events and the new state are saved in one transaction. A token stored with the run ensures that if two executors overlap, only the newer one can save. Approvals expire after 24 hours.

### 5.2 Tools and approval

| Tool | Type | Approval |
|---|---|---|
| `search_documents` | Read-only | No |
| `get_document_section` | Read-only | No |
| `send_email` (simulated) | Side effect | **Yes** |

- The approval rule belongs to the tool definition in code. The model cannot change it.
- Approval applies to the **exact stored arguments** shown to the user.
- Approve and reject use an atomic state change, so a double click cannot approve twice.
- Each side effect carries an idempotency key to guard against repeat execution after a crash.

### 5.3 Guardrails

- Limits per run: 8 model turns, 60,000 tokens, $0.25 and 180s of active time. Waiting for approval does not count.
- Pydantic validation of every tool argument.
- Retrieved text is treated as untrusted data. Prompt injection cannot be fully prevented, so the approval gate is the main protection against harmful actions.

## 6. Data model

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    DOCUMENTS ||--o{ CHUNKS : contains
    USERS ||--o{ AGENT_RUNS : starts
    AGENT_RUNS ||--o{ AGENT_STEPS : records
    AGENT_RUNS ||--o{ APPROVALS : requests
    AGENT_RUNS ||--o{ LLM_REQUESTS : makes
    LLM_REQUESTS ||--o{ PROVIDER_ATTEMPTS : tries
```

| Table | Key fields |
|---|---|
| `users` | `id`, `email`, `password_hash`, `is_guest`, `created_at` |
| `documents` | `id`, `user_id`, `filename`, `content_hash`, `status`, `error`, `attempts` |
| `chunks` | `id`, `document_id`, `text`, `page`, `heading`, `offsets`, `embedding`, `search_vector_en`, `search_vector_simple` |
| `llm_requests` | `id`, `user_id`, `run_id` (nullable), `status`, `final_provider`, `latency_ms`, `first_token_ms`, `cost_usd` |
| `provider_attempts` | `id`, `request_id`, `position`, `provider`, `model`, `outcome`, `fallback_reason`, `latency_ms`, `tokens_in`, `tokens_out` |
| `agent_runs` | `id`, `user_id`, `status`, `state`, `limits` |
| `agent_steps` | `id`, `run_id`, `position`, `type`, `input`, `output`, `latency_ms` |
| `agent_events` | `run_id`, `seq`, `type`, `data` |
| `approvals` | `id`, `run_id`, `tool`, `arguments`, `status`, `idempotency_key`, `expires_at`, `decided_by`, `decided_at` |
| `simulated_emails` | `id`, `run_id`, `idempotency_key`, `recipient`, `subject`, `body` |

Requests and attempts are separate tables so that the full failover chain can be queried. GIN indexes cover `search_vector_en` and `search_vector_simple`. There is deliberately no HNSW index (section 4.2).

## 7. API surface

| Method and path | Purpose |
|---|---|
| `GET /healthz` | Service and database check |
| `POST /api/auth/guest`, `/register`, `/login` | Start a session |
| `GET /api/auth/me` | Current user |
| `POST /v1/chat/completions` | OpenAI-compatible chat |
| `GET /api/providers/health` | Breaker state, budget and recent latency |
| `POST /api/providers/mock/failure` | Set the mock provider's failure mode |
| `GET /api/metrics` | Latency, cost and fallback summaries |
| `POST /api/documents` | Upload a document |
| `POST /api/documents/samples` | Load the bundled sample documents |
| `GET /api/documents` | List the user's documents |
| `GET /api/documents/{id}` | Document details and ingestion status |
| `DELETE /api/documents/{id}` | Delete a document and its chunks |
| `POST /api/retrieval/compare` | Vector, keyword and hybrid results side by side |
| `POST /api/runs` | Start an agent run |
| `GET /api/runs` | List the user's runs |
| `GET /api/runs/{id}` | Run status, steps and pending approval, for page reloads |
| `GET /api/runs/{id}/events` | Live run events over SSE |
| `POST /api/approvals/{id}` | Approve or reject |

Run events have sequential IDs and are stored, so clients can reconnect with `Last-Event-ID`.

## 8. Security and observability

**Security**

- Provider keys exist only in backend environment variables.
- **Sign-in is built in.** Visitors start as guests and can register with an email and password, keeping their work. Passwords are hashed with scrypt, and sessions are signed tokens that last 7 days. There is no email verification or password reset.
- Tokens are kept in `localStorage`, so a script injection flaw could read them. Model output never renders raw HTML or images.
- Every document, run and approval query is filtered by user. Another user's item returns 404. If a session ends, the interface does not repeat an upload or decision under a different account.
- The public demo has per-IP limits (120 requests and 15 AI requests a minute), file size limits and synthetic sample documents. Visitors can also upload their own files.
- **The daily spend cap is $2 across all users.** It is soft: requests already running can pass it, and an agent run is checked only when it starts. It covers model calls only: OpenAI embeddings, if turned on, are not counted. Hard limits should also be set with each provider.
- The Docker image runs in production mode by default, which refuses to start with the development signing secret.
- "Simulate Failure" affects only the mock provider.
- Prompts and responses are not logged by default; metadata is.

**Observability**

- One request ID links the client response, logs and attempt records.
- Metrics: p50/p95 latency, time to first token, fallback rate by reason, breaker state, tokens and cost.
- Costs are estimates from a versioned price table.

## 9. Deployment

This is the intended setup. No image has been built and nothing has been deployed yet.

| Component | Host | Note |
|---|---|---|
| Frontend | Vercel | Calls the API through a configured base URL |
| Backend | Render or Railway | Docker image, one worker, proxy buffering disabled for SSE |
| Database | Neon or Supabase | Must support `pgvector`; schema managed by migrations |

Hosts that sleep when idle add a cold start, so benchmarks must be taken on a warm service. Docker Compose provides the local environment.

## 10. Testing

- **Unit:** error mapping, breaker transitions, rate budgets and RRF, using a controllable clock.
- **Failure injection:** each row of the error policy table, stalls before and after the first token, and client disconnects.
- **Contract:** provider streams replayed through each adapter. The fixtures are written from provider documentation, and should be replaced with recordings once keys exist.
- **Integration:** ingestion, retrieval, and an agent run paused and resumed across a restart.
- **End to end:** one user's session through the wired application, including a restart during approval.
- **Safety:** double approval, altered arguments and prompt injection inside documents.

## 11. Key decisions

| Decision | Reason | Trade-off |
|---|---|---|
| Modular monolith | Simple to build, deploy and debug | Modules scale together |
| PostgreSQL for everything | One datastore for vectors, text, logs and state | Less specialised than a dedicated search engine |
| RRF | No score normalisation or training | Ignores how strong each match is |
| Restart after mid-stream failure | Avoids joining two models' text | User sees a restart; tokens are paid for twice |
| In-memory gateway state | Fast, with no extra infrastructure | Limited to one worker |
| Exact vector scan | Correct results with per-user filtering | Cost grows with each user's chunks |
| Local embedding model | No key, cost or outside dependency | A small English model, using the API server's memory |
| Built-in authentication | No outside account needed; guests can try the demo at once | No password reset or email verification |
| Custom agent loop | Clear control over pausing and approval | More code to maintain than a framework |

## 12. Build phases

The code for all four phases is written. Still open: the first deployment, live provider tests and the public demo.

| Phase | Deliverable | Done when |
|---|---|---|
| 1 | Gateway, mock provider, SSE events, health page, first deployment | Every injected failure recovers or fails explicitly |
| 2 | Ingestion, hybrid retrieval, citations, Retrieval Inspector | Evaluation report compares all three methods |
| 3 | Agent, approvals, Run Viewer | A paused run survives a restart, and no side effect runs unapproved |
| 4 | Auth, dashboard polish, benchmarks, README | Public demo and measured results are published |

## 13. Open questions

**Decided during implementation**

| Question | Decision |
|---|---|
| Embedding model | `bge-small-en-v1.5`, 384 dimensions, run locally |
| Reranker | Not added. Hybrid Recall@1 (0.702) is well below Recall@5 (0.952), so one could help, but this has not been tested |
| Authentication | Built in: guest sessions, then email and password |
| Daily spend cap | $2, configurable |

**Still open**

1. Do the adapters work against the live provider APIs? One plain and one tool request per provider would answer this.
2. Should keyword matches count for less in RRF on paraphrased questions? Any change needs a separate query set, so that it is not tuned on the test data.
3. Should a request too long for every provider return 400 instead of 503? OpenAI SDKs retry a 503, which cannot help here.
4. How many proxies does the host place in front of the API? The per-IP limits depend on it.
