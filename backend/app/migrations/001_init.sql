CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE users (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    email text UNIQUE,                -- NULL for guest users
    password_hash text,
    is_guest boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    filename text NOT NULL,
    content_type text NOT NULL,
    byte_size bigint NOT NULL,
    content_hash text NOT NULL,
    status text NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    error text,
    page_count int,
    chunk_count int NOT NULL DEFAULT 0,
    -- Source bytes let a queued document be processed after a restart. Cleared once ready.
    source bytea,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (user_id, content_hash)
);
CREATE INDEX documents_pending ON documents (created_at) WHERE status IN ('queued', 'processing');

CREATE TABLE chunks (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position int NOT NULL,
    text text NOT NULL,
    page int,
    heading text,
    char_start int NOT NULL,
    char_end int NOT NULL,
    token_count int NOT NULL,
    embedding vector(384) NOT NULL,
    embedding_model text NOT NULL,
    search_vector_en tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
    search_vector_simple tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
    UNIQUE (document_id, position)
);
-- No HNSW index on purpose: vector search scans one user's chunks exactly (see rag/service.py), so
-- an approximate index would slow inserts and never be read.
CREATE INDEX chunks_search_en ON chunks USING gin (search_vector_en);
CREATE INDEX chunks_search_simple ON chunks USING gin (search_vector_simple);

CREATE TABLE agent_runs (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id uuid NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    task text NOT NULL,
    status text NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'awaiting_approval', 'completed', 'failed', 'expired')),
    state jsonb NOT NULL DEFAULT '{}',   -- message history and counters needed to resume
    limits jsonb NOT NULL DEFAULT '{}',
    result text,
    citations jsonb NOT NULL DEFAULT '[]',
    error text,
    tokens_used int NOT NULL DEFAULT 0,
    cost_usd numeric(12, 6) NOT NULL DEFAULT 0,
    active_ms bigint NOT NULL DEFAULT 0, -- excludes time spent waiting for approval
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX agent_runs_user ON agent_runs (user_id, created_at DESC);

CREATE TABLE agent_steps (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    position int NOT NULL,
    type text NOT NULL CHECK (type IN ('llm', 'tool', 'approval')),
    name text,
    input jsonb,
    output jsonb,
    status text NOT NULL DEFAULT 'completed',
    latency_ms int,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (run_id, position)
);

CREATE TABLE agent_events (
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    seq int NOT NULL,                    -- the SSE event id, sequential within a run
    type text NOT NULL,
    data jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE approvals (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid NOT NULL REFERENCES agent_runs(id) ON DELETE CASCADE,
    tool text NOT NULL,
    tool_call_id text NOT NULL,
    arguments jsonb NOT NULL,            -- exactly what is shown and exactly what is executed
    status text NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'expired')),
    idempotency_key text NOT NULL UNIQUE,
    reason text,
    decided_by uuid REFERENCES users(id) ON DELETE SET NULL,
    decided_at timestamptz,
    expires_at timestamptz NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (run_id, tool_call_id)
);

-- `send_email` writes here instead of contacting a mail server.
CREATE TABLE simulated_emails (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    run_id uuid REFERENCES agent_runs(id) ON DELETE CASCADE,
    idempotency_key text NOT NULL UNIQUE,
    recipient text NOT NULL,
    subject text NOT NULL,
    body text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE llm_requests (
    id uuid PRIMARY KEY,                 -- also returned to clients as X-Request-ID
    user_id uuid REFERENCES users(id) ON DELETE SET NULL,
    run_id uuid REFERENCES agent_runs(id) ON DELETE SET NULL,
    requested_model text,
    status text NOT NULL CHECK (status IN ('succeeded', 'failed', 'cancelled')),
    error_kind text,
    final_provider text,
    final_model text,
    latency_ms int NOT NULL,
    first_token_ms int,
    tokens_in int NOT NULL DEFAULT 0,
    tokens_out int NOT NULL DEFAULT 0,
    cost_usd numeric(12, 6) NOT NULL DEFAULT 0,  -- estimate summed over all attempts
    created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX llm_requests_created ON llm_requests (created_at DESC);
CREATE INDEX llm_requests_user ON llm_requests (user_id, created_at DESC);

CREATE TABLE provider_attempts (
    id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id uuid NOT NULL REFERENCES llm_requests(id) ON DELETE CASCADE,
    position int NOT NULL,
    provider text NOT NULL,
    model text NOT NULL,
    outcome text NOT NULL,               -- 'succeeded', 'skipped', 'cancelled' or 'failed'
    fallback_reason text,                -- an ErrorKind or SkipReason value
    latency_ms int NOT NULL DEFAULT 0,
    first_token_ms int,
    tokens_in int NOT NULL DEFAULT 0,
    tokens_out int NOT NULL DEFAULT 0,
    usage_estimated boolean NOT NULL DEFAULT false,
    cost_usd numeric(12, 6) NOT NULL DEFAULT 0,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (request_id, position)
);
CREATE INDEX provider_attempts_provider ON provider_attempts (provider, created_at DESC);
