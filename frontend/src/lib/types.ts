/** The backend's HTTP contract. Field names match the JSON exactly. */

export interface User {
  id: string;
  email: string | null;
  is_guest: boolean;
}

export interface AuthResponse {
  token: string;
  user: User;
}

export type AttemptOutcome = "succeeded" | "failed" | "skipped" | "cancelled";

export interface Attempt {
  provider: string;
  model?: string;
  outcome: AttemptOutcome;
  reason: string | null;
  latency_ms: number;
}

export type GatewayStatus =
  | { type: "trying_provider"; provider: string; model: string; attempt: number }
  | {
      type: "watchdog_timeout";
      provider: string;
      phase: "first_token" | "inter_token";
      timeout_s: number;
    }
  | { type: "switching_provider"; from: string; to: string; reason: string }
  | { type: "stream_reset"; reason: string }
  | { type: "streaming"; provider: string; model: string }
  | GatewayDone
  | { type: "failed"; message: string; kind: string; attempts: Attempt[] };

export interface GatewayDone {
  type: "done";
  provider: string;
  model: string;
  latency_ms: number;
  first_token_ms: number | null;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  request_id: string;
  attempts: Attempt[];
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  filename: string;
  text: string;
  page: number | null;
  heading: string | null;
  char_start: number;
  char_end: number;
  score: number;
  vector_rank: number | null;
  keyword_rank: number | null;
}

export interface Citation {
  label: number;
  chunk_id: string;
  document_id: string;
  filename: string;
  page: number | null;
  heading: string | null;
  text: string;
  char_start: number;
  char_end: number;
}

export interface SourcesEvent {
  chunks: RetrievedChunk[];
  degraded: boolean;
  degraded_reason: string | null;
}

export interface CitationsEvent {
  text: string;
  citations: Citation[];
  removed_labels: number[];
}

export type RetrievalMode = "vector" | "keyword" | "hybrid";

export interface RetrievalResult {
  mode: RetrievalMode;
  chunks: RetrievedChunk[];
  degraded: boolean;
  degraded_reason: string | null;
  latency_ms: number;
}

export interface RetrievalComparison {
  query: string;
  vector: RetrievalResult;
  keyword: RetrievalResult;
  hybrid: RetrievalResult;
}

export type DocumentStatus = "queued" | "processing" | "ready" | "failed";

export interface DocumentInfo {
  id: string;
  filename: string;
  content_type: string;
  byte_size: number;
  status: DocumentStatus;
  error: string | null;
  page_count: number | null;
  chunk_count: number | null;
  created_at: string;
}

export type RunStatus = "running" | "awaiting_approval" | "completed" | "failed" | "expired";

export interface RunStep {
  position: number;
  type: "llm" | "tool" | "approval";
  name: string | null;
  input: unknown;
  output: unknown;
  status: string;
  latency_ms: number | null;
  created_at: string;
}

export interface Approval {
  id: string;
  tool: string;
  arguments: unknown;
  expires_at: string;
  status: "pending" | "approved" | "rejected" | "expired";
}

export interface RunSummary {
  id: string;
  task: string;
  status: RunStatus;
  created_at: string;
  updated_at: string;
  tokens_used?: number;
  cost_usd?: number;
  active_ms?: number;
}

export interface Run extends RunSummary {
  result: string | null;
  citations: Citation[] | null;
  error: string | null;
  tokens_used: number;
  cost_usd: number;
  active_ms: number;
  limits: Record<string, number>;
  steps: RunStep[];
  pending_approval: Approval | null;
  last_event_seq: number;
}

export const FAILURE_MODES = [
  "none",
  "bad_request",
  "auth",
  "rate_limited",
  "server_error",
  "connection",
  "stall_first_token",
  "stall_mid_stream",
  "disconnect_mid_stream",
] as const;
export type FailureMode = (typeof FAILURE_MODES)[number];

export interface Budget {
  used: number;
  limit: number | null;
}

export interface ProviderHealth {
  name: string;
  model: string;
  state: "closed" | "open" | "half_open";
  misconfigured: boolean;
  cooldown_s: number;
  failures_in_window: number;
  open_remaining_s: number;
  rpm: Budget;
  tpm: Budget;
  p50_ms: number | null;
  p95_ms: number | null;
  requests_24h: number;
  success_rate_24h: number | null;
}

export interface HealthResponse {
  providers: ProviderHealth[];
  mock_failure: FailureMode | null;
}

export interface TimeBucket {
  bucket: string;
  requests: number;
  failed: number;
  p50_ms: number | null;
  p95_ms: number | null;
  cost_usd: number;
}

export interface RequestRecord {
  id: string;
  created_at: string;
  status: "succeeded" | "failed" | "cancelled";
  final_provider: string | null;
  final_model: string | null;
  latency_ms: number;
  first_token_ms: number | null;
  tokens_in: number;
  tokens_out: number;
  cost_usd: number;
  error_kind: string | null;
  attempts: Attempt[];
}

export interface Metrics {
  scope: "user";
  totals: {
    requests: number;
    succeeded: number;
    failed: number;
    cancelled: number;
    fallback_requests: number;
    tokens_in: number;
    tokens_out: number;
    cost_usd: number;
  };
  latency: {
    p50_ms: number | null;
    p95_ms: number | null;
    first_token_p50_ms: number | null;
    first_token_p95_ms: number | null;
  };
  fallback_reasons: { reason: string; count: number }[];
  providers: {
    provider: string;
    attempts: number;
    succeeded: number;
    p50_ms: number | null;
    p95_ms: number | null;
    cost_usd: number;
  }[];
  timeseries: TimeBucket[];
  recent: RequestRecord[];
}
