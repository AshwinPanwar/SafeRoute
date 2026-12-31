import { readSSE, type SSEEvent } from "./sse";
import { getSessionState, saveSession, type Session, type SessionState } from "./session";
import type {
  Approval,
  AuthResponse,
  DocumentInfo,
  FailureMode,
  HealthResponse,
  Metrics,
  RetrievalComparison,
  Run,
  RunSummary,
} from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(
    message: string,
    /** 0 means that no response arrived. */
    readonly status: number,
    readonly type: string,
    readonly requestId: string | null = null,
    readonly body: Record<string, unknown> = {},
  ) {
    super(message);
    this.name = "ApiError";
  }

  get unreachable() {
    return this.status === 0;
  }
}

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}

async function rawFetch(path: string, init: RequestInit, token?: string): Promise<Response> {
  const headers = new Headers(init.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  try {
    return await fetch(API_URL + path, { ...init, headers, cache: "no-store" });
  } catch (error) {
    if (isAbort(error)) throw error;
    throw new ApiError(`No response from the SafeRoute API at ${API_URL}.`, 0, "unreachable");
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: Record<string, unknown> = {};
  try {
    const json = (await response.json()) as { error?: Record<string, unknown> };
    body = json.error ?? {};
  } catch {
    // A proxy in front of the API can answer with HTML.
  }
  return new ApiError(
    typeof body.message === "string" ? body.message : `The API answered with HTTP ${response.status}.`,
    response.status,
    typeof body.type === "string" ? body.type : "http_error",
    response.headers.get("X-Request-ID"),
    body,
  );
}

let pendingGuest: Promise<Session> | null = null;

function createGuest(expired: SessionState["expired"]): Promise<Session> {
  // Shared by concurrent callers, so a page that loads three resources creates one guest.
  pendingGuest ??= (async () => {
    const before = getSessionState().session;
    const response = await rawFetch("/api/auth/guest", { method: "POST", body: "{}" });
    if (!response.ok) throw await toApiError(response);
    const auth = (await response.json()) as AuthResponse;
    // Somebody may have signed in while the guest was being created.
    const current = getSessionState().session;
    if (current && current.token !== before?.token) return current;
    saveSession(auth, { expired });
    return auth;
  })().finally(() => {
    pendingGuest = null;
  });
  return pendingGuest;
}

export async function ensureSession(): Promise<Session> {
  return getSessionState().session ?? createGuest(null);
}

/**
 * Sends an authenticated request. A 401 is recovered at most once, so an API that rejects every
 * token produces one visible error rather than a loop of new guests. A write is not repeated for
 * somebody else: one person's file or decision must not end up in another account.
 */
export async function request(path: string, init: RequestInit = {}): Promise<Response> {
  const session = await ensureSession();
  init.signal?.throwIfAborted();
  let response = await rawFetch(path, init, session.token);
  if (response.status === 401) {
    const current = getSessionState().session;
    // Another request or tab may already have replaced the rejected token.
    const next =
      current && current.token !== session.token
        ? current
        : await createGuest(session.user.is_guest ? "guest" : "account");
    const sameOwner = next.user.id === session.user.id || (next.user.is_guest && session.user.is_guest);
    if (!sameOwner && (init.method ?? "GET") !== "GET") {
      throw new ApiError("Your session ended, so this was not sent. Sign in and try again.", 401, "session_ended");
    }
    init.signal?.throwIfAborted();
    response = await rawFetch(path, init, next.token);
  }
  if (!response.ok) throw await toApiError(response);
  return response;
}

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  return (await (await request(path, init)).json()) as T;
}

function post(body: unknown, signal?: AbortSignal): RequestInit {
  return { method: "POST", body: JSON.stringify(body), signal };
}

export async function* stream(
  path: string,
  init: RequestInit,
  idleTimeoutMs: number,
  { onOpen, onBytes }: { onOpen?: () => void; onBytes?: () => void } = {},
): AsyncGenerator<SSEEvent, void, void> {
  const response = await request(path, init);
  if (!response.body) throw new ApiError("The API sent an empty stream.", 0, "empty_stream");
  onOpen?.();
  yield* readSSE(response.body, idleTimeoutMs, onBytes);
}

/** Registering keeps a guest's work. Logging in switches to the other account's work. */
export async function authenticate(mode: "register" | "login", email: string, password: string) {
  const guest = getSessionState().session;
  const upgrading = mode === "register" && guest?.user.is_guest;
  const response = await rawFetch(`/api/auth/${mode}`, post({ email, password }), upgrading ? guest.token : undefined);
  if (upgrading && response.status === 401) {
    await createGuest("guest");
    throw new ApiError(
      "Your guest session had ended, so its work cannot be kept. Submit again to create an account without it.",
      401,
      "session_ended",
    );
  }
  if (!response.ok) throw await toApiError(response);
  const auth = (await response.json()) as AuthResponse;
  saveSession(auth, { switched: auth.user.id !== guest?.user.id });
}

export async function signOut() {
  const response = await rawFetch("/api/auth/guest", { method: "POST", body: "{}" });
  if (!response.ok) throw await toApiError(response);
  saveSession((await response.json()) as AuthResponse, { switched: true });
}

export const api = {
  health: (signal?: AbortSignal) => json<HealthResponse>("/api/providers/health", { signal }),
  setFailure: (mode: FailureMode) =>
    json<{ mode: FailureMode }>("/api/providers/mock/failure", post({ mode })),
  metrics: (hours: number, signal?: AbortSignal) =>
    json<Metrics>(`/api/metrics?hours=${hours}`, { signal }),

  documents: async (signal?: AbortSignal) =>
    (await json<{ documents: DocumentInfo[] }>("/api/documents", { signal })).documents,
  uploadDocument: async (file: File) => {
    const body = new FormData();
    body.append("file", file);
    const response = await request("/api/documents", { method: "POST", body });
    return { document: (await response.json()) as DocumentInfo, duplicate: response.status === 200 };
  },
  loadSamples: () => json<{ documents: DocumentInfo[] }>("/api/documents/samples", post({})),
  deleteDocument: async (id: string) => {
    await request(`/api/documents/${id}`, { method: "DELETE" });
  },

  compare: (
    body: { query: string; top_k: number; document_ids?: string[] },
    signal?: AbortSignal,
  ) => json<RetrievalComparison>("/api/retrieval/compare", post(body, signal)),

  runs: async (signal?: AbortSignal) =>
    (await json<{ runs: RunSummary[] }>("/api/runs", { signal })).runs,
  run: (id: string, signal?: AbortSignal) =>
    json<Run>(`/api/runs/${encodeURIComponent(id)}`, { signal }),
  startRun: (task: string) => json<Run>("/api/runs", post({ task })),
  decide: (id: string, decision: "approve" | "reject", reason?: string) =>
    json<{ approval: Approval; run: Run }>(`/api/approvals/${id}`, post({ decision, reason })),
};
