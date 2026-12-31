import { ApiError, errorMessage, stream } from "./api";
import { onAccountSwitch } from "./session";
import { applyStatus, closeTrace, EMPTY_TRACE, type Trace } from "./trace";
import type { CitationsEvent, GatewayStatus, SourcesEvent } from "./types";
import type { SSEEvent } from "./sse";

export interface Turn {
  id: number;
  prompt: string;
  useDocuments: boolean;
  status: "streaming" | "done" | "failed" | "stopped";
  text: string;
  trace: Trace;
  startedAt: number;
  sources: SourcesEvent | null;
  citations: CitationsEvent | null;
  /** Why the provider stopped before the answer was whole. */
  cutOff: "length" | "content_filter" | null;
  error: string | null;
}

export interface ChatOptions {
  useDocuments: boolean;
  /** Null uses the configured provider order. */
  startWith: string | null;
}

interface WireMessage {
  role: "user" | "assistant";
  content: string;
}

// Longer than the backend's 90s request deadline, so the gateway always gets to explain first.
const IDLE_TIMEOUT_MS = 120_000;
const FLUSH_MS = 40;

export function newTurn(id: number, prompt: string, useDocuments: boolean): Turn {
  return {
    id,
    prompt,
    useDocuments,
    status: "streaming",
    text: "",
    trace: EMPTY_TRACE,
    startedAt: Date.now(),
    sources: null,
    citations: null,
    cutOff: null,
    error: null,
  };
}

/** Turns without an answer are left out, because providers expect user and assistant to alternate. */
export function buildHistory(turns: Turn[], prompt: string): WireMessage[] {
  const answered = turns.filter((turn) => turn.status !== "failed" && turn.text.trim() !== "");
  return [
    ...answered.flatMap((turn): WireMessage[] => [
      { role: "user", content: turn.prompt },
      { role: "assistant", content: turn.text },
    ]),
    { role: "user", content: prompt },
  ];
}

interface ChunkFrame {
  choices?: { delta?: { content?: string | null }; finish_reason?: string | null }[];
  error?: { message?: string };
}

export function applyFrame(turn: Turn, frame: SSEEvent): Turn {
  if (frame.data === "[DONE]") {
    return turn.status === "streaming" ? { ...turn, status: "done" } : turn;
  }
  const data: unknown = JSON.parse(frame.data);
  if (frame.event === "status") {
    const status = data as GatewayStatus;
    const next = { ...turn, trace: applyStatus(turn.trace, status) };
    if (status.type === "stream_reset") return { ...next, text: "", cutOff: null };
    if (status.type === "failed") return { ...next, status: "failed", error: status.message };
    return next;
  }
  if (frame.event === "sources") return { ...turn, sources: data as SourcesEvent };
  if (frame.event === "citations") {
    const citations = data as CitationsEvent;
    return { ...turn, citations, text: citations.text };
  }
  if (frame.event !== "message") return turn;

  const chunk = data as ChunkFrame;
  if (chunk.error) {
    return { ...turn, status: "failed", error: chunk.error.message ?? "The stream ended with an error." };
  }
  const choice = chunk.choices?.[0];
  const text = choice?.delta?.content;
  const reason = choice?.finish_reason;
  const next = text ? { ...turn, text: turn.text + text } : turn;
  return reason === "length" || reason === "content_filter" ? { ...next, cutOff: reason } : next;
}

/** Runs one request and reports every change. Never rejects: failures become part of the turn. */
export async function runTurn(
  turn: Turn,
  messages: WireMessage[],
  options: ChatOptions,
  signal: AbortSignal,
  onChange: (turn: Turn) => void,
): Promise<void> {
  const update = (next: Turn) => {
    turn = next;
    onChange(turn);
  };
  try {
    const frames = stream(
      "/v1/chat/completions",
      {
        method: "POST",
        headers: { "X-SafeRoute-Events": "true", Accept: "text/event-stream" },
        body: JSON.stringify({
          model: options.startWith ?? "auto",
          stream: true,
          messages,
          saferoute: { use_documents: options.useDocuments, document_ids: null },
        }),
        signal,
      },
      IDLE_TIMEOUT_MS,
    );
    for await (const frame of frames) update(applyFrame(turn, frame));
    if (turn.status === "streaming") {
      throw new ApiError("The connection closed before the answer was complete.", 0, "truncated");
    }
  } catch (error) {
    if (signal.aborted) {
      update({ ...turn, status: "stopped", trace: closeTrace(turn.trace, "cancelled") });
    } else {
      update({
        ...turn,
        status: "failed",
        error: errorMessage(error),
        trace: closeTrace(turn.trace, "failed"),
      });
    }
  }
}

/**
 * The conversation lives outside React so that it survives navigation: a reader can check the
 * health page while an answer streams, and come back to it.
 */
class ChatStore {
  private turns: Turn[] = [];
  private listeners = new Set<() => void>();
  private controller: AbortController | null = null;
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  private nextId = 1;

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  getSnapshot = () => this.turns;

  send(prompt: string, options: ChatOptions) {
    if (this.controller) return;
    const messages = buildHistory(this.turns, prompt);
    const turn = newTurn(this.nextId++, prompt, options.useDocuments);
    const controller = new AbortController();
    this.controller = controller;
    this.turns = [...this.turns, turn];
    this.publish();

    void runTurn(turn, messages, options, controller.signal, (next) => {
      this.turns = this.turns.map((existing) => (existing.id === next.id ? next : existing));
      this.scheduleFlush();
    }).finally(() => {
      if (this.controller === controller) this.controller = null;
      this.publish();
    });
  }

  stop = () => this.controller?.abort();

  clear = () => {
    this.stop();
    this.controller = null;
    this.turns = [];
    this.publish();
  };

  /** Groups tokens, so a fast provider does not re-parse the Markdown for each one. */
  private scheduleFlush() {
    this.flushTimer ??= setTimeout(() => this.publish(), FLUSH_MS);
  }

  private publish() {
    if (this.flushTimer) clearTimeout(this.flushTimer);
    this.flushTimer = null;
    this.listeners.forEach((listener) => listener());
  }
}

export const chatStore = new ChatStore();
onAccountSwitch(chatStore.clear);
