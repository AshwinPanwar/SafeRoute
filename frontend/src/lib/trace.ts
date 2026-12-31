import { formatMs, reasonLabel } from "./format";
import type { Attempt, GatewayDone, GatewayStatus } from "./types";

export type HopState = "trying" | "streaming" | Attempt["outcome"];

export interface Hop {
  provider: string;
  model?: string;
  state: HopState;
  reason: string | null;
  /** The watchdog's own account, which is more precise than the final reason code. */
  detail?: string;
  latencyMs?: number;
}

/** The route one gateway request took through its providers. */
export interface Trace {
  hops: Hop[];
  resets: number;
  done: GatewayDone | null;
  failure: string | null;
  /** Set when the stream ended without a final status from the gateway. */
  ended: "failed" | "cancelled" | null;
}

export const EMPTY_TRACE: Trace = { hops: [], resets: 0, done: null, failure: null, ended: null };

const isLive = (hop: Hop) => hop.state === "trying" || hop.state === "streaming";

function updateLast(hops: Hop[], provider: string, change: Partial<Hop>): Hop[] | null {
  const index = hops.findLastIndex((hop) => hop.provider === provider);
  if (index === -1) return null;
  return hops.map((hop, i) => (i === index ? { ...hop, ...change } : hop));
}

/** The final attempts list is authoritative, and includes skipped providers never announced live. */
function settle(live: Hop[], attempts: Attempt[]): Hop[] {
  if (attempts.length === 0) return live;
  return attempts.map((attempt) => {
    const seen = live.findLast((hop) => hop.provider === attempt.provider);
    return {
      provider: attempt.provider,
      model: attempt.model ?? seen?.model,
      state: attempt.outcome,
      reason: attempt.reason,
      detail: attempt.reason === "watchdog_timeout" ? seen?.detail : undefined,
      latencyMs: attempt.latency_ms,
    };
  });
}

export function applyStatus(trace: Trace, status: GatewayStatus): Trace {
  const { hops } = trace;
  switch (status.type) {
    case "trying_provider":
      return {
        ...trace,
        hops: [...hops, { provider: status.provider, model: status.model, state: "trying", reason: null }],
      };
    case "watchdog_timeout": {
      const detail =
        status.phase === "first_token"
          ? `No first token within ${status.timeout_s}s`
          : `Stream stalled for ${status.timeout_s}s`;
      const change = { state: "failed", reason: "watchdog_timeout", detail } as const;
      return { ...trace, hops: updateLast(hops, status.provider, change) ?? hops };
    }
    case "switching_provider": {
      const live = hops.findLast((hop) => hop.provider === status.from);
      if (!live) {
        return {
          ...trace,
          hops: [...hops, { provider: status.from, state: "skipped", reason: status.reason }],
        };
      }
      if (!isLive(live)) return trace;
      return {
        ...trace,
        hops: updateLast(hops, status.from, { state: "failed", reason: status.reason }) ?? hops,
      };
    }
    case "stream_reset":
      return { ...trace, resets: trace.resets + 1 };
    case "streaming":
      return {
        ...trace,
        hops:
          updateLast(hops, status.provider, { state: "streaming", model: status.model }) ??
          [...hops, { provider: status.provider, model: status.model, state: "streaming", reason: null }],
      };
    case "done":
      return { ...trace, done: status, hops: settle(hops, status.attempts) };
    case "failed":
      return { ...trace, failure: status.message, hops: settle(endLive(hops, "failed"), status.attempts) };
  }
}

function endLive(hops: Hop[], state: "failed" | "cancelled"): Hop[] {
  return hops.map((hop) => (isLive(hop) ? { ...hop, state } : hop));
}

/** Ends a trace whose stream stopped without a final status, so nothing keeps looking active. */
export function closeTrace(trace: Trace, state: "failed" | "cancelled"): Trace {
  return { ...trace, ended: state, hops: endLive(trace.hops, state) };
}

/** One sentence for screen readers and the card's heading. */
export function describeTrace(trace: Trace): string {
  if (trace.done) {
    const { provider, latency_ms, attempts } = trace.done;
    const detours = attempts.filter((attempt) => attempt.outcome !== "succeeded").length;
    const via = detours === 0 ? "" : ` after ${detours} ${detours === 1 ? "detour" : "detours"}`;
    return `Answered by ${provider}${via} in ${formatMs(latency_ms)}`;
  }
  const last = trace.hops.at(-1);
  // A malformed request stops at the first provider, because every other one would refuse it too.
  if (trace.failure) return last?.reason === "bad_request" ? "The request was refused" : "No provider could answer";
  if (!last) {
    if (trace.ended === "failed") return "Ended before reaching a provider";
    if (trace.ended === "cancelled") return "Stopped before reaching a provider";
    return "Contacting the gateway";
  }
  switch (last.state) {
    case "trying":
      return `Waiting for ${last.provider}`;
    case "streaming":
      return `Streaming from ${last.provider}`;
    case "cancelled":
      return `Stopped while using ${last.provider}`;
    case "skipped":
      return `Skipped ${last.provider}: ${reasonLabel(last.reason)}`;
    default:
      return `${last.provider} failed: ${last.detail ?? reasonLabel(last.reason)}`;
  }
}

export function isMockProvider(provider: string | null | undefined): boolean {
  return provider?.startsWith("mock-") ?? false;
}
