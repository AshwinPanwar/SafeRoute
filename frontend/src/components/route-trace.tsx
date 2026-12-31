"use client";

import { useEffect, useState } from "react";
import { formatCost, formatCount, formatMs, reasonLabel } from "@/lib/format";
import { describeTrace, isMockProvider, type Hop, type HopState, type Trace } from "@/lib/trace";
import type { Attempt } from "@/lib/types";
import { SimulatedBadge } from "./ui";

const LABELS: Record<HopState, string> = {
  trying: "Trying",
  streaming: "Streaming",
  succeeded: "Answered",
  failed: "Failed",
  skipped: "Skipped",
  cancelled: "Cancelled",
};

const COLORS: Record<HopState, string> = {
  trying: "text-accent",
  streaming: "text-accent",
  succeeded: "text-good",
  failed: "text-bad",
  skipped: "text-muted",
  cancelled: "text-muted",
};

/** A stop on the route. Shape carries the state, so colour is never the only signal. */
function Stop({ state }: { state: HopState }) {
  return (
    <svg
      viewBox="0 0 16 16"
      width="16"
      height="16"
      aria-hidden="true"
      className={`shrink-0 ${COLORS[state]} ${state === "trying" ? "pulse" : ""}`}
    >
      <circle
        cx="8"
        cy="8"
        r="6"
        fill={state === "succeeded" || state === "streaming" ? "currentColor" : "var(--surface)"}
        stroke="currentColor"
        strokeWidth="2"
      />
      {state === "failed" && <path d="M5.5 5.5l5 5M10.5 5.5l-5 5" stroke="currentColor" strokeWidth="2" />}
      {(state === "skipped" || state === "cancelled") && <path d="M5 8h6" stroke="currentColor" strokeWidth="2" />}
      {state === "trying" && <circle cx="8" cy="8" r="2" fill="currentColor" />}
    </svg>
  );
}

/** Counts up while a provider is silent, which is what the watchdog is timing. */
function Elapsed() {
  const [start] = useState(() => Date.now());
  const [now, setNow] = useState(start);
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 100);
    return () => clearInterval(timer);
  }, []);
  return <span className="tabular-nums">{((now - start) / 1000).toFixed(1)} s</span>;
}

function HopRow({ hop, last }: { hop: Hop; last: boolean }) {
  return (
    <li className="relative flex gap-3 pb-3 last:pb-0">
      {!last && <span aria-hidden="true" className="absolute top-4 bottom-[-4px] left-[7px] w-0.5 bg-strong-line" />}
      <span className="relative mt-[3px]">
        <Stop state={hop.state} />
      </span>
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-baseline gap-x-2">
          <span className="font-semibold">{hop.provider}</span>
          {hop.model && hop.model !== hop.provider && (
            <span className="font-mono text-[13px] break-all text-muted">{hop.model}</span>
          )}
          <span className="ml-auto text-sm text-muted tabular-nums">
            {hop.state === "trying" ? <Elapsed /> : hop.latencyMs != null && hop.state !== "skipped" && formatMs(hop.latencyMs)}
          </span>
        </p>
        <p className={`text-sm ${COLORS[hop.state]}`}>
          {LABELS[hop.state]}
          {hop.state === "trying" && ", waiting for the first token"}
          {(hop.state === "failed" || hop.state === "skipped") && `: ${hop.detail ?? reasonLabel(hop.reason)}`}
        </p>
      </div>
    </li>
  );
}

/** The route a request took. It is drawn live, then settles into the final record. */
export function RouteTrace({ trace }: { trace: Trace }) {
  const { done, hops, resets } = trace;
  return (
    <div>
      {hops.length > 0 && (
        <ol aria-label="Providers tried">
          {hops.map((hop, i) => (
            <HopRow key={i} hop={hop} last={i === hops.length - 1} />
          ))}
        </ol>
      )}
      {resets > 0 && (done || trace.failure) && (
        <p className="mt-2 text-sm text-warn">
          A provider failed partway through, so its partial answer was cleared and the next one started again.
        </p>
      )}
      {done && (
        <dl className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t pt-2 text-sm">
          <Fact label="Total" value={formatMs(done.latency_ms)} />
          <Fact label="First token" value={formatMs(done.first_token_ms)} />
          <Fact label="Tokens" value={`${formatCount(done.tokens_in)} in, ${formatCount(done.tokens_out)} out`} />
          <Fact label="Est. cost" value={formatCost(done.cost_usd)} />
        </dl>
      )}
    </div>
  );
}

export function Fact({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex gap-1.5">
      <dt className="text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

/** The status card: a one-line summary that opens to the full route. Open while in progress. */
export function StatusCard({ trace, active }: { trace: Trace; active: boolean }) {
  const [choice, setChoice] = useState<boolean | null>(null);
  const eventful = trace.hops.some((hop) => hop.state === "failed" || hop.state === "skipped");
  const open = choice ?? (active || eventful || trace.failure !== null);
  return (
    <details
      open={open}
      onToggle={(event) => {
        if (event.currentTarget.open !== open) setChoice(event.currentTarget.open);
      }}
      className="rounded border bg-surface"
    >
      <summary className="flex flex-wrap items-center gap-x-3 gap-y-1 px-3 py-2 text-sm">
        <span className="font-semibold">{describeTrace(trace)}</span>
        {isMockProvider(trace.done?.provider) && <SimulatedBadge />}
        {trace.done && !open && (
          <span className="text-muted">Est. cost {formatCost(trace.done.cost_usd)}</span>
        )}
      </summary>
      <div className="border-t px-3 py-3">
        <RouteTrace trace={trace} />
        {trace.hops.length === 0 && <p className="text-sm text-muted">No provider was contacted yet.</p>}
      </div>
    </details>
  );
}

/** A compact, one-line version for tables. */
export function RouteLine({ attempts }: { attempts: Attempt[] }) {
  if (attempts.length === 0) return <span className="text-muted">None</span>;
  return (
    <ol className="flex flex-wrap items-center gap-y-1">
      {attempts.map((attempt, i) => (
        <li key={i} className="flex items-center">
          {i > 0 && <span aria-hidden="true" className="mx-1.5 h-0.5 w-4 bg-strong-line" />}
          <Stop state={attempt.outcome} />
          <span className="ml-1 whitespace-nowrap">
            {attempt.provider}
            <span className={attempt.outcome === "succeeded" ? "sr-only" : "text-muted"}>
              {" "}
              {attempt.reason ? reasonLabel(attempt.reason).toLowerCase() : LABELS[attempt.outcome].toLowerCase()}
            </span>
          </span>
        </li>
      ))}
    </ol>
  );
}
