"use client";

import { useRef, useState } from "react";
import { api } from "@/lib/api";
import { newTurn, runTurn, type Turn } from "@/lib/chat-store";
import { formatCost, formatCount, formatDateTime, formatMs, formatPercent, reasonLabel } from "@/lib/format";
import type { Budget, FailureMode, Metrics, ProviderHealth } from "@/lib/types";
import { FAILURE_MODES } from "@/lib/types";
import { useResource } from "@/lib/use-resource";
import { CostChart, LatencyChart, ReasonBars } from "./charts";
import { RouteLine, StatusCard } from "./route-trace";
import { Badge, Button, EmptyState, ErrorNotice, Loading, Page, SimulatedBadge, type Tone } from "./ui";
import { isMockProvider } from "@/lib/trace";

const HEALTH_POLL_MS = 6_000;
const METRICS_POLL_MS = 15_000;

const MODES: Record<FailureMode, { label: string; effect: string }> = {
  none: { label: "None, work normally", effect: "Requests succeed on the first provider." },
  bad_request: {
    label: "400 Bad request",
    effect: "The request itself is wrong, so another provider would refuse it too. The error is returned at once, without failover.",
  },
  auth: {
    label: "401 Authentication failed",
    effect: "The provider is marked misconfigured and skipped until its settings change. Choosing another mode here counts as a change.",
  },
  rate_limited: {
    label: "429 Rate limited",
    effect: "The gateway switches at once and leaves the provider alone until its cooldown ends.",
  },
  server_error: {
    label: "5xx Server error",
    effect: "The gateway switches at once. Repeated failures open the circuit breaker, and the provider is then skipped.",
  },
  connection: {
    label: "Connection failure",
    effect: "The provider cannot be reached. It is handled like a server error, and counts towards the circuit breaker.",
  },
  stall_first_token: {
    label: "Silent before the first token",
    effect: "The provider accepts the request and then says nothing. The watchdog cancels it at its deadline (10 seconds by default) and switches.",
  },
  stall_mid_stream: {
    label: "Silent partway through",
    effect: "Text starts and then stops. The watchdog cancels it, the partial answer is cleared, and the next provider starts again.",
  },
  disconnect_mid_stream: {
    label: "Disconnect partway through",
    effect: "The connection drops during the answer. The partial answer is cleared, and the next provider starts again.",
  },
};

const RANGES = [
  { hours: 1, label: "Last hour" },
  { hours: 24, label: "Last 24 hours" },
  { hours: 168, label: "Last 7 days" },
];

export function Health() {
  const [hours, setHours] = useState(24);
  const health = useResource({ key: "health", load: api.health, pollMs: () => HEALTH_POLL_MS });
  const metrics = useResource({
    key: `metrics-${hours}`,
    load: (signal) => api.metrics(hours, signal),
    pollMs: () => METRICS_POLL_MS,
  });

  function refresh() {
    health.refresh();
    metrics.refresh();
  }

  return (
    <Page title="Health and cost" intro="Which providers are taking traffic, and what your own requests did.">
      <section aria-labelledby="providers-title" className="space-y-3">
        <h2 id="providers-title" className="text-lg font-bold">
          Providers
        </h2>
        {health.error !== null && <ErrorNotice error={health.error} onRetry={health.refresh} />}
        {health.loading && <Loading label="Loading providers" />}
        {health.data?.providers.length === 0 && (
          <EmptyState title="No providers are configured">
            <p>Add a provider key to the backend’s environment, or enable the mock providers.</p>
          </EmptyState>
        )}
        {health.data && health.data.providers.length > 0 && (
          <>
            <p className="text-sm text-muted">In the order that requests try them.</p>
            <ol className="divide-y rounded border bg-surface">
              {health.data.providers.map((provider) => (
                <Provider key={provider.name} provider={provider} />
              ))}
            </ol>
          </>
        )}
      </section>

      {health.data && health.data.mock_failure !== null && (
        <Simulator
          mode={health.data.mock_failure}
          onMode={(mode) => health.mutate((data) => ({ ...data, mock_failure: mode }))}
          onChange={refresh}
        />
      )}

      <section
        aria-labelledby="usage-title"
        // With no answer to either request, one error above is enough.
        hidden={metrics.data === null && metrics.error !== null && health.error !== null}
        className="mt-10 space-y-4"
      >
        <div className="flex flex-wrap items-end justify-between gap-3">
          <h2 id="usage-title" className="text-lg font-bold">
            Your requests
          </h2>
          <label className="flex items-center gap-2 text-sm">
            Period
            <select value={hours} onChange={(event) => setHours(Number(event.target.value))} className="field w-auto">
              {RANGES.map((range) => (
                <option key={range.hours} value={range.hours}>
                  {range.label}
                </option>
              ))}
            </select>
          </label>
        </div>
        {metrics.error !== null && (
          <ErrorNotice error={metrics.error} onRetry={metrics.refresh} />
        )}
        {metrics.loading && <Loading label="Loading metrics" />}
        {metrics.data && (
          <div className={metrics.stale ? "opacity-60" : ""}>
            {metrics.data.totals.requests === 0 ? (
              <EmptyState title="No requests in this period">
                <p>Ask something in Chat, or send a test request above. Results appear here within a few seconds.</p>
              </EmptyState>
            ) : (
              <Usage metrics={metrics.data} hours={hours} />
            )}
          </div>
        )}
      </section>
    </Page>
  );
}

function providerState(provider: ProviderHealth): { label: string; tone: Tone; note: string | null } {
  if (provider.misconfigured) {
    return { label: "Misconfigured", tone: "bad", note: "Its credentials were refused, so it is skipped." };
  }
  if (provider.state === "open") {
    return {
      label: "Circuit open",
      tone: "bad",
      note: `Skipped after repeated failures. A probe is allowed in ${Math.ceil(provider.open_remaining_s)} s.`,
    };
  }
  if (provider.cooldown_s > 0) {
    return {
      label: "Cooling down",
      tone: "warn",
      note: `Rate limited. Used again in ${Math.ceil(provider.cooldown_s)} s.`,
    };
  }
  if (provider.state === "half_open") {
    return { label: "Half-open", tone: "warn", note: "One probe request decides whether it recovers." };
  }
  return {
    label: "Circuit closed",
    tone: "good",
    note:
      provider.failures_in_window > 0
        ? `${provider.failures_in_window} recent ${provider.failures_in_window === 1 ? "failure" : "failures"}, not enough to open the circuit.`
        : null,
  };
}

function Provider({ provider }: { provider: ProviderHealth }) {
  const { label, tone, note } = providerState(provider);
  return (
    <li className="grid gap-x-6 gap-y-3 px-4 py-3 lg:grid-cols-[minmax(0,1fr)_auto_18rem] lg:items-center">
      <div className="min-w-0">
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="font-bold">{provider.name}</span>
          <Badge tone={tone}>{label}</Badge>
          {isMockProvider(provider.name) && <SimulatedBadge />}
        </p>
        <p className="font-mono text-[13px] break-all text-muted">{provider.model}</p>
        {note && <p className="text-sm">{note}</p>}
      </div>
      <dl className="grid grid-cols-2 gap-x-6 gap-y-2 text-sm sm:flex">
        <Figure label="p50" value={formatMs(provider.p50_ms)} />
        <Figure label="p95" value={formatMs(provider.p95_ms)} />
        <Figure label="Success, 24 h" value={formatPercent(provider.success_rate_24h)} />
        <Figure label="Requests, 24 h" value={formatCount(provider.requests_24h)} />
      </dl>
      <div className="space-y-1.5">
        <BudgetMeter label="Requests/min" budget={provider.rpm} />
        <BudgetMeter label="Tokens/min" budget={provider.tpm} />
      </div>
    </li>
  );
}

function Figure({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt className="text-muted">{label}</dt>
      <dd className="font-semibold tabular-nums">{value}</dd>
    </div>
  );
}

function BudgetMeter({ label, budget }: { label: string; budget: Budget }) {
  const { used, limit } = budget;
  if (limit === null) {
    return (
      <p className="flex justify-between gap-3 text-sm">
        <span className="text-muted">{label}</span>
        <span className="tabular-nums">{formatCount(used)}, no limit set</span>
      </p>
    );
  }
  const ratio = limit > 0 ? Math.min(1, used / limit) : 1;
  const color = ratio >= 1 ? "bg-bad" : ratio >= 0.8 ? "bg-warn" : "bg-accent";
  return (
    <div className="text-sm">
      <p className="flex justify-between gap-3">
        <span className="text-muted">{label}</span>
        <span className="tabular-nums">
          {formatCount(used)} of {formatCount(limit)}
        </span>
      </p>
      <div
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={limit}
        aria-valuenow={Math.min(used, limit)}
        className="mt-0.5 h-1.5 overflow-hidden rounded-full bg-accent-wash"
      >
        <div className={`h-full rounded-full ${color}`} style={{ width: `${ratio * 100}%` }} />
      </div>
    </div>
  );
}

function Simulator({
  mode,
  onMode,
  onChange,
}: {
  mode: FailureMode;
  onMode: (mode: FailureMode) => void;
  onChange: () => void;
}) {
  const [error, setError] = useState<unknown>(null);
  const [saving, setSaving] = useState(false);
  const [test, setTest] = useState<Turn | null>(null);
  const controller = useRef<AbortController | null>(null);
  const testing = test?.status === "streaming";

  async function choose(next: FailureMode) {
    setSaving(true);
    setError(null);
    try {
      onMode((await api.setFailure(next)).mode);
      setTest(null);
      onChange();
    } catch (cause) {
      setError(cause);
    }
    setSaving(false);
  }

  async function send() {
    const prompt = "Reply with one short sentence.";
    const turn = newTurn(0, prompt, false);
    controller.current = new AbortController();
    setTest(turn);
    // Asking for mock-primary by name puts the simulated failure first, even next to real providers.
    await runTurn(
      turn,
      [{ role: "user", content: prompt }],
      { useDocuments: false, startWith: "mock-primary" },
      controller.current.signal,
      setTest,
    );
    onChange();
  }

  return (
    <section aria-labelledby="simulate-title" className="mt-8 rounded border bg-surface">
      <div className="grid gap-6 p-4 lg:grid-cols-2">
        <div>
          <h2 id="simulate-title" className="text-lg font-bold">
            Simulate a failure
          </h2>
          <p className="mt-0.5 mb-3 text-sm text-muted">
            Makes <span className="font-mono">mock-primary</span> misbehave for your session only. Real providers and
            other visitors are not affected.
          </p>
          <label htmlFor="failure-mode" className="font-semibold">
            How mock-primary fails
          </label>
          <select
            id="failure-mode"
            value={mode}
            disabled={saving || testing}
            onChange={(event) => choose(event.target.value as FailureMode)}
            aria-describedby="failure-effect"
            className="field mt-1"
          >
            {FAILURE_MODES.map((value) => (
              <option key={value} value={value}>
                {MODES[value].label}
              </option>
            ))}
          </select>
          <p id="failure-effect" className="mt-2">
            {MODES[mode].effect}
          </p>
          {error !== null && (
            <div className="mt-3">
              <ErrorNotice error={error} />
            </div>
          )}
        </div>
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <Button onClick={send} disabled={saving || testing}>
              Send a test request
            </Button>
            {testing && (
              <Button variant="danger" onClick={() => controller.current?.abort()}>
                Stop
              </Button>
            )}
          </div>
          <div className="mt-3" aria-live="polite">
            {test ? (
              <>
                <StatusCard key={test.startedAt} trace={test.trace} active={testing} />
                {test.status === "failed" && <p className="mt-2 text-sm break-words text-bad">{test.error}</p>}
                {test.text && <p className="mt-2 text-sm break-words text-muted">{test.text}</p>}
              </>
            ) : (
              <p className="text-muted">The route the request takes will be drawn here as it happens.</p>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

function Usage({ metrics, hours }: { metrics: Metrics; hours: number }) {
  const { totals, latency } = metrics;
  const finished = totals.succeeded + totals.failed;
  return (
    <div className="space-y-5">
      <dl className="grid grid-cols-2 gap-x-6 gap-y-4 border-y py-4 sm:grid-cols-3 lg:grid-cols-6">
        <Stat label="Requests" value={formatCount(totals.requests)} note={`${formatCount(totals.failed)} failed, ${formatCount(totals.cancelled)} stopped`} />
        <Stat label="Success rate" value={formatPercent(finished > 0 ? totals.succeeded / finished : null)} note="excluding stopped" />
        <Stat label="Used a fallback" value={formatCount(totals.fallback_requests)} note={`${formatPercent(totals.fallback_requests / totals.requests)} of requests`} />
        <Stat label="Latency p50" value={formatMs(latency.p50_ms)} note={`p95 ${formatMs(latency.p95_ms)}`} />
        <Stat label="First token p50" value={formatMs(latency.first_token_p50_ms)} note={`p95 ${formatMs(latency.first_token_p95_ms)}`} />
        <Stat label="Estimated cost" value={formatCost(totals.cost_usd)} note={`${formatCount(totals.tokens_in + totals.tokens_out)} tokens`} />
      </dl>
      <div className="grid gap-5 lg:grid-cols-2">
        <LatencyChart buckets={metrics.timeseries} hours={hours} />
        <CostChart buckets={metrics.timeseries} hours={hours} requests={totals.requests} />
        <ReasonBars rows={metrics.fallback_reasons.map((row) => ({ label: reasonLabel(row.reason), count: row.count }))} />
        <ProviderTable rows={metrics.providers} />
      </div>
      <Recent metrics={metrics} />
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="min-w-0">
      <dt className="text-sm text-muted">{label}</dt>
      <dd>
        <span className="block text-2xl leading-tight font-bold">{value}</span>
        <span className="text-sm text-muted">{note}</span>
      </dd>
    </div>
  );
}

function ProviderTable({ rows }: { rows: Metrics["providers"] }) {
  return (
    <div className="min-w-0 rounded border bg-surface p-4">
      <h3 className="mb-2 font-bold">By provider</h3>
      <div className="overflow-x-auto" tabIndex={0} role="group" aria-label="Results by provider">
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr>
              <th className="py-1 pr-4 text-left">Provider</th>
              <th className="py-1 pr-4 text-right whitespace-nowrap">Succeeded</th>
              <th className="py-1 pr-4 text-right">p50</th>
              <th className="py-1 pr-4 text-right">p95</th>
              <th className="py-1 text-right">Cost</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.provider} className="border-t whitespace-nowrap">
                <td className="py-1.5 pr-4 font-semibold">{row.provider}</td>
                <td className="py-1.5 pr-4 text-right">
                  {formatCount(row.succeeded)} of {formatCount(row.attempts)}
                </td>
                <td className="py-1.5 pr-4 text-right">{formatMs(row.p50_ms)}</td>
                <td className="py-1.5 pr-4 text-right">{formatMs(row.p95_ms)}</td>
                <td className="py-1.5 text-right">{formatCost(row.cost_usd)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const REQUEST_TONE: Record<string, Tone> = { succeeded: "good", failed: "bad", cancelled: "neutral" };

function Recent({ metrics }: { metrics: Metrics }) {
  return (
    <section>
      <h3 className="mb-2 font-bold">Recent requests</h3>
      <ul className="divide-y rounded border bg-surface">
        {metrics.recent.map((request) => (
          <li key={request.id} className="grid gap-x-5 gap-y-1.5 px-4 py-3 text-sm md:grid-cols-[8.5rem_minmax(0,1fr)_auto] md:items-center">
            <p className="flex items-center gap-3 md:block">
              <span className="text-muted">{formatDateTime(request.created_at)}</span>
              <span className="md:mt-0.5 md:block">
                <Badge tone={REQUEST_TONE[request.status]}>
                  {request.status === "cancelled" ? "Stopped" : request.status === "failed" ? "Failed" : "Succeeded"}
                </Badge>
              </span>
            </p>
            <div className="min-w-0">
              <RouteLine attempts={request.attempts} />
              {request.error_kind && request.error_kind !== request.attempts.at(-1)?.reason && <p className="mt-1 text-bad">{reasonLabel(request.error_kind)}</p>}
              <p className="mt-1 font-mono text-[13px] break-all text-muted">{request.id}</p>
            </div>
            <dl className="flex flex-wrap gap-x-5 tabular-nums">
              <Figure label="Total" value={formatMs(request.latency_ms)} />
              <Figure label="Tokens" value={formatCount(request.tokens_in + request.tokens_out)} />
              <Figure label="Cost" value={formatCost(request.cost_usd)} />
            </dl>
          </li>
        ))}
      </ul>
    </section>
  );
}
