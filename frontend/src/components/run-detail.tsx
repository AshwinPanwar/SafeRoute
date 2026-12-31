"use client";

import Link from "next/link";
import { useMemo, useState } from "react";
import { ApiError } from "@/lib/api";
import { formatCost, formatCount, formatMs, formatTime } from "@/lib/format";
import { isTerminal } from "@/lib/run-reducer";
import { describeTrace, isMockProvider } from "@/lib/trace";
import type { Run, RunStep } from "@/lib/types";
import { useRun, type Connection } from "@/lib/use-run";
import { ApprovalCard } from "./approval-card";
import { Markdown } from "./markdown";
import { Fact, RouteTrace } from "./route-trace";
import { RunStatusBadge } from "./runs";
import { SourcePanel, type Source } from "./source-panel";
import { ErrorNotice, Loading, Notice, SimulatedBadge } from "./ui";

export function RunDetail({ id }: { id: string }) {
  const { view, connection, error, refresh, retry } = useRun(id);
  const [open, setOpen] = useState<Source | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  if (!view) {
    const missing = error instanceof ApiError && (error.status === 404 || error.status === 422);
    return (
      <div className="mx-auto max-w-4xl px-4 py-6 md:px-8">
        <BackLink />
        <div className="mt-4">
          {missing ? (
            <>
              <h1 className="text-2xl font-bold">Run not found</h1>
              <p className="mt-1 text-muted">It does not exist, or it belongs to another session.</p>
            </>
          ) : error !== null ? (
            <ErrorNotice error={error} onRetry={retry} />
          ) : (
            <Loading label="Loading run" rows={5} />
          )}
        </div>
      </div>
    );
  }

  const { run, live } = view;
  const simulated = run.steps.some((step) => step.type === "llm" && isMockProvider(readString(step.output, "provider")));

  return (
    <div className="flex h-full min-h-0">
      <div className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto max-w-4xl px-4 py-6 md:px-8">
          <BackLink />
          <header className="mt-3">
            <h1 className="text-xl leading-snug font-bold break-words whitespace-pre-wrap">{run.task}</h1>
            <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-2">
              <span className="flex gap-2">
                <RunStatusBadge status={run.status} />
                {simulated && <SimulatedBadge />}
              </span>
              <dl className="flex flex-wrap gap-x-4 gap-y-1 text-sm">
                <Fact label="Active time" value={formatMs(run.active_ms)} />
                <Fact label="Tokens" value={formatCount(run.tokens_used)} />
                <Fact label="Est. cost" value={formatCost(run.cost_usd)} />
              </dl>
            </div>
            <p role="status" className="sr-only">
              {announce(run)}
            </p>
          </header>

          <div className="mt-5 space-y-5">
            {connection === "reconnecting" && !isTerminal(run.status) && (
              <Notice tone="warn">Connection lost. Reconnecting; the run continues on the server.</Notice>
            )}
            {connection === "closed" && error !== null && <ErrorNotice error={error} onRetry={retry} />}
            {notice && <Notice tone="warn">{notice}</Notice>}
            {run.pending_approval && (
              <ApprovalCard
                key={run.pending_approval.id}
                approval={run.pending_approval}
                onSettled={async (message) => {
                  setNotice(message);
                  await refresh().catch(() => undefined);
                }}
              />
            )}
            {run.status === "failed" && <Notice tone="bad">{run.error || "The run failed."}</Notice>}
            {run.status === "expired" && (
              <Notice tone="warn">Nobody decided in time, so the run ended and the tool did not run.</Notice>
            )}
            {run.status === "completed" && <Outcome run={run} onOpen={setOpen} />}

            <section>
              <div className="flex items-baseline justify-between gap-3">
                <h2 className="text-lg font-bold">Steps</h2>
                {!isTerminal(run.status) && <LiveMark connection={connection} />}
              </div>
              {run.steps.length === 0 && !live && (
                <p className="mt-1 text-muted">{isTerminal(run.status) ? "No steps were recorded." : "Starting…"}</p>
              )}
              <ol className="mt-3">
                {run.steps.map((step, i) => (
                  <Step key={step.position} step={step} last={i === run.steps.length - 1 && !live} />
                ))}
                {live && (
                  <li className="rounded border border-accent bg-surface px-3 py-3">
                    <p className="mb-2 font-semibold">{describeTrace(live)}</p>
                    <RouteTrace trace={live} />
                  </li>
                )}
              </ol>
            </section>
          </div>
        </div>
      </div>
      {open && <SourcePanel source={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

function BackLink() {
  return (
    <Link href="/runs" className="text-sm font-semibold text-accent hover:underline">
      All runs
    </Link>
  );
}

function announce(run: Run): string {
  if (run.pending_approval) return `Your approval is needed for ${run.pending_approval.tool}.`;
  if (isTerminal(run.status)) return `Run ${run.status}.`;
  return `Run in progress, ${run.steps.length} ${run.steps.length === 1 ? "step" : "steps"} finished.`;
}

function LiveMark({ connection }: { connection: Connection }) {
  const live = connection === "live" || connection === "connecting";
  return (
    <span className={`flex items-center gap-1.5 text-sm ${live ? "text-good" : "text-warn"}`}>
      <span aria-hidden="true" className="pulse size-2 rounded-full bg-current" />
      {live ? "Live" : "Reconnecting"}
    </span>
  );
}

function Outcome({ run, onOpen }: { run: Run; onOpen: (source: Source) => void }) {
  const citations = useMemo(() => run.citations ?? [], [run.citations]);
  const labels = useMemo(() => new Set(citations.map((citation) => citation.label)), [citations]);
  return (
    <section className="rounded border bg-surface px-4 py-4">
      <h2 className="mb-2 text-lg font-bold">Result</h2>
      <Markdown
        text={run.result || "The agent finished without a written answer."}
        labels={labels}
        onCite={(label) => {
          const source = citations.find((citation) => citation.label === label);
          if (source) onOpen(source);
        }}
      />
    </section>
  );
}

function readString(value: unknown, key: string): string | null {
  if (typeof value !== "object" || value === null) return null;
  const entry = (value as Record<string, unknown>)[key];
  return typeof entry === "string" && entry !== "" ? entry : null;
}

function readList(value: unknown, key: string): unknown[] {
  if (typeof value !== "object" || value === null) return [];
  const entry = (value as Record<string, unknown>)[key];
  return Array.isArray(entry) ? entry : [];
}

export function summarise(step: RunStep): { title: string; detail: string | null; bad: boolean } {
  if (step.type === "llm") {
    const calls = readList(step.output, "tool_calls").map((call) => readString(call, "name") ?? "a tool");
    return {
      title: calls.length > 0 ? `Model chose ${calls.join(", ")}` : "Model answered",
      detail: [readString(step.output, "provider"), step.name].filter(Boolean).join(", "),
      bad: false,
    };
  }
  if (step.type === "approval") {
    const approved = step.status === "approved";
    return {
      title: `You ${approved ? "approved" : step.status} ${step.name ?? "the action"}`,
      detail: readString(step.output, "reason"),
      bad: false,
    };
  }
  if (step.status === "rejected") {
    return { title: `Did not run ${step.name ?? "the action"}`, detail: null, bad: false };
  }
  const error = readString(step.output, "error");
  const sources = readList(step.output, "sources").length;
  const degraded = (step.output as { degraded?: unknown } | null)?.degraded === true;
  return {
    title: `Ran ${step.name ?? "a tool"}`,
    detail:
      error ??
      (sources > 0
        ? `${sources} ${sources === 1 ? "passage" : "passages"} found${degraded ? ", by keyword only" : ""}`
        : null),
    bad: step.status === "error" || error !== null,
  };
}

const MARKS: Record<RunStep["type"], string> = { llm: "bg-accent", tool: "bg-ink", approval: "bg-warn" };

function Step({ step, last }: { step: RunStep; last: boolean }) {
  const { title, detail, bad } = summarise(step);
  return (
    <li className="relative flex gap-3 pb-4">
      {!last && <span aria-hidden="true" className="absolute top-4 bottom-[-6px] left-[5px] w-0.5 bg-strong-line" />}
      <span aria-hidden="true" className={`relative mt-1.5 size-3 shrink-0 rounded-full ${bad ? "bg-bad" : MARKS[step.type]}`} />
      <div className="min-w-0 flex-1">
        <p className="flex flex-wrap items-baseline justify-between gap-x-3">
          <span className="min-w-0 font-semibold break-words">{title}</span>
          <span className="text-sm text-muted tabular-nums">
            {step.latency_ms !== null && `${step.type === "approval" ? "waited " : ""}${formatMs(step.latency_ms)}, `}
            {formatTime(step.created_at)}
          </span>
        </p>
        {detail && <p className={`text-sm break-words ${bad ? "text-bad" : "text-muted"}`}>{detail}</p>}
        <details className="mt-1">
          <summary className="w-fit text-sm font-semibold text-accent pointer-coarse:py-2">Input and output</summary>
          <div className="mt-2 space-y-2">
            <Json label="Input" value={step.input} />
            <Json label="Output" value={step.output} />
          </div>
        </details>
      </div>
    </li>
  );
}

function Json({ label, value }: { label: string; value: unknown }) {
  return (
    <div>
      <p className="text-sm text-muted">{label}</p>
      <pre
        tabIndex={0}
        role="group"
        aria-label={label}
        className="max-h-72 overflow-auto rounded bg-sunken px-3 py-2 font-mono text-[13px] break-words whitespace-pre-wrap"
      >
        {value == null ? "none" : JSON.stringify(value, null, 2)}
      </pre>
    </div>
  );
}
