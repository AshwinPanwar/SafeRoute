"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, type FormEvent } from "react";
import { api } from "@/lib/api";
import { formatCost, formatCount, formatDateTime } from "@/lib/format";
import { isTerminal } from "@/lib/run-reducer";
import type { RunStatus } from "@/lib/types";
import { useResource } from "@/lib/use-resource";
import { Badge, Button, EmptyState, ErrorNotice, Loading, Page, type Tone } from "./ui";

const STATUS: Record<RunStatus, { label: string; tone: Tone }> = {
  running: { label: "Running", tone: "accent" },
  awaiting_approval: { label: "Needs your approval", tone: "warn" },
  completed: { label: "Completed", tone: "good" },
  failed: { label: "Failed", tone: "bad" },
  expired: { label: "Approval expired", tone: "neutral" },
};

const EXAMPLES = [
  "Find out what to do when a customer is charged twice, and email the steps to support@example.com",
  "Explain ERR-4012 and how to fix it",
];

export function RunStatusBadge({ status }: { status: RunStatus }) {
  return <Badge tone={STATUS[status].tone}>{STATUS[status].label}</Badge>;
}

export function Runs() {
  const router = useRouter();
  const [task, setTask] = useState("");
  const [busy, setBusy] = useState(false);
  const [startError, setStartError] = useState<unknown>(null);
  const { data, error, loading, refresh } = useResource({
    key: "runs",
    load: api.runs,
    pollMs: (runs) => (runs.some((run) => !isTerminal(run.status)) ? 5_000 : null),
  });

  async function start(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setStartError(null);
    try {
      const run = await api.startRun(task.trim());
      router.push(`/runs/${run.id}`);
    } catch (cause) {
      setStartError(cause);
      setBusy(false);
    }
  }

  return (
    <Page
      title="Agent runs"
      intro="Give the agent a task. It can search your documents on its own, but it must ask you before it sends an email."
    >
      <form onSubmit={start} className="max-w-3xl">
        <label htmlFor="task" className="font-semibold">
          Task
        </label>
        <textarea
          id="task"
          value={task}
          onChange={(event) => setTask(event.target.value)}
          required
          maxLength={4000}
          rows={3}
          className="field mt-1 block"
        />
        <p className="mt-1 text-sm text-muted">Emails are simulated: they are recorded, and never sent.</p>
        <div className="mt-3 flex flex-wrap items-center gap-2">
          <Button type="submit" disabled={busy || !task.trim()}>
            {busy ? "Starting…" : "Start run"}
          </Button>
        </div>
        <div className="mt-3 text-sm">
          <span className="font-semibold">Examples</span> <span className="text-muted">for the sample documents</span>
          <ul>
            {EXAMPLES.map((example) => (
              <li key={example}>
                <button
                  type="button"
                  onClick={() => setTask(example)}
                  className="min-h-8 py-1 text-left text-accent underline-offset-2 hover:underline pointer-coarse:min-h-11"
                >
                  {example}
                </button>
              </li>
            ))}
          </ul>
        </div>
      </form>
      {startError !== null && (
        <div className="mt-4">
          <ErrorNotice error={startError} />
        </div>
      )}

      <section className="mt-8 space-y-3">
        <h2 className="text-lg font-bold">Your runs</h2>
        {error !== null && <ErrorNotice error={error} onRetry={refresh} />}
        {loading && <Loading label="Loading runs" />}
        {data?.length === 0 && (
          <EmptyState title="No runs yet">
            <p>Each run you start is saved here with every step it took.</p>
          </EmptyState>
        )}
        {data && data.length > 0 && (
          <ul className="divide-y rounded border bg-surface">
            {data.map((run) => (
              <li key={run.id}>
                <Link href={`/runs/${run.id}`} className="block px-4 py-3 -outline-offset-2 hover:bg-sunken">
                  <span className="flex flex-wrap items-start justify-between gap-x-4 gap-y-1">
                    <span className="line-clamp-2 min-w-0 flex-1 basis-64 font-semibold break-words">{run.task}</span>
                    <RunStatusBadge status={run.status} />
                  </span>
                  <span className="mt-0.5 block text-sm text-muted">
                    {formatDateTime(run.created_at)}
                    {run.tokens_used ? `, ${formatCount(run.tokens_used)} tokens` : ""}
                    {run.cost_usd ? `, est. ${formatCost(run.cost_usd)}` : ""}
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </section>
    </Page>
  );
}
