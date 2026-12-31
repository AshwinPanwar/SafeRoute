"use client";

import { useEffect, useState } from "react";
import { api, ApiError } from "@/lib/api";
import { formatDuration, revealInvisible } from "@/lib/format";
import type { Approval } from "@/lib/types";
import { Button, ErrorNotice } from "./ui";

/**
 * The arguments exactly as they are stored and will be executed: every field, whole, with hidden
 * characters made visible. Nothing here is summarised, truncated or rendered as Markdown.
 */
export function ExactArguments({ value }: { value: unknown }) {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    return <Exact text={typeof value === "string" ? value : JSON.stringify(value, null, 2)} />;
  }
  return (
    <dl className="space-y-3">
      {Object.entries(value).map(([key, entry]) => (
        <div key={key}>
          <dt className="font-mono text-sm font-semibold break-all">{revealInvisible(key)}</dt>
          <dd className="mt-0.5">
            <Exact text={typeof entry === "string" ? entry : JSON.stringify(entry, null, 2)} />
          </dd>
        </div>
      ))}
    </dl>
  );
}

function Exact({ text }: { text: string | undefined }) {
  if (text === undefined || text === "") return <span className="text-muted">(empty)</span>;
  return (
    <pre className="rounded bg-sunken px-3 py-2 font-mono text-sm break-words whitespace-pre-wrap">
      {revealInvisible(text)}
    </pre>
  );
}

const CONFLICTS: Record<number, string> = {
  409: "That request was already decided, perhaps in another tab. Your choice was not applied.",
  410: "That request expired before your decision arrived, so the tool did not run.",
};

export function ApprovalCard({
  approval,
  onSettled,
}: {
  approval: Approval;
  /** Called once this request is closed. The message is set when it was closed by something else. */
  onSettled: (message: string | null) => Promise<void>;
}) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState<"approve" | "reject" | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [now, setNow] = useState(() => Date.now());
  const remaining = Date.parse(approval.expires_at) - now;

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 10_000);
    return () => clearInterval(timer);
  }, []);

  async function decide(decision: "approve" | "reject") {
    setBusy(decision);
    setError(null);
    try {
      await api.decide(approval.id, decision, reason.trim() || undefined);
      await onSettled(null);
    } catch (cause) {
      const conflict = cause instanceof ApiError ? CONFLICTS[cause.status] : undefined;
      if (conflict) return onSettled(conflict);
      setError(cause);
      setBusy(null);
    }
  }

  return (
    <section aria-labelledby="approval-title" className="rounded border-2 border-warn bg-surface">
      <div className="bg-warn-wash px-4 py-3">
        <h2 id="approval-title" className="text-lg leading-tight font-bold">
          Approve <span className="font-mono">{approval.tool}</span>?
        </h2>
        <p className="mt-0.5 text-sm">
          The run is paused. If you approve, the tool runs once, with exactly these arguments.{" "}
          {remaining > 0 ? `This request expires in ${formatDuration(remaining)}.` : "This request has expired."}
        </p>
      </div>
      <div className="space-y-4 px-4 py-4">
        <ExactArguments value={approval.arguments} />
        <label className="block font-semibold">
          Reason <span className="font-normal text-muted">(optional; the agent sees it if you reject)</span>
          <input
            value={reason}
            onChange={(event) => setReason(event.target.value)}
            maxLength={500}
            className="field mt-1 font-normal"
          />
        </label>
        {error !== null && <ErrorNotice error={error} />}
        <div className="flex flex-wrap gap-2">
          <Button onClick={() => decide("approve")} disabled={busy !== null}>
            {busy === "approve" ? "Approving…" : "Approve"}
          </Button>
          <Button variant="danger" onClick={() => decide("reject")} disabled={busy !== null}>
            {busy === "reject" ? "Rejecting…" : "Reject"}
          </Button>
        </div>
      </div>
    </section>
  );
}
