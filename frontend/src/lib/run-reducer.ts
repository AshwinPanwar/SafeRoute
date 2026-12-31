import { applyStatus, EMPTY_TRACE, type Trace } from "./trace";
import type { SSEEvent } from "./sse";
import type { Approval, Citation, GatewayStatus, Run, RunStatus, RunStep } from "./types";

export interface RunView {
  run: Run;
  /** The model call in progress. Cleared once its finished step arrives. */
  live: Trace | null;
}

export const isTerminal = (status: RunStatus) =>
  status === "completed" || status === "failed" || status === "expired";

/** Applies a snapshot, unless a newer event arrived after it was requested. */
export function applySnapshot(view: RunView | null, run: Run): RunView {
  if (view && run.last_event_seq < view.run.last_event_seq) return view;
  // The step event that would end the live call is older than the snapshot, so it will be ignored.
  const finished = view !== null && countCalls(run) > countCalls(view.run);
  return { run, live: isTerminal(run.status) || finished ? null : (view?.live ?? null) };
}

const countCalls = (run: Run) => run.steps.filter((step) => step.type === "llm").length;

function mergeStep(steps: RunStep[], step: RunStep): RunStep[] {
  return [...steps.filter((existing) => existing.position !== step.position), step].sort(
    (a, b) => a.position - b.position,
  );
}

/**
 * Applies one stored run event. Events carry increasing ids, so anything at or below the last one
 * seen is a replay after a reconnect and is ignored.
 */
export function applyRunEvent(view: RunView, event: SSEEvent): RunView {
  const seq = Number(event.id);
  if (event.id === "" || !Number.isInteger(seq) || seq <= view.run.last_event_seq) return view;
  const data = JSON.parse(event.data) as Record<string, unknown>;
  const run = { ...view.run, last_event_seq: seq };

  switch (event.event) {
    case "llm_status": {
      const status = data as unknown as GatewayStatus;
      const startsCall = status.type === "trying_provider" && (!view.live || view.live.done !== null);
      return { run, live: applyStatus(startsCall ? EMPTY_TRACE : (view.live ?? EMPTY_TRACE), status) };
    }
    case "step": {
      const step = data.step as RunStep;
      return {
        run: { ...run, steps: mergeStep(run.steps, step) },
        live: step.type === "llm" ? null : view.live,
      };
    }
    case "approval_requested":
      return {
        run: { ...run, status: "awaiting_approval", pending_approval: data.approval as Approval },
        live: null,
      };
    case "approval_decided":
      return { ...view, run: { ...run, status: "running", pending_approval: null } };
    case "run_completed":
      return {
        run: {
          ...run,
          status: "completed",
          result: data.result as string,
          citations: (data.citations as Citation[] | undefined) ?? [],
          pending_approval: null,
        },
        live: null,
      };
    case "run_failed":
      return {
        run: { ...run, status: "failed", error: String(data.error ?? ""), pending_approval: null },
        live: null,
      };
    case "run_expired":
      return { run: { ...run, status: "expired", pending_approval: null }, live: null };
    default:
      return { ...view, run };
  }
}
