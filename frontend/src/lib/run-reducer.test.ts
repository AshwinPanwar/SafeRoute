import { describe, expect, it } from "vitest";
import { applyRunEvent, applySnapshot, type RunView } from "./run-reducer";
import type { Run, RunStep } from "./types";

const run: Run = {
  id: "r",
  task: "t",
  status: "running",
  created_at: "",
  updated_at: "",
  result: null,
  citations: [],
  error: null,
  tokens_used: 0,
  cost_usd: 0,
  active_ms: 0,
  limits: {},
  steps: [],
  pending_approval: null,
  last_event_seq: 2,
};
const start: RunView = { run, live: null };
const event = (id: number, type: string, data: unknown) => ({ id: String(id), event: type, data: JSON.stringify(data) });
const step = (position: number, type: RunStep["type"] = "llm") => ({ position, type, name: "x", status: "completed" });
const approval = { id: "a", tool: "send_email", arguments: { to: "x" }, status: "pending", expires_at: "" };

describe("applyRunEvent", () => {
  it("ignores events that the snapshot already contains, and replays after a reconnect", () => {
    expect(applyRunEvent(start, event(2, "step", { step: step(1) }))).toBe(start);
    const once = applyRunEvent(start, event(3, "step", { step: step(1) }));
    expect(applyRunEvent(once, event(3, "step", { step: step(1) }))).toBe(once);
    expect(once.run.steps).toHaveLength(1);
  });

  it("follows an approval from request to decision", () => {
    const asked = applyRunEvent(start, event(3, "approval_requested", { approval }));
    expect(asked.run).toMatchObject({ status: "awaiting_approval", pending_approval: approval });
    const decided = applyRunEvent(asked, event(4, "approval_decided", { approval: { ...approval, status: "approved" } }));
    expect(decided.run).toMatchObject({ status: "running", pending_approval: null });
  });

  it("starts a new route for each model call and clears it when the step is saved", () => {
    const trying = { type: "trying_provider", provider: "a", model: "m", attempt: 1 };
    const live = applyRunEvent(start, event(3, "llm_status", trying));
    expect(live.live?.hops).toHaveLength(1);
    const saved = applyRunEvent(live, event(4, "step", { step: step(1) }));
    expect(saved.live).toBeNull();
    expect(applyRunEvent(saved, event(5, "llm_status", trying)).live?.hops).toHaveLength(1);
  });

  it("ends the live call when a snapshot already contains its step", () => {
    const trying = { type: "trying_provider", provider: "a", model: "m", attempt: 1 };
    const live = applyRunEvent(start, event(3, "llm_status", trying));
    expect(applySnapshot(live, { ...run, last_event_seq: 3 }).live).not.toBeNull();
    const ahead = applySnapshot(live, { ...run, last_event_seq: 5, steps: [step(1) as RunStep] });
    expect(ahead.live).toBeNull();
    expect(applyRunEvent(ahead, event(6, "llm_status", trying)).live?.hops).toHaveLength(1);
    expect(applySnapshot(ahead, run)).toBe(ahead);
  });

  it("ends in each terminal state without a pending approval", () => {
    const asked = applyRunEvent(start, event(3, "approval_requested", { approval }));
    expect(applyRunEvent(asked, event(4, "run_expired", {})).run).toMatchObject({ status: "expired", pending_approval: null });
    expect(applyRunEvent(start, event(3, "run_failed", { error: "limit" })).run).toMatchObject({ status: "failed", error: "limit" });
    expect(applyRunEvent(start, event(3, "run_completed", { result: "ok", citations: [] })).run).toMatchObject({
      status: "completed",
      result: "ok",
    });
  });
});
