import { describe, expect, it } from "vitest";
import { applyFrame, buildHistory, newTurn, type Turn } from "./chat-store";
import { closeTrace, describeTrace, EMPTY_TRACE } from "./trace";

const frame = (event: string, data: unknown) => ({ event, data: typeof data === "string" ? data : JSON.stringify(data), id: "" });
const status = (data: object) => frame("status", data);
const token = (content: string) => frame("message", { choices: [{ delta: { content } }] });
const play = (...frames: ReturnType<typeof frame>[]) => frames.reduce(applyFrame, newTurn(1, "Hi", true));

const attempts = [
  { provider: "a", model: "m1", outcome: "failed", reason: "watchdog_timeout", latency_ms: 10_050 },
  { provider: "b", model: "m2", outcome: "succeeded", reason: null, latency_ms: 800 },
];
const done = status({
  type: "done",
  provider: "b",
  model: "m2",
  latency_ms: 10_850,
  first_token_ms: 10_200,
  tokens_in: 5,
  tokens_out: 9,
  cost_usd: 0,
  request_id: "r",
  attempts,
});

describe("applyFrame", () => {
  it("clears the partial answer on a reset and shows the detour", () => {
    const partial = play(
      status({ type: "trying_provider", provider: "a", model: "m1", attempt: 1 }),
      status({ type: "streaming", provider: "a", model: "m1" }),
      token("Half an ans"),
      status({ type: "watchdog_timeout", provider: "a", phase: "inter_token", timeout_s: 10 }),
      status({ type: "stream_reset", reason: "watchdog_timeout" }),
      status({ type: "switching_provider", from: "a", to: "b", reason: "watchdog_timeout" }),
    );
    expect(partial.text).toBe("");
    expect(partial.trace.resets).toBe(1);
    expect(partial.trace.hops).toMatchObject([{ provider: "a", state: "failed", detail: "Stream stalled for 10s" }]);

    const finished = [
      status({ type: "trying_provider", provider: "b", model: "m2", attempt: 2 }),
      status({ type: "streaming", provider: "b", model: "m2" }),
      token("Whole "),
      token("answer"),
      done,
      frame("message", "[DONE]"),
    ].reduce(applyFrame, partial);
    expect(finished).toMatchObject({ status: "done", text: "Whole answer" });
    expect(finished.trace.hops.map((hop) => hop.state)).toEqual(["failed", "succeeded"]);
    expect(finished.trace.hops[0]?.detail).toBe("Stream stalled for 10s");
    expect(describeTrace(finished.trace)).toBe("Answered by b after 1 detour in 10.8 s");
  });

  it("replaces the text with the checked version when citations arrive", () => {
    const turn = play(token("Yes [1] [9]"), frame("citations", { text: "Yes [1]", citations: [], removed_labels: [9] }));
    expect(turn.text).toBe("Yes [1]");
  });

  it("fails on a failed status, and [DONE] does not turn that into success", () => {
    const turn = play(
      status({ type: "trying_provider", provider: "a", model: "m1", attempt: 1 }),
      status({ type: "failed", message: "All providers failed", kind: "unavailable", attempts: [] }),
      frame("message", "[DONE]"),
    );
    expect(turn).toMatchObject({ status: "failed", error: "All providers failed" });
    expect(turn.trace.hops[0]?.state).toBe("failed");
  });

  it("does not look busy once a request ends before any provider was tried", () => {
    expect(describeTrace(EMPTY_TRACE)).toBe("Contacting the gateway");
    expect(describeTrace(closeTrace(EMPTY_TRACE, "failed"))).toBe("Ended before reaching a provider");
    expect(describeTrace(closeTrace(EMPTY_TRACE, "cancelled"))).toBe("Stopped before reaching a provider");
  });

  it("fails on an OpenAI-style error frame", () => {
    expect(play(token("x"), frame("message", { error: { message: "Broken" } }))).toMatchObject({
      status: "failed",
      error: "Broken",
    });
  });

  it("shows a skipped provider that was never tried", () => {
    const turn = play(status({ type: "switching_provider", from: "a", to: "b", reason: "circuit_open" }));
    expect(turn.trace.hops).toMatchObject([{ provider: "a", state: "skipped", reason: "circuit_open" }]);
  });

  it("remembers that an answer was cut off, until a reset starts it again", () => {
    const ended = (finish_reason: string) => frame("message", { choices: [{ delta: {}, finish_reason }] });
    const cut = play(token("Half an ans"), ended("length"), frame("message", "[DONE]"));
    expect(cut).toMatchObject({ status: "done", text: "Half an ans", cutOff: "length" });
    expect(play(token("x"), ended("content_filter")).cutOff).toBe("content_filter");
    expect(play(token("x"), ended("stop")).cutOff).toBeNull();
    expect(play(token("x"), ended("length"), status({ type: "stream_reset", reason: "connection" })).cutOff).toBeNull();
  });

  it("ignores chunks without content", () => {
    expect(play(frame("message", { choices: [] }), frame("message", { choices: [{ delta: { role: "assistant" } }] })).text).toBe("");
  });
});

describe("buildHistory", () => {
  const turn = (change: Partial<Turn>): Turn => ({ ...newTurn(1, "q", true), ...change });

  it("sends earlier answers, and leaves out turns that have none", () => {
    const history = buildHistory(
      [
        turn({ prompt: "one", text: "first", status: "done" }),
        turn({ prompt: "two", text: "half", status: "failed" }),
        turn({ prompt: "three", text: "", status: "stopped" }),
        turn({ prompt: "four", text: "partial", status: "stopped" }),
      ],
      "five",
    );
    expect(history.map((message) => message.content)).toEqual(["one", "first", "four", "partial", "five"]);
    expect(history.map((message) => message.role)).toEqual(["user", "assistant", "user", "assistant", "user"]);
  });
});
