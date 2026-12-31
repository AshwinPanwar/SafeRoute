import { renderHook, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { useRun } from "./use-run";

const snapshot = (status: string, last_event_seq: number, steps: unknown[] = []) => ({
  id: "r1",
  task: "t",
  status,
  steps,
  last_event_seq,
  pending_approval: null,
  result: null,
  citations: [],
});

const step = (seq: number, position: number) =>
  `id: ${seq}\nevent: step\ndata: ${JSON.stringify({ step: { position, type: "tool", name: "s", status: "completed" } })}\n\n`;

/** Delivers its text, then either ends or breaks the connection. */
function eventStream(text: string, breaks: boolean) {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (!sent) {
        sent = true;
        controller.enqueue(new TextEncoder().encode(text));
      } else if (breaks) controller.error(new TypeError("network error"));
      else controller.close();
    },
  });
}

beforeEach(() => {
  localStorage.setItem("saferoute.session", JSON.stringify({ token: "t", user: { id: "u", email: null, is_guest: true } }));
});

it("resumes a dropped stream from the last event, without losing or repeating steps", async () => {
  const resumedFrom: (string | null)[] = [];
  let snapshots = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit) => {
      if (!url.endsWith("/events")) {
        snapshots++;
        return Response.json(snapshots === 1 ? snapshot("running", 1) : snapshot("completed", 5, [{ position: 1 }, { position: 2 }]));
      }
      resumedFrom.push(new Headers(init.headers).get("Last-Event-ID"));
      if (resumedFrom.length === 1) return new Response(eventStream(step(2, 1), true));
      // The server repeats event 2, which must not add a second step.
      const rest = `${step(2, 1)}${step(3, 2)}id: 4\nevent: run_completed\ndata: {"result":"ok","citations":[]}\n\n`;
      return new Response(eventStream(rest, false));
    }),
  );
  const { result } = renderHook(() => useRun("r1"));
  await waitFor(() => expect(result.current.connection).toBe("closed"));
  expect(resumedFrom).toEqual(["1", "2"]);
  expect(result.current.view?.run.steps).toHaveLength(2);
  expect(result.current.view?.run.status).toBe("completed");
});

it("counts a reopened stream as connected before any event arrives", async () => {
  let opened = 0;
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => {
      if (!url.endsWith("/events")) return Response.json(snapshot("awaiting_approval", 1));
      if (++opened < 3) throw new TypeError("refused");
      return new Response(new ReadableStream({ start() {} }));
    }),
  );
  const seen: string[] = [];
  const { result, unmount } = renderHook(() => {
    const run = useRun("r1");
    seen.push(run.connection);
    return run;
  });
  await waitFor(() => expect(result.current.connection).toBe("live"), { timeout: 5000 });
  expect(seen).toContain("reconnecting");
  expect(result.current.error).toBeNull();
  unmount();
}, 10_000);

it("stops at a 404 instead of retrying", async () => {
  const fetchMock = vi.fn(async () => Response.json({ error: { message: "Not found" } }, { status: 404 }));
  vi.stubGlobal("fetch", fetchMock);
  const { result } = renderHook(() => useRun("missing"));
  await waitFor(() => expect(result.current.connection).toBe("closed"));
  expect(result.current.error).toMatchObject({ status: 404 });
  expect(fetchMock).toHaveBeenCalledOnce();
});
