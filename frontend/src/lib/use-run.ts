"use client";

import { useCallback, useEffect, useReducer, useState } from "react";
import { api, ApiError, stream } from "./api";
import { applyRunEvent, applySnapshot, isTerminal, type RunView } from "./run-reducer";
import type { SSEEvent } from "./sse";
import type { Run } from "./types";

export type Connection = "connecting" | "live" | "reconnecting" | "closed";

// Three missed 15s heartbeats.
const IDLE_TIMEOUT_MS = 45_000;
const MAX_BACKOFF_MS = 15_000;

type Action = { snapshot: Run } | { event: SSEEvent };

function reduce(view: RunView | null, action: Action): RunView | null {
  if ("event" in action) return view && applyRunEvent(view, action.event);
  return applySnapshot(view, action.snapshot);
}

function pause(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    const finish = () => {
      clearTimeout(timer);
      signal.removeEventListener("abort", finish);
      resolve();
    };
    const timer = setTimeout(finish, ms);
    signal.addEventListener("abort", finish);
  });
}

/**
 * Follows one run: a snapshot first, then stored events after it. The snapshot's sequence number
 * is where the stream starts, so a reload mid-run neither misses nor repeats a step. A dropped
 * connection resumes from the last event received.
 */
export function useRun(id: string) {
  const [view, dispatch] = useReducer(reduce, null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [error, setError] = useState<unknown>(null);
  const [attempt, setAttempt] = useState(0);

  const refresh = useCallback(async () => {
    dispatch({ snapshot: await api.run(id) });
  }, [id]);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;

    async function follow() {
      let failures = 0;
      let lastEventId: number | null = null;
      while (!signal.aborted) {
        try {
          if (lastEventId === null) {
            const run = await api.run(id, signal);
            dispatch({ snapshot: run });
            setError(null);
            if (isTerminal(run.status)) return setConnection("closed");
            lastEventId = run.last_event_seq;
          }
          const headers: Record<string, string> = { Accept: "text/event-stream", "Last-Event-ID": String(lastEventId) };
          // Not only on an event: a run waiting for approval can be silent for hours.
          const onOpen = () => {
            setConnection("live");
            setError(null);
          };
          // Opening alone proves little, so the retry delay starts over only once bytes arrive.
          const onBytes = () => {
            failures = 0;
          };
          const path = `/api/runs/${encodeURIComponent(id)}/events`;
          for await (const event of stream(path, { headers, signal }, IDLE_TIMEOUT_MS, { onOpen, onBytes })) {
            lastEventId = Number(event.id) || lastEventId;
            dispatch({ event });
            // Events do not carry running totals, and a paused run can sit here for hours.
            if (event.event === "approval_requested") void refresh().catch(() => undefined);
          }
          // A clean close follows a terminal event. A fresh snapshot confirms it and has final totals.
          lastEventId = null;
          failures++;
        } catch (cause) {
          if (signal.aborted) return;
          failures++;
          setError(cause);
          // Other 4xx answers will not fix themselves.
          if (cause instanceof ApiError && cause.status >= 400 && cause.status < 500 && cause.status !== 429) {
            return setConnection("closed");
          }
        }
        if (signal.aborted) return;
        if (failures > 1) setConnection("reconnecting");
        await pause(failures <= 1 ? 100 : Math.min(500 * 2 ** failures, MAX_BACKOFF_MS), signal);
      }
    }

    void follow();
    return () => controller.abort();
  }, [id, attempt, refresh]);

  const retry = useCallback(() => {
    setError(null);
    setConnection("connecting");
    setAttempt((n) => n + 1);
  }, []);

  return { view, connection, error, refresh, retry };
}
