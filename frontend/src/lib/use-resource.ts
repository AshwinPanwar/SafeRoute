"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const MAX_BACKOFF_MS = 60_000;

interface Loaded<T> {
  key: string;
  data: T | null;
  error: unknown;
}

interface Options<T> {
  /** Changing the key loads again. The previous data stays available, marked `stale`. */
  key: string;
  load: (signal: AbortSignal) => Promise<T>;
  /** Milliseconds until the next poll, or null to stop. */
  pollMs?: (data: T) => number | null;
}

/** Loads and optionally polls. A failed poll keeps the last good data, and backs off. */
export function useResource<T>({ key, load, pollMs }: Options<T>) {
  const [state, setState] = useState<Loaded<T>>({ key, data: null, error: null });
  const [version, setVersion] = useState(0);
  const latest = useRef({ load, pollMs });

  useEffect(() => {
    latest.current = { load, pollMs };
  });

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let failures = 0;

    const schedule = (ms: number | null | undefined) => {
      if (ms != null && !signal.aborted) timer = setTimeout(run, ms);
    };
    let interval = 5_000;
    let attempted = false;

    async function run() {
      if (document.hidden && attempted) return schedule(interval);
      attempted = true;
      try {
        const data = await latest.current.load(signal);
        if (signal.aborted) return;
        failures = 0;
        setState({ key, data, error: null });
        const next = latest.current.pollMs?.(data);
        interval = next ?? interval;
        schedule(next);
      } catch (error) {
        if (signal.aborted) return;
        failures++;
        setState((previous) => ({ ...previous, error }));
        if (latest.current.pollMs) schedule(Math.min(interval * 2 ** failures, MAX_BACKOFF_MS));
      }
    }

    void run();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [key, version]);

  const refresh = useCallback(() => setVersion((n) => n + 1), []);
  const mutate = useCallback((change: (data: T) => T) => {
    setState((previous) => (previous.data === null ? previous : { ...previous, data: change(previous.data) }));
  }, []);

  return {
    data: state.data,
    error: state.error,
    loading: state.data === null && state.error === null,
    stale: state.key !== key,
    refresh,
    mutate,
  };
}
