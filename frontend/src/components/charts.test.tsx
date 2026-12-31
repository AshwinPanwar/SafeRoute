import { act, cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { LatencyChart } from "./charts";
import type { TimeBucket } from "@/lib/types";

afterEach(cleanup);

const bucket = (hour: number, p50: number | null): TimeBucket => ({
  bucket: `2026-01-01T0${hour}:00:00Z`,
  requests: p50 === null ? 0 : 2,
  failed: 0,
  p50_ms: p50,
  p95_ms: p50 === null ? null : p50 * 2,
  cost_usd: 0,
});

it("draws the plot when data arrives after an empty first render, and reads it by keyboard", async () => {
  const resize: ((entries: unknown[]) => void)[] = [];
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: (entries: unknown[]) => void) {
        resize.push(callback);
      }
      observe() {}
      disconnect() {}
    },
  );
  const { container, rerender } = render(<LatencyChart buckets={[bucket(1, null)]} hours={24} />);
  expect(screen.getByText("No finished requests in this period.")).toBeTruthy();

  rerender(<LatencyChart buckets={[bucket(1, 100), bucket(2, 200), bucket(3, null), bucket(4, 300)]} hours={24} />);
  expect(resize).toHaveLength(1);
  act(() => resize[0]!([{ contentRect: { width: 400 } }]));
  // Two segments for each of the two series, because the third bucket is empty.
  expect(container.querySelectorAll("polyline")).toHaveLength(4);

  screen.getByRole("group", { name: /arrow keys/ }).focus();
  await userEvent.keyboard("{End}");
  expect(screen.getByRole("status").textContent).toContain("300 ms");
});
