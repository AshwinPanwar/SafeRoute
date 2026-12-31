"use client";

import { useCallback, useState, type KeyboardEvent, type ReactNode } from "react";
import { formatCost, formatCount, formatMs } from "@/lib/format";
import { bucketStep, niceTicks, segments } from "@/lib/scale";
import type { TimeBucket } from "@/lib/types";

const HEIGHT = 200;
const TOP = 10;
const BOTTOM = 26;
const RIGHT = 12;

interface Series {
  name: string;
  color: string;
  value: (bucket: TimeBucket) => number | null;
}

const LATENCY: Series[] = [
  { name: "p50", color: "var(--series-1)", value: (bucket) => bucket.p50_ms },
  { name: "p95", color: "var(--series-2)", value: (bucket) => bucket.p95_ms },
];
const COST: Series[] = [{ name: "Cost", color: "var(--series-1)", value: (bucket) => bucket.cost_usd }];

function useWidth() {
  const [width, setWidth] = useState(0);
  // A ref callback, because the plot can appear long after the component, when data first arrives.
  const ref = useCallback((element: HTMLDivElement) => {
    const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry!.contentRect.width)));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return { ref, width };
}

function timeLabel(time: number, hours: number): string {
  return new Date(time).toLocaleString(
    undefined,
    hours > 24 ? { month: "short", day: "numeric" } : { hour: "2-digit", minute: "2-digit" },
  );
}

function fullTime(time: number): string {
  return new Date(time).toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** A time chart with a crosshair that pointer and arrow keys share, and a table twin. */
function TimeChart({
  title,
  buckets,
  series,
  kind,
  format,
  formatTick,
  hours,
  empty,
}: {
  title: string;
  buckets: TimeBucket[];
  series: Series[];
  kind: "line" | "bar";
  format: (value: number | null) => string;
  formatTick: (value: number) => string;
  hours: number;
  empty: ReactNode;
}) {
  const { ref, width } = useWidth();
  const [active, setActive] = useState<number | null>(null);
  const points = buckets.map((bucket) => ({ bucket, time: Date.parse(bucket.bucket) })).sort((a, b) => a.time - b.time);
  const max = Math.max(0, ...points.flatMap(({ bucket }) => series.map((item) => item.value(bucket) ?? 0)));

  if (max === 0) {
    return (
      <Figure title={title}>
        <p className="flex min-h-40 items-center text-muted">{empty}</p>
      </Figure>
    );
  }

  const ticks = niceTicks(max);
  const top = ticks.at(-1)!;
  const left = Math.max(...ticks.map((tick) => formatTick(tick).length)) * 7.5 + 10;
  const step = bucketStep(points.map((point) => point.time));
  const start = points[0]!.time;
  const end = Math.max(points.at(-1)!.time, start);
  const inner = Math.max(0, width - left - RIGHT);
  const band = (inner * step) / (end - start + step);
  const x = (time: number) => left + band / 2 + ((time - start) / (end - start + step)) * inner;
  const y = (value: number) => TOP + (1 - value / top) * (HEIGHT - TOP - BOTTOM);
  const labelEvery = Math.max(1, Math.ceil(points.length / Math.max(1, Math.floor(inner / 80))));
  const current = active === null ? null : points[Math.min(active, points.length - 1)]!;

  function onKeyDown(event: KeyboardEvent) {
    const moves: Record<string, number> = {
      ArrowLeft: (active ?? points.length) - 1,
      ArrowRight: (active ?? -1) + 1,
      Home: 0,
      End: points.length - 1,
    };
    const next = moves[event.key];
    if (next === undefined) return;
    event.preventDefault();
    setActive(Math.min(points.length - 1, Math.max(0, next)));
  }

  return (
    <Figure
      title={title}
      legend={
        series.length > 1 &&
        series.map((item) => (
          <span key={item.name} className="flex items-center gap-1.5">
            <span aria-hidden="true" className="h-0.5 w-4" style={{ background: item.color }} />
            {item.name}
          </span>
        ))
      }
      table={
        <table className="w-full text-sm tabular-nums">
          <thead>
            <tr className="text-left">
              <th className="py-1 pr-4">Time</th>
              <th className="py-1 pr-4 text-right">Requests</th>
              {series.map((item) => (
                <th key={item.name} className="py-1 pr-1 text-right">
                  {item.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {points.map(({ bucket, time }) => (
              <tr key={time} className="border-t">
                <td className="py-1 pr-4 whitespace-nowrap">{fullTime(time)}</td>
                <td className="py-1 pr-4 text-right">{formatCount(bucket.requests)}</td>
                {series.map((item) => (
                  <td key={item.name} className="py-1 pr-1 text-right">
                    {format(item.value(bucket))}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      }
    >
      <div
        ref={ref}
        className="relative"
        style={{ height: HEIGHT }}
        tabIndex={0}
        role="group"
        aria-label={`${title} chart. Use the arrow keys to read each point.`}
        onKeyDown={onKeyDown}
        onBlur={() => setActive(null)}
        onPointerLeave={() => setActive(null)}
        onPointerMove={(event) => {
          const position = event.clientX - event.currentTarget.getBoundingClientRect().left;
          let nearest = 0;
          points.forEach((point, i) => {
            if (Math.abs(x(point.time) - position) < Math.abs(x(points[nearest]!.time) - position)) nearest = i;
          });
          setActive(nearest);
        }}
      >
        {width > 0 && (
          <svg width={width} height={HEIGHT} aria-hidden="true" className="block">
            {ticks.map((tick) => (
              <g key={tick}>
                <line x1={left} x2={width - RIGHT} y1={y(tick)} y2={y(tick)} stroke="var(--line)" />
                <text x={left - 8} y={y(tick) + 4} textAnchor="end" fontSize="12" fill="var(--muted)" className="tabular-nums">
                  {formatTick(tick)}
                </text>
              </g>
            ))}
            {points.map(
              (point, i) =>
                i % labelEvery === 0 && (
                  <text key={point.time} x={x(point.time)} y={HEIGHT - 6} textAnchor="middle" fontSize="12" fill="var(--muted)">
                    {timeLabel(point.time, hours)}
                  </text>
                ),
            )}
            {current && kind === "line" && (
              <line x1={x(current.time)} x2={x(current.time)} y1={TOP} y2={HEIGHT - BOTTOM} stroke="var(--strong-line)" />
            )}
            {kind === "line"
              ? series.map((item) =>
                  segments(
                    points.map((point) => ({ time: point.time, value: item.value(point.bucket) })),
                    step,
                  ).map((segment) => (
                    <g key={`${item.name}-${segment[0]!.time}`}>
                      <polyline
                        points={segment.map((point) => `${x(point.time)},${y(point.value!)}`).join(" ")}
                        fill="none"
                        stroke={item.color}
                        strokeWidth="2"
                        strokeLinejoin="round"
                        strokeLinecap="round"
                      />
                      {segment.length === 1 && <Dot x={x(segment[0]!.time)} y={y(segment[0]!.value!)} color={item.color} />}
                    </g>
                  )),
                )
              : points.map((point) => {
                  const value = series[0]!.value(point.bucket) ?? 0;
                  if (value === 0) return null;
                  const barWidth = Math.max(2, Math.min(24, band - 2));
                  const height = Math.max(1, HEIGHT - BOTTOM - y(value));
                  return (
                    <path
                      key={point.time}
                      d={roundedTop(x(point.time) - barWidth / 2, HEIGHT - BOTTOM - height, barWidth, height)}
                      fill={series[0]!.color}
                      opacity={current && current !== point ? 0.5 : 1}
                    />
                  );
                })}
            {current &&
              kind === "line" &&
              series.map((item) => {
                const value = item.value(current.bucket);
                return value !== null && <Dot key={item.name} x={x(current.time)} y={y(value)} color={item.color} />;
              })}
          </svg>
        )}
        <div role="status" className={current ? "" : "sr-only"}>
          {current && (
            <div
              className="pointer-events-none absolute top-0 z-10 rounded border border-strong-line bg-surface px-2.5 py-1.5 text-sm whitespace-nowrap shadow-md"
              style={x(current.time) > width / 2 ? { right: width - x(current.time) + 10 } : { left: x(current.time) + 10 }}
            >
              <p className="text-muted">{fullTime(current.time)}</p>
              {series.map((item) => (
                <p key={item.name} className="flex items-center gap-1.5">
                  <span aria-hidden="true" className="h-0.5 w-3" style={{ background: item.color }} />
                  <strong>{format(item.value(current.bucket))}</strong> {item.name}
                </p>
              ))}
              <p className="text-muted">
                {formatCount(current.bucket.requests)} {current.bucket.requests === 1 ? "request" : "requests"}
              </p>
            </div>
          )}
        </div>
      </div>
    </Figure>
  );
}

function Dot({ x, y, color }: { x: number; y: number; color: string }) {
  return <circle cx={x} cy={y} r="5" fill={color} stroke="var(--surface)" strokeWidth="2" />;
}

function roundedTop(x: number, y: number, width: number, height: number): string {
  const r = Math.min(4, width / 2, height);
  return `M${x},${y + height}V${y + r}Q${x},${y} ${x + r},${y}H${x + width - r}Q${x + width},${y} ${x + width},${y + r}V${y + height}Z`;
}

function Figure({
  title,
  legend,
  table,
  children,
}: {
  title: string;
  legend?: ReactNode;
  table?: ReactNode;
  children: ReactNode;
}) {
  return (
    <figure className="min-w-0 rounded border bg-surface p-4">
      <figcaption className="mb-3 flex flex-wrap items-baseline justify-between gap-x-4">
        <span className="font-bold">{title}</span>
        {legend && <span className="flex gap-4 text-sm text-muted">{legend}</span>}
      </figcaption>
      {children}
      {table && (
        <details className="mt-2">
          <summary className="w-fit text-sm font-semibold text-accent pointer-coarse:py-2">Show as table</summary>
          <div className="mt-1 max-h-60 overflow-auto" tabIndex={0} role="group" aria-label={`${title} data`}>
            {table}
          </div>
        </details>
      )}
    </figure>
  );
}

export function LatencyChart({ buckets, hours }: { buckets: TimeBucket[]; hours: number }) {
  return (
    <TimeChart
      title="Latency over time"
      buckets={buckets}
      series={LATENCY}
      kind="line"
      format={formatMs}
      formatTick={(ms) => (ms === 0 ? "0" : ms < 1000 ? `${ms} ms` : `${ms / 1000} s`)}
      hours={hours}
      empty="No finished requests in this period."
    />
  );
}

export function CostChart({ buckets, hours, requests }: { buckets: TimeBucket[]; hours: number; requests: number }) {
  return (
    <TimeChart
      title="Estimated cost over time"
      buckets={buckets}
      series={COST}
      kind="bar"
      format={formatCost}
      formatTick={formatCost}
      hours={hours}
      empty={
        requests > 0
          ? "No cost in this period. Mock and self-hosted providers are counted as free."
          : "No requests in this period."
      }
    />
  );
}

/** Every bar carries its value, so this one needs neither an axis nor a tooltip. */
export function ReasonBars({ rows }: { rows: { label: string; count: number }[] }) {
  const max = Math.max(1, ...rows.map((row) => row.count));
  return (
    <Figure title="Why providers failed or were skipped">
      {rows.length === 0 ? (
        <p className="text-muted">No provider was skipped or failed in this period.</p>
      ) : (
        <ul className="space-y-2.5">
          {rows.map((row) => (
            <li key={row.label}>
              <p className="flex justify-between gap-3 text-sm">
                <span className="min-w-0 break-words">{row.label}</span>
                <span className="font-semibold tabular-nums">{formatCount(row.count)}</span>
              </p>
              <div
                aria-hidden="true"
                className="mt-0.5 h-2 rounded-r"
                style={{ width: `${(row.count / max) * 100}%`, background: "var(--series-1)" }}
              />
            </li>
          ))}
        </ul>
      )}
    </Figure>
  );
}
