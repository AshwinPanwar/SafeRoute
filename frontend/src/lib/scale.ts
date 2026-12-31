/** Round tick values from zero to at least `max`. */
export function niceTicks(max: number, count = 4): number[] {
  if (!(max > 0)) return [0, 1];
  const rough = max / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].map((factor) => factor * power).find((candidate) => candidate >= rough * 0.999)!;
  const ticks = [];
  for (let i = 0; i * step < max + step * 0.999; i++) ticks.push(Number((i * step).toPrecision(12)));
  return ticks;
}

/**
 * Splits points into runs with no hole between them. The API may leave out empty buckets, and a
 * line drawn across one would claim latency for a time when nothing was measured.
 */
export function segments<T extends { time: number; value: number | null }>(points: T[], step: number): T[][] {
  const result: T[][] = [];
  let previous: T | null = null;
  for (const point of points) {
    if (point.value === null) {
      previous = null;
      continue;
    }
    if (previous && point.time - previous.time <= step * 1.5) result.at(-1)!.push(point);
    else result.push([point]);
    previous = point;
  }
  return result;
}

/** The smallest distance between neighbouring times, which is the bucket size. */
export function bucketStep(times: number[]): number {
  let step = Infinity;
  for (let i = 1; i < times.length; i++) step = Math.min(step, times[i]! - times[i - 1]!);
  return Number.isFinite(step) && step > 0 ? step : 3_600_000;
}
