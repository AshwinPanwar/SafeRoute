import { describe, expect, it } from "vitest";
import { formatCost, formatMs, formatPercent, revealInvisible } from "./format";
import { explainRrf } from "./rrf";
import { bucketStep, niceTicks, segments } from "./scale";
import type { RetrievedChunk } from "./types";

describe("format", () => {
  it("never shows a small cost as free", () => {
    expect([0, 0.0000004, 0.000042, 0.0123, 1.5].map(formatCost)).toEqual(["$0", "<$0.000001", "$0.000042", "$0.012", "$1.50"]);
  });

  it("does not round failures away", () => {
    expect([1, 0.99999, 0.875].map(formatPercent)).toEqual(["100%", "99.9%", "87.5%"]);
  });

  it("scales durations", () => {
    expect([null, 420, 1500, 12_340, 125_000].map(formatMs)).toEqual(["–", "420 ms", "1.50 s", "12.3 s", "2m 5s"]);
  });

  it("exposes characters that could disguise an approved argument", () => {
    expect(revealInvisible("pay\u202Egro\u200B.com\n\tok é")).toBe("pay⟨U+202E⟩gro⟨U+200B⟩.com\n\tok é");
  });

  it.each([0x00a0, 0x00ad, 0x034f, 0x115f, 0x1160, 0x180b, 0x2003, 0x2028, 0x2029, 0x2800, 0x3000, 0x3164, 0xfe0f, 0xffa0, 0xe0041, 0xe0141])(
    "exposes blank character %i",
    (code) => {
      const hex = code.toString(16).toUpperCase().padStart(4, "0");
      expect(revealInvisible(`a${String.fromCodePoint(code)}b`)).toBe(`a⟨U+${hex}⟩b`);
    },
  );
});

describe("explainRrf", () => {
  const chunk = (vector_rank: number | null, keyword_rank: number | null, score: number) =>
    ({ vector_rank, keyword_rank, score }) as RetrievedChunk;

  it("shows the sum only when it reproduces the score", () => {
    expect(explainRrf(chunk(1, 3, 1 / 61 + 1 / 63))).toBe("1/(60+1) + 1/(60+3)");
    expect(explainRrf(chunk(null, 2, 1 / 62))).toBe("1/(60+2)");
    expect(explainRrf(chunk(1, 3, 0.9))).toBeNull();
    expect(explainRrf(chunk(null, null, 0))).toBeNull();
  });
});

describe("chart scales", () => {
  it("covers the maximum with round ticks", () => {
    for (const max of [0.00003, 0.7, 1, 9, 10, 1234, 10_050]) {
      const ticks = niceTicks(max);
      expect(ticks[0]).toBe(0);
      expect(ticks.at(-1)).toBeGreaterThanOrEqual(max);
      expect(ticks.length).toBeLessThanOrEqual(6);
    }
    expect(niceTicks(1234)).toEqual([0, 500, 1000, 1500]);
  });

  it("breaks the line at missing and empty buckets", () => {
    const at = (time: number, value: number | null) => ({ time, value });
    const points = [at(0, 1), at(1, 2), at(3, 3), at(4, null), at(5, 4)];
    expect(bucketStep(points.map((point) => point.time))).toBe(1);
    expect(segments(points, 1).map((segment) => segment.map((point) => point.time))).toEqual([[0, 1], [3], [5]]);
  });
});
