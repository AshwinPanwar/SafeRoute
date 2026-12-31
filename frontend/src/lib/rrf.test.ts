import { expect, it } from "vitest";
import { describeRank } from "./rrf";
import type { RetrievalComparison, RetrievalMode } from "./types";

const result = (mode: RetrievalMode, ids: string[]) => ({
  mode,
  chunks: ids.map((chunk_id) => ({ chunk_id })),
});

it("tells a passage that was cut off from one the method never found", () => {
  const all = {
    query: "ERR-4012",
    vector: result("vector", ["a", "b"]),
    keyword: result("keyword", ["c"]),
    hybrid: result("hybrid", ["c", "a"]),
  } as unknown as RetrievalComparison;
  expect(describeRank(all, "hybrid", "a")).toBe(2);
  expect(describeRank(all, "vector", "c")).toBe("not in top 2");
  expect(describeRank(all, "keyword", "a")).toBe("not found");
});
