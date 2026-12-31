import type { RetrievalComparison, RetrievalMode, RetrievedChunk } from "./types";

/** The constant from the design. The page checks it against the score before showing its working. */
export const RRF_K = 60;

export function rrfTerms(chunk: RetrievedChunk): string[] {
  return [chunk.vector_rank, chunk.keyword_rank]
    .filter((rank) => rank !== null)
    .map((rank) => `1/(${RRF_K}+${rank})`);
}

/** The sum behind a hybrid score, or null when it does not reproduce the score the API sent. */
export function explainRrf(chunk: RetrievedChunk): string | null {
  const ranks = [chunk.vector_rank, chunk.keyword_rank].filter((rank) => rank !== null);
  if (ranks.length === 0) return null;
  const sum = ranks.reduce((total, rank) => total + 1 / (RRF_K + rank), 0);
  return Math.abs(sum - chunk.score) < 1e-4 ? rrfTerms(chunk).join(" + ") : null;
}

/** Where another method placed a passage. */
export function describeRank(all: RetrievalComparison, mode: RetrievalMode, id: string): number | string {
  const ids = all[mode].chunks.map((chunk) => chunk.chunk_id);
  const index = ids.indexOf(id);
  if (index !== -1) return index + 1;
  // A list shorter than the longest one ran out of matches, so the passage was not just cut off.
  const longest = Math.max(all.vector.chunks.length, all.keyword.chunks.length, all.hybrid.chunks.length);
  return ids.length < longest ? "not found" : `not in top ${ids.length}`;
}
