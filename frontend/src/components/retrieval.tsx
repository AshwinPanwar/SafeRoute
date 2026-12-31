"use client";

import Link from "next/link";
import { useRef, useState, type FormEvent } from "react";
import { api, isAbort } from "@/lib/api";
import { formatMs } from "@/lib/format";
import { describeRank, explainRrf, RRF_K } from "@/lib/rrf";
import type { RetrievalComparison, RetrievalMode, RetrievalResult, RetrievedChunk } from "@/lib/types";
import { useResource } from "@/lib/use-resource";
import { Button, EmptyState, ErrorNotice, Loading, Notice, Page } from "./ui";

const MODES: { mode: RetrievalMode; title: string; about: string; score: string }[] = [
  { mode: "vector", title: "Vector", about: "Finds similar meaning, even in other words.", score: "Similarity" },
  { mode: "keyword", title: "Keyword", about: "Finds the words themselves, including codes.", score: "Keyword score" },
  { mode: "hybrid", title: "Hybrid", about: "Merges both lists by rank.", score: "RRF score" },
];

export function RetrievalInspector() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [documentId, setDocumentId] = useState("");
  const [result, setResult] = useState<RetrievalComparison | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [active, setActive] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  const documents = useResource({ key: "documents", load: api.documents });
  const ready = documents.data?.filter((document) => document.status === "ready");

  async function search(text: string) {
    if (!text.trim()) return;
    controller.current?.abort();
    const current = new AbortController();
    controller.current = current;
    setBusy(true);
    setError(null);
    try {
      const next = await api.compare(
        { query: text.trim(), top_k: topK, ...(documentId && { document_ids: [documentId] }) },
        current.signal,
      );
      setResult(next);
      setActive(null);
    } catch (cause) {
      if (isAbort(cause)) return;
      setError(cause);
    }
    if (controller.current === current) setBusy(false);
  }

  const degraded = result && [result.hybrid, result.vector].find((item) => item.degraded);
  const found = result ? MODES.some(({ mode }) => result[mode].chunks.length > 0) : false;

  return (
    <Page
      title="Retrieval inspector"
      intro="Run one query through all three search methods and see which passages each one finds."
    >
      <form
        onSubmit={(event: FormEvent) => {
          event.preventDefault();
          void search(query);
        }}
        className="grid grid-cols-[minmax(0,1fr)_auto_auto] items-end gap-3 md:grid-cols-[minmax(0,1fr)_13rem_auto_auto]"
      >
        <label className="col-span-full font-semibold md:col-span-1">
          Query
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={500}
            placeholder="A question, or an exact code such as ERR-4012"
            className="field mt-1 font-normal"
          />
        </label>
        <label className="min-w-0 font-semibold">
          Search in
          <select value={documentId} onChange={(event) => setDocumentId(event.target.value)} className="field mt-1 font-normal">
            <option value="">All documents</option>
            {ready?.map((document) => (
              <option key={document.id} value={document.id}>
                {document.filename}
              </option>
            ))}
          </select>
        </label>
        <label className="font-semibold">
          Results
          <select
            value={topK}
            onChange={(event) => setTopK(Number(event.target.value))}
            className="field mt-1 font-normal"
          >
            {[3, 5, 10].map((count) => (
              <option key={count}>{count}</option>
            ))}
          </select>
        </label>
        <Button type="submit" disabled={busy || !query.trim()} className="min-h-10">
          {busy ? "Searching…" : "Compare"}
        </Button>
      </form>

      <div className="mt-6 space-y-5">
        {error !== null && <ErrorNotice error={error} onRetry={() => search(query)} />}
        {degraded && (
          <Notice tone="warn">
            <strong>Semantic search was unavailable.</strong> Hybrid results use keyword matches only.
            {degraded.degraded_reason && ` ${degraded.degraded_reason}`}
          </Notice>
        )}
        {busy && !result && <Loading label="Searching" />}
        {result && !found && (
          <EmptyState title={`Nothing matched “${result.query}”`}>
            <p>Try other words, or check on the Documents page that your files are ready.</p>
          </EmptyState>
        )}
        {result && found && (
          <>
            <p className="text-muted" aria-live="polite">
              Results for <span className="font-semibold break-words text-ink">{result.query}</span>. Point at a passage,
              or focus it, to find it in the other columns.
            </p>
            <div className={`grid gap-x-5 gap-y-8 lg:grid-cols-3 ${busy ? "opacity-60" : ""}`}>
              {MODES.map((column) => (
                <Column
                  key={column.mode}
                  {...column}
                  result={result[column.mode]}
                  all={result}
                  active={active}
                  onActive={setActive}
                />
              ))}
            </div>
          </>
        )}
        {!result && !busy && error === null && (
          <EmptyState title={ready?.length === 0 ? "Nothing to search yet" : "Compare the methods"}>
            {ready?.length === 0 ? (
              <p>
                <Link href="/documents" className="font-semibold text-accent underline">
                  Add a document
                </Link>{" "}
                and wait until it is ready.
              </p>
            ) : (
              <p>
                Try a question in your own words, then an exact identifier. Vector search tends to do better with the
                first, and keyword search with the second.
              </p>
            )}
          </EmptyState>
        )}
        <Explanation />
      </div>
    </Page>
  );
}

function Column({
  mode,
  title,
  about,
  score,
  result,
  all,
  active,
  onActive,
}: {
  mode: RetrievalMode;
  title: string;
  about: string;
  score: string;
  result: RetrievalResult;
  all: RetrievalComparison;
  active: string | null;
  onActive: (id: string | null) => void;
}) {
  return (
    <section aria-label={`${title} results`} className="min-w-0">
      <div className="mb-2 flex items-baseline justify-between gap-2 border-b-2 border-ink pb-1">
        <h2 className="text-lg font-bold">{title}</h2>
        <span className="text-sm text-muted tabular-nums">{formatMs(result.latency_ms)}</span>
      </div>
      <p className="mb-3 text-sm text-muted">{about}</p>
      {result.chunks.length === 0 ? (
        <p className="rounded border border-dashed border-strong-line p-4 text-muted">No matches.</p>
      ) : (
        <ol className="space-y-2">
          {result.chunks.map((chunk, i) => (
            <Result
              key={chunk.chunk_id}
              chunk={chunk}
              rank={i + 1}
              scoreLabel={score}
              mode={mode}
              all={all}
              highlighted={active === chunk.chunk_id}
              onActive={onActive}
            />
          ))}
        </ol>
      )}
    </section>
  );
}

function Result({
  chunk,
  rank,
  scoreLabel,
  mode,
  all,
  highlighted,
  onActive,
}: {
  chunk: RetrievedChunk;
  rank: number;
  scoreLabel: string;
  mode: RetrievalMode;
  all: RetrievalComparison;
  highlighted: boolean;
  onActive: (id: string | null) => void;
}) {
  const [open, setOpen] = useState(false);
  const working = mode === "hybrid" ? explainRrf(chunk) : null;
  return (
    <li
      onMouseEnter={() => onActive(chunk.chunk_id)}
      onMouseLeave={() => onActive(null)}
      className={`rounded border ${highlighted ? "border-accent bg-accent-wash ring-1 ring-accent" : "bg-surface"}`}
    >
      <button
        type="button"
        aria-expanded={open}
        onFocus={() => onActive(chunk.chunk_id)}
        onBlur={() => onActive(null)}
        onClick={() => setOpen(!open)}
        className="block w-full rounded p-3 text-left"
      >
        <span className="flex items-baseline gap-2">
          <span className="text-lg leading-none font-extrabold tabular-nums">{rank}</span>
          <span className="min-w-0 flex-1 font-semibold break-words">
            {chunk.heading ?? chunk.filename}
          </span>
        </span>
        <span className="mt-0.5 block text-sm break-words text-muted">
          {chunk.heading && chunk.filename}
          {chunk.page !== null && `${chunk.heading ? ", " : ""}page ${chunk.page}`}
        </span>
        <span className={`mt-2 text-sm break-words ${open ? "block whitespace-pre-wrap" : "line-clamp-3"}`}>{chunk.text}</span>
      </button>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 border-t px-3 py-2 text-sm">
        <dt className="text-muted">{scoreLabel}</dt>
        <dd className="text-right font-mono tabular-nums">{chunk.score.toFixed(4)}</dd>
        {working && <dd className="col-span-2 text-right font-mono text-[13px] text-muted">= {working}</dd>}
        {mode === "hybrid" ? (
          <>
            <dt className="text-muted">Vector rank</dt>
            <dd className="text-right font-semibold tabular-nums">{chunk.vector_rank ?? "not found"}</dd>
            <dt className="text-muted">Keyword rank</dt>
            <dd className="text-right font-semibold tabular-nums">{chunk.keyword_rank ?? "not found"}</dd>
          </>
        ) : (
          MODES.filter((other) => other.mode !== mode).map((other) => (
            <OtherRank key={other.mode} title={other.title} rank={describeRank(all, other.mode, chunk.chunk_id)} />
          ))
        )}
      </dl>
    </li>
  );
}

function OtherRank({ title, rank }: { title: string; rank: number | string }) {
  return (
    <>
      <dt className="text-muted">In {title.toLowerCase()}</dt>
      <dd className="text-right font-semibold tabular-nums">
        {typeof rank === "number" ? rank : <span className="font-normal text-muted">{rank}</span>}
      </dd>
    </>
  );
}

function Explanation() {
  return (
    <section className="max-w-3xl border-t pt-5">
      <h2 className="text-lg font-bold">How the hybrid list is made</h2>
      <p className="mt-1">
        Vector and keyword scores use different scales, so adding them would be meaningless. Reciprocal Rank Fusion
        ignores the scores and uses each passage’s position instead. A passage earns{" "}
        <code className="font-mono text-[0.92em]">1 / ({RRF_K} + rank)</code> from each list it appears in, and the sums
        decide the order.
      </p>
      <p className="mt-2 text-muted">
        Agreement therefore counts for a lot: a passage ranked 5th in both lists scores {(2 / (RRF_K + 5)).toFixed(4)},
        ahead of one ranked 1st in a single list, at {(1 / (RRF_K + 1)).toFixed(4)}. The cost is that RRF cannot tell a
        strong match from a weak one with the same rank.
      </p>
    </section>
  );
}
