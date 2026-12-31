"""Compare vector, keyword and hybrid retrieval on the labelled queries.

    uv run python -m evals.run

Uses the real embedding model and the real pipeline, in a temporary database that is dropped
afterwards. Writes results.json and results.md next to this file.
"""

import asyncio
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import Any
from uuid import UUID, uuid4

import asyncpg

from app.config import Settings
from app.db import create_pool, migrate
from app.rag.embeddings import FastEmbedEmbedder
from app.rag.ingestion import IngestionService
from app.rag.service import RetrievalService
from evals.metrics import QuerySet, label_ranks, summarise

HERE = Path(__file__).parent
ADMIN_URL = os.environ.get(
    "EVAL_DATABASE_ADMIN_URL", "postgresql://saferoute@127.0.0.1:55432/postgres"
)
MODES = ("vector", "keyword", "hybrid")
METRICS = ("recall@1", "recall@3", "recall@5", "mrr@10")
INGESTION_TIMEOUT_S = 120


async def main() -> None:
    started = time.monotonic()
    query_set = QuerySet.model_validate_json((HERE / "queries.json").read_text())
    name = f"eval_{uuid4().hex[:12]}"
    admin = await asyncpg.connect(ADMIN_URL)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
        try:
            url = ADMIN_URL.rsplit("/", 1)[0] + f"/{name}"
            report = await evaluate(url, query_set)
        finally:
            await admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)')
    finally:
        await admin.close()
    (HERE / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    markdown = render(report)
    (HERE / "results.md").write_text(markdown)
    print(markdown)
    print(f"Finished in {time.monotonic() - started:.1f}s")


async def evaluate(url: str, query_set: QuerySet) -> dict[str, Any]:
    await migrate(url)
    # `_env_file=None`: a developer's .env must not change published numbers.
    settings = Settings(_env_file=None, database_url=url)
    embedder = FastEmbedEmbedder(settings.embedding_model)
    pool = await create_pool(settings)
    try:
        user_id = await pool.fetchval("INSERT INTO users (is_guest) VALUES (true) RETURNING id")
        await ingest_corpus(IngestionService(pool, embedder, settings), pool, user_id)
        chunks = await pool.fetch(
            "SELECT d.filename, c.text, c.token_count FROM chunks c "
            "JOIN documents d ON d.id = c.document_id"
        )
        check_labels(query_set, [(c["filename"], c["text"]) for c in chunks])

        service = RetrievalService(pool, embedder, settings)
        details = []
        latencies: dict[str, list[int]] = {mode: [] for mode in MODES}
        for query in query_set.queries:
            compared = await service.compare(user_id, query.query, top_k=10)
            ranks = {}
            for mode in MODES:
                found = [(c.filename, c.text) for c in compared[mode].chunks]
                ranks[mode] = label_ranks(query, found)
                latencies[mode].append(compared[mode].latency_ms)
            details.append(
                {"id": query.id, "category": query.category, "query": query.query, "ranks": ranks}
            )
    finally:
        await pool.close()

    categories = list(dict.fromkeys(q.category for q in query_set.queries))
    return {
        "date": datetime.now(UTC).date().isoformat(),
        "embedding_model": settings.embedding_model,
        "query_set_version": query_set.version,
        "corpus": {
            "documents": len({c["filename"] for c in chunks}),
            "chunks": len(chunks),
            "median_chunk_tokens": median(c["token_count"] for c in chunks),
        },
        "settings": {
            "chunk_target_tokens": settings.chunk_target_tokens,
            "chunk_overlap_tokens": settings.chunk_overlap_tokens,
            "candidates": settings.retrieval_candidates,
            "rrf_k": settings.rrf_k,
        },
        "median_latency_ms": {mode: median(values) for mode, values in latencies.items()},
        "queries_per_category": {
            c: sum(q.category == c for q in query_set.queries) for c in categories
        },
        "metrics": {
            group: {
                mode: summarise(
                    [d["ranks"][mode] for d in details if group in ("overall", d["category"])]
                )
                for mode in MODES
            }
            for group in ["overall", *categories]
        },
        "queries": details,
    }


async def ingest_corpus(service: IngestionService, pool: asyncpg.Pool, user_id: UUID) -> None:
    await service.start()
    try:
        await service.submit_samples(user_id)
        for path in sorted((HERE / "corpus").glob("*.md")):
            await service.submit(user_id, path.name, "text/markdown", path.read_bytes())
        async with asyncio.timeout(INGESTION_TIMEOUT_S):
            while await pool.fetchval(  # noqa: ASYNC110 - the status lives in the database
                "SELECT count(*) FROM documents WHERE status IN ('queued', 'processing')"
            ):
                await asyncio.sleep(0.1)
    finally:
        await service.stop()
    failed = await pool.fetch("SELECT filename, error FROM documents WHERE status = 'failed'")
    if failed:
        raise RuntimeError(f"Ingestion failed: {[tuple(row) for row in failed]}")


def check_labels(query_set: QuerySet, chunks: list[tuple[str, str]]) -> None:
    """A label that no chunk contains would silently count as a miss for every method."""
    missing = [query.id for query in query_set.queries if None in label_ranks(query, chunks)]
    if missing:
        raise RuntimeError(f"No chunk contains the labelled quote for: {', '.join(missing)}")


def render(report: dict[str, Any]) -> str:
    corpus, settings = report["corpus"], report["settings"]
    counts = report["queries_per_category"]
    lines = [
        "# Retrieval evaluation",
        "",
        "Generated by `uv run python -m evals.run`. Do not edit by hand.",
        "",
        f"- Date: {report['date']}",
        f"- Embedding model: `{report['embedding_model']}`",
        f"- Corpus: {corpus['documents']} synthetic documents, {corpus['chunks']} chunks, "
        f"median {corpus['median_chunk_tokens']:g} tokens",
        f"- Queries: {sum(counts.values())} "
        f"({', '.join(f'{n} {category}' for category, n in counts.items())}), "
        f"set version {report['query_set_version']}",
        f"- Settings: chunk target {settings['chunk_target_tokens']}, overlap "
        f"{settings['chunk_overlap_tokens']}, {settings['candidates']} candidates per search, "
        f"RRF k = {settings['rrf_k']}",
        "- Median latency: "
        + ", ".join(f"{mode} {ms:g} ms" for mode, ms in report["median_latency_ms"].items()),
    ]
    for group, by_mode in report["metrics"].items():
        best = {metric: max(by_mode[mode][metric] for mode in MODES) for metric in METRICS}
        lines += [
            "",
            f"## {group.capitalize()}",
            "",
            "| Method | Recall@1 | Recall@3 | Recall@5 | MRR@10 |",
            "|---|---|---|---|---|",
        ]
        for mode in MODES:
            cells = [
                f"**{value:.3f}**" if value == best[metric] else f"{value:.3f}"
                for metric, value in by_mode[mode].items()
            ]
            lines.append(f"| {mode.capitalize()} | {' | '.join(cells)} |")
    lines += [
        "",
        "## Queries hybrid did not answer at rank 1",
        "",
        "Rank of each labelled passage; `-` means it was not in the top 10.",
        "",
        "| Query | Vector | Keyword | Hybrid |",
        "|---|---|---|---|",
    ]
    for item in report["queries"]:
        if 1 not in item["ranks"]["hybrid"]:
            ranks = [
                ", ".join("-" if r is None else str(r) for r in item["ranks"][mode])
                for mode in MODES
            ]
            lines.append(f"| {item['query']} | {' | '.join(ranks)} |")
    smallest = min(counts.values())
    lines += [
        "",
        "## Reading these numbers",
        "",
        f"The set is small and synthetic: one query moves a category by up to "
        f"{100 / smallest:.0f} percentage points, so small gaps are not significant. The labels "
        "were written before the first run and by the same author as the corpus. The results "
        "compare the three methods on this corpus and do not predict quality on other documents.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    asyncio.run(main())
