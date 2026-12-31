"""Measures failover with injected faults: success rate and recovery time against no fallback.

Runs the real application (HTTP, gateway, PostgreSQL logging) on a loopback port with the built-in
mock providers, in a throwaway database. It makes no external calls.

    uv run python -m benchmarks.failover [--requests 20] [--out benchmarks]
"""

import argparse
import asyncio
import json
import logging
import math
import os
import platform
import time
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import asyncpg
import httpx
import uvicorn

from app.config import Settings
from app.main import create_app

# Shortened from the 10 s default so the run finishes quickly.
WATCHDOG_S = 0.5
MAX_CONCURRENT_ROWS = 6
PRIMARY, BACKUP = "mock-primary", "mock-backup"
NEVER_OPEN = 1_000_000
FAST_MODES = [
    "none",
    "bad_request",
    "auth",
    "rate_limited",
    "server_error",
    "connection",
    "disconnect_mid_stream",
]
STALL_MODES = ["stall_first_token", "stall_mid_stream"]
MID_STREAM_MODES = ["disconnect_mid_stream", "stall_mid_stream"]
ADMIN_URL = os.environ.get(
    "BENCH_DATABASE_ADMIN_URL", "postgresql://saferoute@127.0.0.1:55432/postgres"
)


@dataclass
class Sample:
    success: bool
    total_ms: float
    explicit_error: bool  # the client was told, rather than left with a truncated answer
    first_token_ms: float | None = None
    # Both start at the primary's last sign of progress: the attempt starting, or its last token.
    switch_ms: float | None = None  # until the backup attempt starts
    silence_ms: float | None = None  # until the backup's first token


@dataclass
class Row:
    mode: str
    client: str  # "events" understands stream_reset, "plain" is a standard OpenAI client
    fallback: bool
    samples: list[Sample] = field(repr=False)

    def summary(self) -> dict:
        # The watchdog wait is a setting, not a cost of switching.
        wait = WATCHDOG_S * 1000 if self.mode in STALL_MODES else 0
        switch = [s.switch_ms - wait for s in self.samples if s.switch_ms is not None]
        silence = [s.silence_ms for s in self.samples if s.silence_ms is not None]
        first = [s.first_token_ms for s in self.samples if s.first_token_ms is not None]
        return {
            "mode": self.mode,
            "client": self.client,
            "fallback": self.fallback,
            "requests": len(self.samples),
            "succeeded": sum(s.success for s in self.samples),
            "failed_with_explicit_error": sum(
                s.explicit_error for s in self.samples if not s.success
            ),
            "switch_overhead_p50_ms": percentile(switch, 50),
            "switch_overhead_p95_ms": percentile(switch, 95),
            "silence_p50_ms": percentile(silence, 50),
            "silence_p95_ms": percentile(silence, 95),
            "first_token_p50_ms": percentile(first, 50),
            "total_p50_ms": percentile([s.total_ms for s in self.samples], 50),
        }


def percentile(values: list[float], p: float) -> float | None:
    """Nearest rank, so every reported number is one that was measured."""
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)], 1)


@asynccontextmanager
async def temporary_database() -> AsyncIterator[str]:
    name = f"bench_{uuid4().hex[:12]}"

    async def admin(sql: str) -> None:
        conn = await asyncpg.connect(ADMIN_URL)
        try:
            await conn.execute(sql)
        finally:
            await conn.close()

    await admin(f'CREATE DATABASE "{name}"')
    try:
        yield f"{ADMIN_URL.rsplit('/', 1)[0]}/{name}"
    finally:
        await admin(f'DROP DATABASE "{name}" WITH (FORCE)')


@asynccontextmanager
async def running_app(database_url: str, **overrides) -> AsyncIterator[httpx.AsyncClient]:
    """The application on a free loopback port, and a client signed in as a new guest."""
    settings = Settings(
        _env_file=None,
        environment="test",
        database_url=database_url,
        embedding_backend="hash",
        first_token_timeout_s=WATCHDOG_S,
        inter_token_timeout_s=WATCHDOG_S,
        ip_requests_per_minute=1_000_000,
        ip_llm_requests_per_minute=1_000_000,
        **overrides,
    )
    app = create_app(settings)
    logging.getLogger().setLevel(logging.CRITICAL)  # injected faults are logged as errors
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_config=None))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            if task.done():
                raise RuntimeError("the application failed to start") from task.exception()
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}", timeout=30, trust_env=False
        ) as client:
            session = await client.post("/api/auth/guest", json={})
            session.raise_for_status()
            client.headers["Authorization"] = f"Bearer {session.json()['token']}"
            yield client
    finally:
        server.should_exit = True
        await asyncio.gather(task, return_exceptions=True)


async def set_failure(client: httpx.AsyncClient, mode: str) -> None:
    """Also clears the primary's breaker, cooldown and misconfigured state."""
    (await client.post("/api/providers/mock/failure", json={"mode": mode})).raise_for_status()


async def ask(client: httpx.AsyncClient, *, events: bool) -> Sample:
    body = {
        "stream": True,
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "What is a circuit breaker?"}],
    }
    headers = {"X-SafeRoute-Events": "true"} if events else {}
    started = time.perf_counter()
    first_token = progress = switched = recovered = None
    failed = finished = False
    text = ""

    def elapsed() -> float:
        return (time.perf_counter() - started) * 1000

    try:
        async with client.stream(
            "POST", "/v1/chat/completions", json=body, headers=headers
        ) as response:
            failed = response.status_code != 200
            event = "message"
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event = line.removeprefix("event:").strip()
                elif not line:
                    event = "message"
                elif line.startswith("data:"):
                    data = line.removeprefix("data:").strip()
                    if data == "[DONE]":
                        finished = True
                        continue
                    payload = json.loads(data)
                    if event == "status":
                        if payload["type"] == "trying_provider":
                            if payload["provider"] == PRIMARY:
                                progress = elapsed()
                            else:
                                switched = elapsed()
                        elif payload["type"] == "stream_reset":
                            text = ""
                        elif payload["type"] == "failed":
                            failed = True
                    elif "error" in payload:
                        failed = True
                    elif token := _content(payload):
                        text += token
                        now = elapsed()
                        first_token = first_token or now
                        if switched is None:
                            progress = now
                        elif recovered is None:
                            recovered = now
    except httpx.TransportError:
        pass  # neither finished nor an explicit error
    return Sample(
        success=finished and not failed and bool(text),
        total_ms=elapsed(),
        explicit_error=failed,
        first_token_ms=first_token,
        switch_ms=switched - progress if switched and progress else None,
        silence_ms=recovered - progress if recovered and progress else None,
    )


def _content(chunk: dict) -> str:
    choices = chunk.get("choices") or []
    return (choices[0].get("delta", {}).get("content") or "") if choices else ""


async def measure(url: str, mode: str, requests: int, *, fallback: bool, events: bool) -> Row:
    """Every request meets a primary that looks healthy, so each one pays for detection."""
    order = f"{PRIMARY},{BACKUP}" if fallback else PRIMARY
    async with running_app(
        url, provider_order=order, breaker_failure_threshold=NEVER_OPEN
    ) as client:
        await ask(client, events=events)  # warm up connections and code paths
        samples = []
        for _ in range(requests):
            await set_failure(client, mode)
            samples.append(await ask(client, events=events))
    return Row(mode, "events" if events else "plain", fallback, samples)


async def measure_breaker(url: str, requests: int) -> dict:
    """A primary that stays dead, with the default breaker: how many users wait for it?"""
    async with running_app(url, provider_order=f"{PRIMARY},{BACKUP}") as client:
        await ask(client, events=True)
        await set_failure(client, "stall_first_token")
        samples = [await ask(client, events=True) for _ in range(requests)]
    waits = [s.first_token_ms for s in samples if s.first_token_ms is not None]
    slow = [w for w in waits if w >= WATCHDOG_S * 1000]
    fast = [w for w in waits if w < WATCHDOG_S * 1000]
    return {
        "requests": requests,
        "succeeded": sum(s.success for s in samples),
        "waited_for_watchdog": len(slow),
        "first_token_p50_ms_before_open": percentile(slow, 50),
        "first_token_p50_ms_after_open": percentile(fast, 50),
    }


def _ms(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f} ms" if value >= 100 else f"{value:.1f} ms"


def _pair(row: dict, name: str) -> str:
    p50, p95 = row[f"{name}_p50_ms"], row[f"{name}_p95_ms"]
    return "-" if p50 is None else f"{_ms(p50)} / {_ms(p95)}"


def render(report: dict) -> str:
    rows, breaker = report["rows"], report["breaker"]
    lines = [
        "# Failover benchmark",
        "",
        f"Measured {report['measured_at']} on {report['machine']}, "
        f"{report['requests_per_row']} requests per row. Requests within a row ran one at a time, "
        f"with up to {MAX_CONCURRENT_ROWS} rows in parallel, each on its own app instance.",
        "",
        "The full application ran over loopback HTTP with PostgreSQL logging and **mock "
        "providers**. The numbers show SafeRoute's own detection and switching cost. They say "
        "nothing about the speed or reliability of real providers.",
        "",
        f"The watchdog was shortened to **{WATCHDOG_S:g} s** (the default is 10 s). The silence "
        "after a stall includes that wait, so expect about 9.5 s more with default settings.",
        "",
        "## Fault on every request",
        "",
        "The circuit breaker is held closed here, so every request has to detect the fault itself.",
        "",
        "| Fault in primary | Client | No fallback | With fallback | Switch overhead p50 / p95 "
        "| Silence p50 / p95 |",
        "|---|---|---|---|---|---|",
    ]
    baseline = {(r["mode"], r["client"]): r for r in rows if not r["fallback"]}
    for row in (r for r in rows if r["fallback"]):
        base = baseline[row["mode"], row["client"]]
        lines.append(
            f"| `{row['mode']}` | {row['client']} | {base['succeeded']}/{base['requests']} "
            f"| {row['succeeded']}/{row['requests']} | {_pair(row, 'switch_overhead')} "
            f"| {_pair(row, 'silence')} |"
        )
    failed = sum(r["requests"] - r["succeeded"] for r in rows)
    explicit = sum(r["failed_with_explicit_error"] for r in rows)
    lines += [
        "",
        "- **Switch overhead** runs from the primary's last sign of progress to the start of the "
        "backup attempt, minus the watchdog wait. This is SafeRoute's own cost, measured by the "
        "client.",
        "- **Silence** runs until the backup's first token. It includes the watchdog wait and the "
        "mock backup's fixed simulated delay of about 350 ms. A real backup would have its own.",
        f"- **Failures are explicit:** {explicit} of the {failed} failed requests ended with an "
        "error the client can detect.",
        "- **`events`** clients send `X-SafeRoute-Events: true` and can restart a partial answer. "
        "**`plain`** clients are standard OpenAI clients, which cannot, so a fault after the "
        "first token ends in an explicit error by design.",
        "- **`bad_request`** fails with or without fallback by design: the request itself is "
        "invalid, so another provider would not help.",
        "",
        "## Circuit breaker during an outage",
        "",
        f"The primary stalls permanently and the breaker uses its default settings. Of "
        f"{breaker['requests']} consecutive requests, {breaker['succeeded']} succeeded and "
        f"**{breaker['waited_for_watchdog']}** waited for the watchdog. Median time to first "
        f"token was {_ms(breaker['first_token_p50_ms_before_open'])} for those and "
        f"{_ms(breaker['first_token_p50_ms_after_open'])} once the breaker had opened.",
        "",
        "Reproduce with `uv run python -m benchmarks.failover` from `backend/`.",
        "",
    ]
    return "\n".join(lines)


async def run(requests: int) -> dict:
    cases = [(mode, True) for mode in FAST_MODES + STALL_MODES]
    cases += [(mode, False) for mode in MID_STREAM_MODES]
    slots = asyncio.Semaphore(MAX_CONCURRENT_ROWS)

    async def limited[T](work: Awaitable[T]) -> T:
        async with slots:
            return await work

    async with temporary_database() as url:
        *rows, breaker = await asyncio.gather(
            *(
                limited(measure(url, mode, requests, fallback=fallback, events=events))
                for mode, events in cases
                for fallback in (True, False)
            ),
            limited(measure_breaker(url, requests)),
        )
    return {
        "measured_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} CPUs, "
        f"Python {platform.python_version()}",
        "requests_per_row": requests,
        "watchdog_s": WATCHDOG_S,
        "rows": [r.summary() for r in rows],
        "breaker": breaker,
        "samples": [asdict(r) for r in rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requests", type=int, default=20, help="requests per row")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent)
    args = parser.parse_args()
    report = asyncio.run(run(args.requests))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out / "results.md").write_text(render(report))
    print(render(report))


if __name__ == "__main__":
    main()
