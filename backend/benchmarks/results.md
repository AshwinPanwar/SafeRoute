# Failover benchmark

Measured 2026-12-31 09:54 UTC on Linux x86_64, 12 CPUs, Python 3.12.15, 20 requests per row. Requests within a row ran one at a time, with up to 6 rows in parallel, each on its own app instance.

The full application ran over loopback HTTP with PostgreSQL logging and **mock providers**. The numbers show SafeRoute's own detection and switching cost. They say nothing about the speed or reliability of real providers.

The watchdog was shortened to **0.5 s** (the default is 10 s). The silence after a stall includes that wait, so expect about 9.5 s more with default settings.

## Fault on every request

The circuit breaker is held closed here, so every request has to detect the fault itself.

| Fault in primary | Client | No fallback | With fallback | Switch overhead p50 / p95 | Silence p50 / p95 |
|---|---|---|---|---|---|
| `none` | events | 20/20 | 20/20 | - | - |
| `bad_request` | events | 0/20 | 0/20 | - | - |
| `auth` | events | 0/20 | 20/20 | 0.6 ms / 1.6 ms | 351 ms / 353 ms |
| `rate_limited` | events | 0/20 | 20/20 | 0.6 ms / 1.6 ms | 352 ms / 353 ms |
| `server_error` | events | 0/20 | 20/20 | 0.4 ms / 1.0 ms | 351 ms / 354 ms |
| `connection` | events | 0/20 | 20/20 | 0.4 ms / 1.6 ms | 351 ms / 353 ms |
| `disconnect_mid_stream` | events | 0/20 | 20/20 | 0.4 ms / 0.6 ms | 351 ms / 352 ms |
| `stall_first_token` | events | 0/20 | 20/20 | 0.9 ms / 2.4 ms | 852 ms / 854 ms |
| `stall_mid_stream` | events | 0/20 | 20/20 | 1.3 ms / 2.5 ms | 852 ms / 854 ms |
| `disconnect_mid_stream` | plain | 0/20 | 0/20 | - | - |
| `stall_mid_stream` | plain | 0/20 | 0/20 | - | - |

- **Switch overhead** runs from the primary's last sign of progress to the start of the backup attempt, minus the watchdog wait. This is SafeRoute's own cost, measured by the client.
- **Silence** runs until the backup's first token. It includes the watchdog wait and the mock backup's fixed simulated delay of about 350 ms. A real backup would have its own.
- **Failures are explicit:** 260 of the 260 failed requests ended with an error the client can detect.
- **`events`** clients send `X-SafeRoute-Events: true` and can restart a partial answer. **`plain`** clients are standard OpenAI clients, which cannot, so a fault after the first token ends in an explicit error by design.
- **`bad_request`** fails with or without fallback by design: the request itself is invalid, so another provider would not help.

## Circuit breaker during an outage

The primary stalls permanently and the breaker uses its default settings. Of 20 consecutive requests, 20 succeeded and **5** waited for the watchdog. Median time to first token was 859 ms for those and 356 ms once the breaker had opened.

Reproduce with `uv run python -m benchmarks.failover` from `backend/`.
