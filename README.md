# SafeRoute

**Resilient Agentic Hybrid-RAG Platform** — a full-stack AI platform combining a fault-tolerant LLM Gateway, hybrid search RAG pipeline, and stateful agent orchestration behind one observable workspace.

## Architecture

1. **LLM Gateway (Reliability Layer)**
   - Unified OpenAI-compatible `/v1/chat/completions` interface across **OpenAI**, **Anthropic Claude**, and **Gemini**
   - Fail-fast handling for explicit errors (`400`, `401`/`403`, `429`, `5xx`)
   - **10s silent-stream watchdog** for stalled/hung streams with recovery and fallback
   - Proactive backend **rate-limit buffer** + **circuit breaker** (`Closed → Open → Half-Open`)
   - Token/cost tracking, latency logging, and live SSE "in-process" status events

2. **Hybrid RAG Pipeline (Knowledge Layer)**
   - Document ingestion, chunking, and embedding pipeline
   - Dense (`pgvector`) + sparse (`tsvector` / BM25) retrieval fused with **Reciprocal Rank Fusion (RRF)**
   - Inline citations, side-by-side **Retrieval Inspector**, and evaluation metrics (`Recall@K`, `MRR`)

3. **Agent Orchestrator & Workspace (Execution & UI Layer)**
   - Stateful multi-step agent using Hybrid RAG and custom tools with guardrails and persistent runs
   - Human-in-the-loop (HITL) approval checkpoints for side-effect actions
   - **Next.js + TypeScript** frontend with streaming chat, live status card, Run Viewer, and provider health dashboard

## Status

- [ ] Phase 1: LLM Gateway core, watchdog, rate-limit buffer, circuit breaker & SSE status events
- [ ] Phase 2: Hybrid RAG ingestion, retrieval (`pgvector` + `tsvector` + RRF) & evaluation harness
- [ ] Phase 3: Stateful Agent Orchestrator, HITL approvals & live Run Viewer
- [ ] Phase 4: Next.js dashboard polish, Docker setup, benchmarks & deployment
