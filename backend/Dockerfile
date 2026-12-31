FROM ghcr.io/astral-sh/uv:0.13.1-python3.12-trixie-slim AS build
WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
# Downloaded at build time so a cold start needs no network access to the model host.
ENV FASTEMBED_CACHE_PATH=/srv/models
RUN .venv/bin/python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

FROM python:3.12-slim-trixie
WORKDIR /srv
RUN useradd --system --uid 10001 --no-create-home saferoute
COPY --from=build /srv/.venv ./.venv
COPY --from=build --chown=saferoute /srv/models ./models
COPY app ./app
# Production by default, so an image started without AUTH_SECRET refuses to run instead of signing
# tokens with the public development secret.
ENV ENVIRONMENT=production \
    PATH=/srv/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FASTEMBED_CACHE_PATH=/srv/models \
    HF_HUB_OFFLINE=1 \
    PORT=8000
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --start-interval=2s \
  CMD python -c "import os, urllib.request as u; u.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=4)"
# One worker: breaker and rate-budget state is in memory (architecture section 3.9).
# Proxy headers are off because app/limits.py parses X-Forwarded-For itself, trusting only
# TRUSTED_PROXY_HOPS entries. Docker kills the container 10 seconds after asking it to stop, so
# open streams get 5 and the rest is left for saving the state of runs and uploads.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port \"$PORT\" --workers 1 --no-proxy-headers --timeout-graceful-shutdown 5"]
