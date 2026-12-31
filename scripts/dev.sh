#!/usr/bin/env bash
# Runs the database, the API on :8000 and the UI on :3100. Ctrl-C stops what this script started.
# Set DATABASE_URL to use your own PostgreSQL (with pgvector) instead of scripts/dev-db.sh.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
api_port=8000
ui_port=3100
pids=()
started_db=false

cleanup() {
  trap - EXIT INT TERM
  # Each service leads its own process group, so this reaches its children and nothing else.
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if $started_db; then "$root/scripts/dev-db.sh" stop; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

for port in "$api_port" "$ui_port"; do
  if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
    echo "Port $port is already in use. Stop that program first." >&2
    exit 1
  fi
done

if [[ -z "${DATABASE_URL:-}" ]]; then
  "$root/scripts/dev-db.sh" status >/dev/null 2>&1 || started_db=true
  DATABASE_URL="$("$root/scripts/dev-db.sh" start)"
  export DATABASE_URL
fi
export FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$root/.fastembed_cache}"

(cd "$root/backend" && uv sync --locked --quiet)
[[ -d "$root/frontend/node_modules" ]] || (cd "$root/frontend" && pnpm install --frozen-lockfile)

cd "$root/backend"
setsid uv run uvicorn app.main:app --host 127.0.0.1 --port "$api_port" \
  --timeout-graceful-shutdown 3 &
pids+=($!)
cd "$root/frontend"
NEXT_PUBLIC_API_URL="http://localhost:$api_port" setsid pnpm exec next dev --port "$ui_port" &
pids+=($!)

echo "UI: http://localhost:$ui_port   API: http://localhost:$api_port/docs"
wait -n # returns when either service exits; cleanup then stops the other
