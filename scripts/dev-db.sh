#!/usr/bin/env bash
# Runs a private PostgreSQL + pgvector cluster on port 55432 without Docker or sudo.
# It listens on 127.0.0.1 only and never touches a system PostgreSQL server.
# Usage: scripts/dev-db.sh {start|stop|status|createdb NAME}
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
data="$root/.pgdata"
port="${SAFEROUTE_DB_PORT:-55432}"
control="$(ls /usr/share/postgresql/*/extension/vector.control 2>/dev/null | sort -V | tail -1 || true)"
[[ -n "$control" ]] || { echo "pgvector not found. Install it or use docker compose." >&2; exit 1; }
bin="/usr/lib/postgresql/$(basename "$(dirname "$(dirname "$control")")")/bin"

case "${1:-start}" in
  start)
    if [[ ! -f "$data/PG_VERSION" ]]; then
      "$bin/initdb" -D "$data" -U saferoute --auth=trust -E UTF8 --locale=C.UTF-8 >/dev/null
    fi
    "$bin/pg_ctl" -D "$data" status >/dev/null 2>&1 ||
      "$bin/pg_ctl" -D "$data" -w -l "$data/server.log" \
        -o "-p $port -c listen_addresses=127.0.0.1 -c unix_socket_directories=''" start >/dev/null
    "$bin/createdb" -h 127.0.0.1 -p "$port" -U saferoute saferoute 2>/dev/null || true
    echo "postgresql://saferoute@127.0.0.1:$port/saferoute" ;;
  stop) "$bin/pg_ctl" -D "$data" -m fast stop ;;
  status) "$bin/pg_ctl" -D "$data" status ;;
  createdb) "$bin/createdb" -h 127.0.0.1 -p "$port" -U saferoute "$2" ;;
  *) echo "Usage: $0 {start|stop|status|createdb NAME}" >&2; exit 2 ;;
esac
