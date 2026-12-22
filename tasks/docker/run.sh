#!/bin/sh
# Entry point: starts PostgreSQL inside the container when KGAP_SERVICES names it, then runs /tmp/kgap_run.py
# (copied in with docker cp) in the empty folder /tmp/w with the interpreter given as arguments.
set -e
for s in $KGAP_SERVICES; do
  case "$s" in
    pg)
      pg_ctl -D /opt/pgdata -w -t 30 -l /tmp/pg.log \
        -o "-c listen_addresses=127.0.0.1 -c port=5432 -k /tmp -c fsync=off -c synchronous_commit=off -c full_page_writes=off" \
        start >/dev/null
      ;;
    *) echo "unknown service $s" >&2; exit 2 ;;
  esac
done
mkdir -p /tmp/w
[ -f /tmp/kgap_run.py ] || { echo "no /tmp/kgap_run.py" >&2; exit 2; }
cd /tmp/w
exec "$@" /tmp/kgap_run.py
