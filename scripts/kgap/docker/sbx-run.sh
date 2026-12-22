#!/bin/sh
# Entry point of the kgap sandbox images (scripts/kgap/docker/sbx*.Dockerfile, harness.py "docker" runtimes).
# Starts the services named in KGAP_SERVICES (pg, redis) inside the container, then runs the harness's runner script
# /tmp/kgap_run.py (copied in with docker cp between docker create and docker start; piping it through stdin with
# docker run -i lost the end of input in about 1 run of 20 under parallel load, and the run hung) with the command
# given as arguments, in the empty folder /tmp/w. The container runs without network and without host mounts.
set -e
for s in $KGAP_SERVICES; do
  case "$s" in
    pg)
      pg_ctl -D /opt/pgdata -w -t 30 -l /tmp/pg.log \
        -o "-c listen_addresses=127.0.0.1 -c port=5432 -k /tmp -c fsync=off -c synchronous_commit=off -c full_page_writes=off" \
        start >/dev/null
      ;;
    redis)
      mods=""
      for m in /usr/local/lib/redis/modules/*.so; do mods="$mods --loadmodule $m"; done
      # shellcheck disable=SC2086
      redis-server --bind 127.0.0.1 --port 6379 --save "" --appendonly no --daemonize yes \
        --logfile /tmp/redis.log --dir /tmp $mods
      i=0
      until redis-cli -h 127.0.0.1 -p 6379 ping >/dev/null 2>&1; do
        i=$((i + 1)); [ "$i" -gt 300 ] && { echo "redis did not start" >&2; cat /tmp/redis.log >&2; exit 3; }
        sleep 0.1
      done
      ;;
    "") ;;
    *) echo "unknown service $s" >&2; exit 2 ;;
  esac
done
mkdir -p /tmp/w
[ -f /tmp/kgap_run.py ] || { echo "no /tmp/kgap_run.py (copy it in with docker cp before docker start)" >&2; exit 2; }
cd /tmp/w
exec "$@" /tmp/kgap_run.py
