#!/usr/bin/env bash
set -uo pipefail
PREFIX="${1:?usage: crash-check.sh <task directory name>}"
for _ in $(seq 1 60); do
  SIM=$(docker ps --format '{{.Names}}' | grep "^${PREFIX}.*env-simulator-1$" | head -1)
  MAIN=$(docker ps --format '{{.Names}}' | grep "^${PREFIX}.*env-main-1$" | head -1)
  [[ -n $SIM && -n $MAIN ]] && break
  sleep 3
done
[[ -n $SIM && -n $MAIN ]] || { echo "containers of $PREFIX never came up"; exit 1; }
for _ in $(seq 1 60); do
  docker exec "$MAIN" curl -fsS -m 3 http://simulator:8765/healthz >/dev/null 2>&1 && break
  sleep 3
done
completed() { docker exec "$SIM" sh -c 'grep -c "\"event\": \"completed\"" /runs/events.jsonl 2>/dev/null || true'; }
for _ in $(seq 1 40); do
  n=$(completed)
  [[ ${n:-0} -ge 1 ]] && break
  sleep 3
done
echo "== before the crash, in $SIM:"
docker exec "$SIM" sh -c 'pgrep -af "[m]2a_server|[p]lanner_service" | cut -c1-110 | sed "s/^/   /"; echo "   /runs: $(ls /runs | tr "\n" " ")"; echo "   completed actions in the journal: $(grep -c "\"event\": \"completed\"" /runs/events.jsonl 2>/dev/null)"'
echo "== killing the server and its planner service in the simulator container ($(date +%H:%M:%S))"
docker exec "$SIM" pkill -KILL -f "[m]2a_server"
docker exec "$SIM" pkill -KILL -f "[p]lanner_service"
sleep 3
echo "== after:"
docker exec "$SIM" sh -c 'pgrep -af "[m]2a_server|[p]lanner_service" | cut -c1-110 | sed "s/^/   still running: /"; echo "   /runs: $(ls /runs | tr "\n" " ")"; test -f /runs/finalized && echo "   finalized exists (unexpected)" || echo "   no result file, as intended"'
echo "   the main container can no longer reach it: $(docker exec "$MAIN" sh -c 'curl -s -o /dev/null -m 3 -w "http %{http_code}" http://simulator:8765/healthz; true')"
