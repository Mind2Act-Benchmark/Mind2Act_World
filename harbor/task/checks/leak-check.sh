#!/usr/bin/env bash
set -uo pipefail
PREFIX="${1:?usage: leak-check.sh <task directory name>}"
for _ in $(seq 1 60); do
  MAIN=$(docker ps --format '{{.Names}}' | grep "^${PREFIX}.*env-main-1$" | head -1)
  SIM=$(docker ps --format '{{.Names}}' | grep "^${PREFIX}.*env-simulator-1$" | head -1)
  [[ -n $MAIN && -n $SIM ]] && break
  sleep 3
done
[[ -n $MAIN && -n $SIM ]] || { echo "containers of $PREFIX never came up"; exit 1; }
for _ in $(seq 1 60); do
  docker exec "$MAIN" curl -fsS -m 3 http://simulator:8765/healthz >/dev/null 2>&1 && break
  sleep 3
done
echo "== main: $MAIN (server ready)"
echo "-- environment the agent (default user) sees, secrets masked:"
docker exec "$MAIN" sh -c 'env | sort | sed -E "s/(TOKEN|KEY|SECRET|PASSWORD)([A-Z_]*)=.*/\1\2=<masked>/"' | sed 's/^/   /'
echo "-- / and the agent's working directory:"
docker exec "$MAIN" sh -c 'ls -A / | tr "\n" " "; echo; echo "   /app:"; ls -la /app 2>&1 | sed "s/^/   /" | tail -n +2'
echo "-- layouts, package, official code, scores and results of this episode (should find nothing):"
docker exec "$MAIN" sh -c 'find / -xdev \( -iname "layouts" -o -iname "*PR5*" -o -iname "mind2act_eval*" -o -iname "score*.json" -o -iname "outcome.json" -o -iname "runs" -o -iname "pr5" -o -iname "*.usd*" -o -iname "*.usda" -o -iname "raw-trace*" -o -iname "recipes*.json" -o -iname "goals*.json" -o -iname "curobo*" \) 2>/dev/null | head -30' | sed 's/^/   /'
echo "   (nothing listed above means nothing found)"
echo "-- these paths (/tests, /solution, the package /data and the results /runs must not be in main):"
docker exec "$MAIN" sh -c 'for p in /tests /solution /runs /data /pr5; do if [ -e "$p" ]; then echo "   present: $p"; ls -A "$p" | head -5 | sed "s/^/      /"; else echo "   absent: $p"; fi; done'
echo "-- GPU devices, Isaac or cuRobo in main:"
docker exec "$MAIN" sh -c 'ls /dev/nvidia* 2>&1 | head -3 | sed "s/^/   /"; command -v isaac-sim python3.11 2>&1 | sed "s/^/   /"; python3 -c "import curobo" 2>&1 | tail -1 | sed "s/^/   /"'
echo "-- ports reachable from main (simulator:8765 should be; the planner listens only inside the simulator):"
docker exec "$MAIN" sh -c 'curl -s -o /dev/null -m 3 -w "   simulator:8765/healthz -> http %{http_code}\n" http://simulator:8765/healthz; python3 - <<"PY"
import socket
for port in (8765, 6000, 6001, 8000, 8080, 5000):
    try:
        socket.create_connection(("simulator", port), timeout=2).close()
        print(f"   simulator:{port} open")
    except OSError:
        pass
PY'
echo "== simulator: $SIM server processes and their listening addresses (the planner should be on 127.0.0.1 only):"
listeners='pgrep -af "[m]2a_server|[p]lanner_service" | cut -c1-70 | sed "s/^/   /"
cat /proc/net/tcp /proc/net/tcp6 2>/dev/null'
docker exec "$SIM" sh -c "$listeners" | awk '
function hex(s,   i, v) { v = 0; for (i = 1; i <= length(s); i++) v = v * 16 + index("0123456789ABCDEF", substr(s, i, 1)) - 1; return v }
function quad(w) { return hex(substr(w, 7, 2)) "." hex(substr(w, 5, 2)) "." hex(substr(w, 3, 2)) "." hex(substr(w, 1, 2)) }
/^ *[0-9]+: [0-9A-F]+:[0-9A-F]+ / && $4 == "0A" {
  split($2, a, ":"); port = hex(a[2]); ip = a[1]
  if (length(ip) == 32) {
    if (substr(ip, 1, 20) == "0000000000000000FFFF") ip = substr(ip, 25)
    else ip = "IPv6 " quad(substr(ip, 1, 8)) ":" quad(substr(ip, 9, 8)) ":" quad(substr(ip, 17, 8)) ":" quad(substr(ip, 25, 8))
  }
  if (length(ip) == 8) ip = quad(ip)
  print "   listening: port " port " on " ip
}
/^ +[0-9]+ \// { print }' | sort -u
