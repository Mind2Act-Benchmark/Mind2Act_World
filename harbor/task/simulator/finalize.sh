#!/usr/bin/env bash
# Harbor runs this in the simulator container once the agent has stopped: ask the server to finish, wait for the
# result, then let the verifier read /runs.
#
#   finalize.sh
#
# Exit code: 0 the episode has a result; 1 it has none (the server is gone, or 300 s passed).
# The default paths are the container's; tests point M2A_RUNS, M2A_LOG_DIR and M2A_FINALIZE_POLL_S elsewhere.
set -uo pipefail
runs=${M2A_RUNS:-/runs}
logs=${M2A_LOG_DIR:-/var/log/m2a}
poll_s=${M2A_FINALIZE_POLL_S:-2}
touch "$runs/finalize.request"
server_pid=$(cat "$logs/server.pid" 2>/dev/null || true)
server_gone() {
  [[ -n $server_pid ]] && [[ ! -e /proc/$server_pid || $(awk '{print $3}' "/proc/$server_pid/stat" 2>/dev/null) == Z ]]
}
for _ in $(seq 1 150); do
  [[ -f $runs/finalized ]] && break
  if server_gone; then
    echo "m2a: the server process is gone and left no result" >&2
    break
  fi
  sleep "$poll_s"
done
cp "$logs/server.log" "$runs/server-stdout.log" 2>/dev/null || true
chmod -R u+rwX,go+rX "$runs" 2>/dev/null || true
[[ -f $runs/finalized ]] || { echo "m2a: no result for this episode" >&2; exit 1; }
