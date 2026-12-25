#!/usr/bin/env bash
set -euo pipefail
: "${M2A_TOKEN:?set M2A_TOKEN}"
: "${M2A_SPEC:?set M2A_SPEC to the layout json inside the container}"
: "${M2A_ASSET_ROOT:?set M2A_ASSET_ROOT to the asset root inside the container}"
mkdir -p /var/log/m2a
args=(--backend isaac
      --backend-config "{\"spec\": \"$M2A_SPEC\", \"asset_root\": \"$M2A_ASSET_ROOT\", \"planner\": {}}"
      --output /runs --host 0.0.0.0 --port 8765)
if [[ "${M2A_ALLOW_JOINTS:-0}" == 1 ]]; then
  args+=(--allow-joints)
fi
echo "[$(date -u +%FT%TZ)] spec $M2A_SPEC, assets $M2A_ASSET_ROOT, joints ${M2A_ALLOW_JOINTS:-0}" >> /var/log/m2a/server.log
( cd /tmp && exec /isaac-sim/python.sh -m m2a_server "${args[@]}" ) >> /var/log/m2a/server.log 2>&1 &
echo $! > /var/log/m2a/server.pid
sleep infinity
