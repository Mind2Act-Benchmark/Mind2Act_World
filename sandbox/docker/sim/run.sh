#!/usr/bin/env bash
# Simulator container entrypoint for both Harbor and standalone docker run.
#
# Required env:
#   M2A_TOKEN                 Bearer token (>= 24 chars)
#   Either:
#     M2A_SPEC + M2A_ASSET_ROOT
#   Or:
#     M2A_INSTANCE_ID         instance_id, case_id, or spec path in INSTANCE-MAP.json or SCENES.json
#     M2A_CELL                TASK/DIFFICULTY[/SPLIT|/MODE] (e.g. CP01/easy, M1/easy/random)
#     M2A_MODE                optional mode filter (clean or random) for Mini World packs
#
# Optional env:
#   M2A_DATA_DIR=/data        mounted data package root
#   M2A_VARIATION_MANIFEST    optional variation manifest path relative to M2A_ASSET_ROOT
#   M2A_OUTPUT=/runs          server output directory
#   M2A_LOG_DIR=/var/log/m2a  server pid/log directory
#   M2A_HOST=0.0.0.0          bind host
#   M2A_PORT=8765             bind port
#   M2A_ALLOW_JOINTS=0        set to 1 to enable POST /robot/joints (oracle replay)
#   M2A_BIND_AGENT_IP=1       set to 0 to disable source-IP pinning behind NAT/K8s
#   M2A_PHYSICS_TICKS         override physics tick budget
#   M2A_WALL_S / M2A_IDLE_S   override wall/idle timeout seconds
#   M2A_CACHE_ROOT            optional host-mounted shared Kit/CUDA cache root
#   M2A_BACKEND=isaac         backend module under m2a_server.backends
#   M2A_MJCF_DIR=/data/mujoco  prepared simulator-only MuJoCo models
#   M2A_CYCLES_SAMPLES=4       CPU Cycles samples per pixel
#   M2A_CYCLES_THREADS=8       CPU rendering threads
#   M2A_PYTHON=/isaac-sim/python.sh
#
# Shutdown:
#   - Harbor calls finalize.sh (writes finalize.request) and collects /runs while the
#     container stays alive until Docker sends SIGTERM.
#   - Standalone callers may send SIGTERM, SIGINT, or SIGUSR1 to PID 1; run.sh touches
#     finalize.request, forwards SIGTERM to m2a_server, waits for it to flush outcome.json,
#     and exits cleanly.
set -euo pipefail
: "${M2A_TOKEN:?set M2A_TOKEN}"

data_dir="${M2A_DATA_DIR:-/data}"
output="${M2A_OUTPUT:-/runs}"
logs="${M2A_LOG_DIR:-/var/log/m2a}"
host="${M2A_HOST:-0.0.0.0}"
port="${M2A_PORT:-8765}"
backend="${M2A_BACKEND:-isaac}"
python_bin="${M2A_PYTHON:-/isaac-sim/python.sh}"

if [[ -z "${M2A_SPEC:-}" ]]; then
  if [[ -z "${M2A_INSTANCE_ID:-}" && -z "${M2A_CELL:-}" ]]; then
    echo "m2a: set M2A_SPEC + M2A_ASSET_ROOT, or M2A_INSTANCE_ID, or M2A_CELL" >&2
    exit 2
  fi
  resolved=$("$python_bin" -c 'import sys; from m2a_server.app import resolve_instance; print("\t".join(resolve_instance(sys.argv[1], instance_id=sys.argv[2] or None, cell=sys.argv[3] or None, mode=sys.argv[4] or None)))' "$data_dir" "${M2A_INSTANCE_ID:-}" "${M2A_CELL:-}" "${M2A_MODE:-}")
  IFS=$'\t' read -r M2A_SPEC M2A_ASSET_ROOT <<< "$resolved"
fi
: "${M2A_ASSET_ROOT:?set M2A_ASSET_ROOT to the asset root inside the container}"

mkdir -p "$logs" "$output"
args=(--backend "$backend"
      --output "$output" --host "$host" --port "$port")
if [[ "$backend" == "isaac" ]]; then
  if [[ -n "${M2A_VARIATION_MANIFEST:-}" ]]; then
    args+=(--backend-config "{\"spec\": \"$M2A_SPEC\", \"asset_root\": \"$M2A_ASSET_ROOT\", \"variation_manifest\": \"$M2A_VARIATION_MANIFEST\"}")
  else
    args+=(--backend-config "{\"spec\": \"$M2A_SPEC\", \"asset_root\": \"$M2A_ASSET_ROOT\"}")
  fi
elif [[ "$backend" == "mujoco" ]]; then
  if [[ "${M2A_MODE:-clean}" != "clean" || -n "${M2A_VARIATION_MANIFEST:-}" ]]; then
    echo "m2a: the experimental MuJoCo backend only supports clean layouts" >&2
    exit 2
  fi
  config=$("$python_bin" -c 'import json, sys; print(json.dumps(dict(zip(("spec", "asset_root", "mjcf_dir", "samples", "threads"), sys.argv[1:], strict=True))))' \
    "$M2A_SPEC" "$M2A_ASSET_ROOT" "${M2A_MJCF_DIR:-$data_dir/mujoco}" "${M2A_CYCLES_SAMPLES:-4}" "${M2A_CYCLES_THREADS:-8}")
  args+=(--backend-config "$config")
fi
if [[ "${M2A_ALLOW_JOINTS:-0}" == 1 ]]; then
  args+=(--allow-joints)
fi
if [[ "${M2A_BIND_AGENT_IP:-1}" == 0 ]]; then
  args+=(--no-bind-agent-ip)
fi
if [[ -n "${M2A_PHYSICS_TICKS:-}" ]]; then
  args+=(--physics-ticks "$M2A_PHYSICS_TICKS")
fi
if [[ -n "${M2A_WALL_S:-}" ]]; then
  args+=(--wall-s "$M2A_WALL_S")
fi
if [[ -n "${M2A_IDLE_S:-}" ]]; then
  args+=(--idle-s "$M2A_IDLE_S")
fi

printf '[%s] spec %s, assets %s, joints %s, bind_ip %s\n' \
  "$(date -u +%FT%TZ)" "$M2A_SPEC" "$M2A_ASSET_ROOT" "${M2A_ALLOW_JOINTS:-0}" "${M2A_BIND_AGENT_IP:-1}" \
  | tee -a "$logs/server.log"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -n "${M2A_CACHE_ROOT:-}" && "$backend" != "mujoco" ]]; then
  output_abs="$(cd "$output" && pwd -P)"
  ( cd /tmp && exec "$python_bin" "$script_dir/launch_with_cache.py" "$output_abs" -- "$python_bin" -m m2a_server "${args[@]}" ) > >(tee -a "$logs/server.log") 2>&1 &
else
  ( cd /tmp && exec "$python_bin" -m m2a_server "${args[@]}" ) > >(tee -a "$logs/server.log") 2>&1 &
fi
server_pid=$!
echo "$server_pid" > "$logs/server.pid"

stopping=0
trap '
  stopping=1
  touch "$output/finalize.request" 2>/dev/null || true
  if kill -0 "$server_pid" 2>/dev/null; then
    kill -TERM "$server_pid" 2>/dev/null || true
  fi
' TERM INT USR1

server_rc=0
while true; do
  server_rc=0
  wait "$server_pid" || server_rc=$?
  if ! kill -0 "$server_pid" 2>/dev/null; then
    break
  fi
done

if [[ "$stopping" == 1 ]]; then
  exit "$server_rc"
fi

sleep infinity &
sleeper_pid=$!
trap 'kill "$sleeper_pid" 2>/dev/null || true' TERM INT USR1
wait "$sleeper_pid" || true
exit 0
