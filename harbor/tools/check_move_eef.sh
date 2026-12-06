#!/usr/bin/env bash
# Check move_eef on a GPU machine with Isaac Sim 5.1 and cuRobo.
#
#   ISAAC_PYTHON=/isaac-sim/python.sh bash harbor/tools/check_move_eef.sh <output dir> <layout.json> <asset root> <official code dir> [planner options JSON]
#
# Starts a server with only move_eef and wait (as in real tasks) and sends actions through m2a_client: one arm
#   moving and turning, pointing straight down to 1.2 cm above the table, with gripper actions, both arms, staying put;
#   out of bounds, out of reach, into the table, one of two arms out of reach: these four must be refused at no sim time.
# After every accepted action settles, the grasp point must be within 1 cm and 5 degrees of the target.
# Planner options are optional, default {}, e.g. '{"robot_dir": "/opt/curobo/robot/x5_v2"}'.
# CUDA_VISIBLE_DEVICES picks the GPU, default 0.
# Exit code: 0 all passed; anything else failed, see trial/trial.json, server.log, planner/.
set -euo pipefail
: "${ISAAC_PYTHON:?set ISAAC_PYTHON to the Python 3.11 that has Isaac Sim 5.1}"
command -v "$ISAAC_PYTHON" >/dev/null || { echo "ISAAC_PYTHON is not executable: $ISAAC_PYTHON"; exit 2; }
[[ $# == 4 || $# == 5 ]] || { sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 2; }
PLANNER='{}'; [[ $# == 5 ]] && PLANNER="$5"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT="$1"; SPEC="$(realpath "$2")"; ROOT="$(realpath "$3")"; CODE="$(realpath "$4")"; PORT=8765
[[ -f "$SPEC" ]] || { echo "not found: $SPEC"; exit 2; }
[[ -d "$ROOT" ]] || { echo "no asset root at $ROOT"; exit 2; }
[[ -d "$CODE/mind2act_eval" ]] || { echo "no mind2act_eval in $CODE"; exit 2; }
for c in ffmpeg curl; do command -v $c >/dev/null || { echo "missing $c"; exit 2; }; done
[[ ! -e "$OUT" ]] || { echo "output directory exists, pick another: $OUT"; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
say() { echo "[$(date +%H:%M:%S)] $*"; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}" OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export MIND2ACT_KIT_START_INTERVAL_S="${MIND2ACT_KIT_START_INTERVAL_S:-0}"
export PYTHONPATH="$CODE:$HERE${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$("$ISAAC_PYTHON" -c 'import sys; print(sys.executable)')"
[[ -x "$PYTHON" ]] || { echo "no interpreter at $PYTHON"; exit 2; }

say "1/4 environment"
"$ISAAC_PYTHON" - "$CODE" <<'PY'
import pathlib, sys
import h5py, numpy, PIL, psutil, scipy, shapely, toml
import isaacsim, mind2act_eval, m2a_server
assert sys.version_info[:2] == (3, 11), sys.version
where = pathlib.Path(mind2act_eval.__file__).resolve()
assert where.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), f"not the official code given: {where}"
print("  official code", mind2act_eval.__version__, where.parent)
PY
"$ISAAC_PYTHON" -c 'import torch, yaml, curobo; print("  cuRobo", curobo.__version__, "torch", torch.__version__)'
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true

M2A_TOKEN="$("$PYTHON" -c 'import secrets; print(secrets.token_hex(24))')"
export M2A_TOKEN M2A_URL="http://127.0.0.1:$PORT"
m2a() { "$PYTHON" "$HERE/m2a_client" "$@"; }
SERVER=""
trap '[[ -z "$SERVER" ]] || { touch "$RUN/finalize.request" 2>/dev/null; sleep 5; kill -KILL "$SERVER" 2>/dev/null; } || true' EXIT

start_server() {
  RUN="$OUT/server"; mkdir "$RUN" "$OUT/server-cwd"; export M2A_DIR="$OUT/images"
  local config began=$SECONDS
  config="$("$PYTHON" -c 'import json,sys; print(json.dumps(dict(spec=sys.argv[1], asset_root=sys.argv[2], planner=json.loads(sys.argv[3]))))' "$SPEC" "$ROOT" "$PLANNER")"
  ( cd "$OUT/server-cwd" && exec "$ISAAC_PYTHON" -m m2a_server --backend isaac --backend-config "$config" \
      --output "$RUN" --port "$PORT" ) > "$OUT/server.log" 2>&1 < /dev/null &
  SERVER=$!
  until curl -fsS -m 5 --noproxy '*' "$M2A_URL/healthz" >/dev/null 2>&1; do
    kill -0 "$SERVER" 2>/dev/null || { tail -n 15 -- "$OUT/server.log" "$RUN/server.log" 2>/dev/null; echo "the server did not start"; exit 1; }
    ((SECONDS - began < 900)) || { echo "not ready after 15 minutes, see $OUT/server.log"; exit 1; }
    sleep 1
  done
  say "  server ready after $((SECONDS - began))s"
}

stop_server() {
  touch "$RUN/finalize.request"
  local code=0 i
  for ((i = 0; i < 180; i++)); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -0 "$SERVER" 2>/dev/null && { echo "the process has not exited 3 minutes after finalize"; exit 1; }
  wait "$SERVER" || code=$?
  SERVER=""
  [[ -f "$RUN/finalized" ]] || { echo "no result written, see $RUN/server.log"; exit 1; }
  say "  exit code $code  $("$PYTHON" -c 'import json,sys; o=json.load(open(sys.argv[1])); print({k: o.get(k) for k in ("valid","score","termination","stop_detail","ticks","error")})' "$RUN/outcome.json")"
}

say "2/4 start a server with only move_eef and wait"
start_server
say "3/4 send actions through m2a"
set +e
"$PYTHON" "$HERE/tools/move_eef_trial.py" "$OUT/trial" "$HERE/m2a_client" > "$OUT/trial.txt" 2>&1
TRIAL=$?
set -e
sed 's/^/  /' "$OUT/trial.txt" | cut -c1-400
stop_server

say "4/4 check"
"$PYTHON" - "$OUT" "$TRIAL" <<'PY'
import json, pathlib, sys
out, trial = pathlib.Path(sys.argv[1]), int(sys.argv[2])
problems, requests = [], []
service = out / "server/planner/service"
if (service / "ready.json").exists():
    ready = json.loads((service / "ready.json").read_text())
    print(f"  planner: up in {ready['start_s']:.1f}s, table height {ready['table_height_world']}, mounts "
          + ", ".join(f"{arm} {[round(v, 4) for v in pose]}" for arm, pose in ready["mounts"].items()))
    if (service / "requests.jsonl").exists():
        requests = [json.loads(line) for line in (service / "requests.jsonl").read_text().splitlines()]
    statuses = {}
    for request in requests:
        statuses[request["result"]["status"]] = statuses.get(request["result"]["status"], 0) + 1
    print(f"  planner got {len(requests)} requests: {statuses}, slowest {max(r['wall_s'] for r in requests):.2f}s"
          if requests else "  the planner got no requests")
    if not requests or any(r["result"]["status"] == "Error" for r in requests):
        problems.append("the planner returned Error, or got no requests")
else:
    problems.append("the planner did not start, see server/planner/service.log")
if (out / "server/planner-check.json").exists():
    check = json.loads((out / "server/planner-check.json").read_text())
    for arm in ("left", "right"):
        row = check.get(arm) or {}
        print(f"  forward kinematics vs the simulator's link6 ({arm}): position "
              f"{row.get('position_error_m', float('nan')) * 1000:.3f} mm, "
              f"angle {row.get('orientation_error_deg', float('nan')):.4f} deg")
    if "error" in check or any((check.get(arm) or {}).get("position_error_m", 1) > 0.005
                               or (check.get(arm) or {}).get("orientation_error_deg", 1) > 2 for arm in ("left", "right")):
        problems.append(f"forward kinematics does not match the simulator: {check}")
else:
    problems.append("no forward kinematics check (the first observation is missing)")
outcome = json.loads((out / "server/outcome.json").read_text())
if not outcome["valid"]:
    problems.append(f"the episode is invalid: {outcome.get('error')}")
if trial:
    problems.append("some action checks failed, see the FAILED lines in trial/trial.txt")
for problem in problems:
    print("  failed:", problem)
print("all passed" if not problems else "failed")
sys.exit(1 if problems else 0)
PY
