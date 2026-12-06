#!/usr/bin/env bash
# Check the server on a GPU machine with Isaac Sim 5.1 against the official replay: same score, same final state.
# Any task works; no Docker, no cuRobo.
#
#   ISAAC_PYTHON=/path/to/python bash harbor/tools/check_isaac.sh <output dir> <layout.json> <asset root> <episode.hdf5> <replay metadata.json> <official code dir>
#
# Steps (4 episodes):
#   1 interactive      observe, wait 1 s, finalize and score
#   2 official replay  twice, to see the environment's own variation (ONCE=1 runs it once)
#   3 server replay    the same demonstration, sent through joints in one request
#   4 compare
# The official code dir is the one above mind2act_eval/, the copy the package carries (e.g. pr5/code).
# The official replay and the server always use the same copy. CUDA_VISIBLE_DEVICES picks the GPU, default 0.
# Exit code: 0 all passed; anything else failed, see the last lines and the logs in the output directory.
set -euo pipefail
: "${ISAAC_PYTHON:?set ISAAC_PYTHON to the Python 3.11 that has Isaac Sim 5.1}"
command -v "$ISAAC_PYTHON" >/dev/null || { echo "ISAAC_PYTHON is not executable: $ISAAC_PYTHON"; exit 2; }
[[ $# == 6 ]] || { sed -n '2,14p' "${BASH_SOURCE[0]}"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT="$1"; SPEC="$(realpath "$2")"; ROOT="$(realpath "$3")"; H5="$(realpath "$4")"; META="$(realpath "$5")"; CODE="$(realpath "$6")"; PORT=8765
for f in "$SPEC" "$H5" "$META"; do [[ -f "$f" ]] || { echo "not found: $f"; exit 2; }; done
[[ -d "$ROOT" ]] || { echo "no asset root at $ROOT"; exit 2; }
[[ -d "$CODE/mind2act_eval" ]] || { echo "no mind2act_eval in $CODE"; exit 2; }
for c in ffmpeg curl; do command -v $c >/dev/null || { echo "missing $c"; exit 2; }; done
[[ ! -e "$OUT" ]] || { echo "output directory exists, pick another: $OUT"; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
say() { echo "[$(date +%H:%M:%S)] $*"; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}" OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export PYTHONPATH="$CODE:$HERE${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$("$ISAAC_PYTHON" -c 'import sys; print(sys.executable)')"
say "environment"
"$ISAAC_PYTHON" - "$CODE" <<'PY'
import pathlib, sys
import h5py, numpy, PIL, psutil, scipy, shapely, toml
import isaacsim, mind2act_eval, m2a_server
assert sys.version_info[:2] == (3, 11), sys.version
where = pathlib.Path(mind2act_eval.__file__).resolve()
assert where.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), f"not the official code given: {where}"
print("  official code", mind2act_eval.__version__, where.parent)
PY
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true

M2A_TOKEN="$("$PYTHON" -c 'import secrets; print(secrets.token_hex(24))')"
export M2A_TOKEN M2A_URL="http://127.0.0.1:$PORT"
m2a() { "$PYTHON" "$HERE/m2a_client" "$@"; }
SERVER=""
trap '[[ -z "$SERVER" ]] || { touch "$RUN/finalize.request" 2>/dev/null; sleep 5; kill -KILL "$SERVER" 2>/dev/null; } || true' EXIT

start_server() {
  RUN="$OUT/$1"; mkdir "$RUN" "$OUT/$1-cwd"; export M2A_DIR="$OUT/$1-images"
  local config
  config="$("$PYTHON" -c 'import json,sys; print(json.dumps(dict(spec=sys.argv[1], asset_root=sys.argv[2])))' "$SPEC" "$ROOT")"
  ( cd "$OUT/$1-cwd" && exec "$ISAAC_PYTHON" -m m2a_server --backend isaac --backend-config "$config" \
      --output "$RUN" --port "$PORT" --allow-joints ) > "$OUT/$1.log" 2>&1 < /dev/null &
  SERVER=$!
  local began=$SECONDS
  until curl -fsS -m 5 --noproxy '*' "$M2A_URL/healthz" >/dev/null 2>&1; do
    kill -0 "$SERVER" 2>/dev/null || { tail -n 15 -- "$OUT/$1.log" "$RUN/server.log"; echo "the server did not start, see the two logs above"; exit 1; }
    ((SECONDS - began < 900)) || { echo "not ready after 15 minutes, see $OUT/$1.log"; exit 1; }
    sleep 1
  done
  say "  server ready after $((SECONDS - began))s"
}
stop_server() {
  touch "$RUN/finalize.request"
  local code=0 i summary
  for ((i = 0; i < 180; i++)); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -0 "$SERVER" 2>/dev/null && { echo "the process has not exited 3 minutes after finalize"; exit 1; }
  wait "$SERVER" || code=$?
  SERVER=""
  [[ -f "$RUN/finalized" ]] || { echo "no result written, see $RUN/server.log"; exit 1; }
  summary="$("$PYTHON" -c 'import json,sys; o=json.load(open(sys.argv[1])); print({k: o.get(k) for k in ("valid","score","termination","stop_detail","ticks","error")})' "$RUN/outcome.json")"
  say "  exit code $code  $summary"
  [[ $code == 0 ]] || { echo "the episode is invalid"; exit 1; }
}

say "1/4 interactive"
start_server interactive
m2a spec > "$OUT/interactive-spec.json"
m2a observe > "$OUT/interactive-observe.json"
m2a wait 120 > "$OUT/interactive-wait.json"
stop_server
"$ISAAC_PYTHON" - "$OUT" <<'PY'
import json, pathlib, sys
import numpy
from PIL import Image
out = pathlib.Path(sys.argv[1])
look, wait = (json.loads((out / f"interactive-{n}.json").read_text()) for n in ("observe", "wait"))
end = json.loads((out / "interactive" / "outcome.json").read_text())
assert (look["tick"], wait["tick"], wait["done"]) == (0, 120, False), (look["tick"], wait["tick"], wait["done"])
for reply in (look, wait):
    images = reply["observation"]["images"]
    assert sorted(images) == ["head", "left_wrist", "right_wrist"], sorted(images)
    for name, path in images.items():
        pixels = numpy.asarray(Image.open(path))
        assert pixels.shape == (480, 640, 3) and pixels.std() > 5, (name, pixels.shape, float(pixels.std()))
assert (end["valid"], end["stop_detail"], end["ticks"]) == (True, "finalize", 120), end
print("  passed: three cameras, the wait took exactly 120 ticks, finalize scored. Images in", out / "interactive-images")
PY

RUNS=(official1); [[ "${ONCE:-0}" == 1 ]] || RUNS+=(official2)
OFFICIAL=()
for name in "${RUNS[@]}"; do
  say "2/4 official replay $name"
  "$ISAAC_PYTHON" -m mind2act_eval.internal replay --spec "$SPEC" --asset-root "$ROOT" --h5 "$H5" \
    --replay-metadata "$META" --gpu "$CUDA_VISIBLE_DEVICES" --output-root "$OUT/$name" > "$OUT/$name.log" 2>&1 < /dev/null \
    || { tail -n 20 "$OUT/$name.log"; echo "the official replay failed, see $OUT/$name.log"; exit 1; }
  DIR="$(find "$OUT/$name" -maxdepth 2 -name result.json -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  [[ -n "$DIR" ]] || { echo "the official replay wrote no result.json"; exit 1; }
  OFFICIAL+=(--official "$DIR"); say "  $DIR"
done

say "3/4 server replay"
"$ISAAC_PYTHON" "$HERE/tools/h5_to_rows.py" "$H5" "$META" "$OUT/rows.json"
start_server served
m2a joints "$OUT/rows.json" > "$OUT/served-joints.json" || [[ $? == 1 ]] || { cat "$OUT/served-joints.json"; exit 1; }
"$PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("  ", {k: r.get(k) for k in ("ok","message","executed_ticks","done")})' "$OUT/served-joints.json"
stop_server

say "4/4 compare"
"$ISAAC_PYTHON" "$HERE/tools/compare_replay.py" "${OFFICIAL[@]}" --served "$OUT/served/episode" --report "$OUT/report.json"
say "all passed. Report: $OUT/report.json"
