#!/usr/bin/env bash
# 在装了 Isaac Sim 5.1 的 GPU 机器上验证 server：和官方回放对分数、末态。哪个任务都行，不用 Docker，不用 cuRobo。
#
#   ISAAC_PYTHON=/path/to/python bash tools/check_isaac.sh <输出目录> <布局.json> <资产根目录> <episode.hdf5> <回放元数据.json> <官方代码目录>
#
# 步骤（一共 4 局）：
#   1 交互检查  检查三路纯 RGB PNG、/robot/state、/robot/trajectory、404 禁用路由与收尾打分
#   2 官方回放  跑两次，看环境自己的波动（ONCE=1 只跑一次）
#   3 server 回放  同一条示教，通过 /robot/joints 接口一次发完
#   4 对比
# 官方代码目录是 mind2act_eval/ 的上一层，用数据包自带的那份（例如 pr5/code）。
# 官方回放和 server 一定用同一份。用哪块 GPU 由 CUDA_VISIBLE_DEVICES 定，默认 0。
# 退出码：0 全部通过；其余为失败，看最后几行和输出目录里的日志。
set -euo pipefail
: "${ISAAC_PYTHON:?请设置 ISAAC_PYTHON，装了 Isaac Sim 5.1 的 Python 3.11}"
command -v "$ISAAC_PYTHON" >/dev/null || { echo "ISAAC_PYTHON 不可执行: $ISAAC_PYTHON"; exit 2; }
[[ $# == 6 ]] || { sed -n '2,15p' "${BASH_SOURCE[0]}"; exit 2; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
OUT="$1"; SPEC="$(realpath "$2")"; ROOT="$(realpath "$3")"; H5="$(realpath "$4")"; META="$(realpath "$5")"; CODE="$(realpath "$6")"; PORT=8765
for f in "$SPEC" "$H5" "$META"; do [[ -f "$f" ]] || { echo "找不到 $f"; exit 2; }; done
[[ -d "$ROOT" ]] || { echo "找不到资产根目录 $ROOT"; exit 2; }
[[ -d "$CODE/mind2act_eval" ]] || { echo "$CODE 里没有 mind2act_eval"; exit 2; }
for c in ffmpeg curl; do command -v $c >/dev/null || { echo "缺 $c"; exit 2; }; done
[[ ! -e "$OUT" ]] || { echo "输出目录已存在，换一个: $OUT"; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
say() { echo "[$(date +%H:%M:%S)] $*"; }

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}" OMNI_KIT_ALLOW_ROOT="${OMNI_KIT_ALLOW_ROOT:-1}"
export PYTHONPATH="$CODE:$HERE:$HERE/m2a_server/devices${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="$("$ISAAC_PYTHON" -c 'import sys; print(sys.executable)')"
say "环境检查"
"$ISAAC_PYTHON" - "$CODE" <<'PY'
import pathlib, sys
import h5py, numpy, PIL, psutil, scipy, shapely, toml
import isaacsim, mind2act_eval, m2a_server
assert sys.version_info[:2] == (3, 11), sys.version
where = pathlib.Path(mind2act_eval.__file__).resolve()
assert where.is_relative_to(pathlib.Path(sys.argv[1]).resolve()), f"用的不是指定的官方代码: {where}"
print("  官方代码", mind2act_eval.__version__, where.parent)
PY
nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  /' || true

M2A_TOKEN="$("$PYTHON" -c 'import secrets; print(secrets.token_hex(24))')"
export M2A_TOKEN ROBOT_DEVICE_URL="http://127.0.0.1:$PORT"
SERVER=""
trap '[[ -z "$SERVER" ]] || { touch "$RUN/finalize.request" 2>/dev/null; sleep 5; kill -KILL "$SERVER" 2>/dev/null; } || true' EXIT

start_server() {
  RUN="$OUT/$1"; mkdir "$RUN" "$OUT/$1-cwd"
  local config
  config="$("$PYTHON" -c 'import json,sys; print(json.dumps(dict(spec=sys.argv[1], asset_root=sys.argv[2])))' "$SPEC" "$ROOT")"
  ( cd "$OUT/$1-cwd" && exec "$ISAAC_PYTHON" -m m2a_server --backend isaac --backend-config "$config" \
      --output "$RUN" --port "$PORT" --allow-joints ) > "$OUT/$1.log" 2>&1 < /dev/null &
  SERVER=$!
  local began=$SECONDS
  until curl -fsS -m 5 --noproxy '*' "$ROBOT_DEVICE_URL/healthz" >/dev/null 2>&1; do
    kill -0 "$SERVER" 2>/dev/null || { tail -n 15 -- "$OUT/$1.log" "$RUN/server.log"; echo "server 没起来，看上面两个日志"; exit 1; }
    ((SECONDS - began < 900)) || { echo "15 分钟还没就绪，看 $OUT/$1.log"; exit 1; }
    sleep 1
  done
  say "  server 就绪，等了 $((SECONDS - began))s"
}
stop_server() {
  touch "$RUN/finalize.request"
  local code=0 i summary
  for ((i = 0; i < 180; i++)); do kill -0 "$SERVER" 2>/dev/null || break; sleep 1; done
  kill -0 "$SERVER" 2>/dev/null && { echo "收尾后 3 分钟进程还没退出"; exit 1; }
  wait "$SERVER" || code=$?
  SERVER=""
  [[ -f "$RUN/finalized" ]] || { echo "没有写出结果，看 $RUN/server.log"; exit 1; }
  summary="$("$PYTHON" -c 'import json,sys; o=json.load(open(sys.argv[1])); print({k: o.get(k) for k in ("valid","score","termination","stop_detail","ticks","error")})' "$RUN/outcome.json")"
  say "  退出码 $code  $summary"
  [[ $code == 0 ]] || { echo "这一局无效"; exit 1; }
}

say "1/4 交互检查"
start_server interactive
"$ISAAC_PYTHON" - "$OUT" <<'PY'
import os, pathlib, sys, urllib.error, urllib.request
import numpy
from PIL import Image
from device_sdk import Arm, Camera

out = pathlib.Path(sys.argv[1])
img_dir = out / "interactive-images"
for bad, meth in (("/camera/head/rgbd", "GET"), ("/environment/reset", "POST")):
    req = urllib.request.Request(
        os.environ["ROBOT_DEVICE_URL"] + bad,
        method=meth,
        headers={"Authorization": "Bearer " + os.environ["M2A_TOKEN"]},
    )
    try:
        urllib.request.urlopen(req, timeout=5)
        raise AssertionError(f"expected 404 on {bad}")
    except urllib.error.HTTPError as exc:
        assert exc.code == 404, (bad, exc.code)

for name in ("head", "left_wrist", "right_wrist"):
    path = Camera(name).capture(img_dir / f"{name}.png")
    pixels = numpy.asarray(Image.open(path))
    assert pixels.shape == (480, 640, 3) and pixels.std() > 5, (name, pixels.shape, float(pixels.std()))

left = Arm("left")
state0 = left.get_state()
assert len(state0["left_arm"]) == 6 and len(state0["left_ee_pose"]) == 7
left.set_joint_positions(state0["left_arm"], duration=1.0)
print("  通过：三路纯 RGB PNG、device_sdk 状态与 1s 命令正常，禁用路由返回 404。")
PY
stop_server
"$ISAAC_PYTHON" - "$OUT" <<'PY'
import json, pathlib, sys
end = json.loads((pathlib.Path(sys.argv[1]) / "interactive" / "outcome.json").read_text())
assert (end["valid"], end["stop_detail"], end["ticks"]) == (True, "finalize", 120), end
PY

RUNS=(official1); [[ "${ONCE:-0}" == 1 ]] || RUNS+=(official2)
OFFICIAL=()
for name in "${RUNS[@]}"; do
  say "2/4 官方回放 $name"
  "$ISAAC_PYTHON" -m mind2act_eval.internal replay --spec "$SPEC" --asset-root "$ROOT" --h5 "$H5" \
    --replay-metadata "$META" --gpu "$CUDA_VISIBLE_DEVICES" --output-root "$OUT/$name" > "$OUT/$name.log" 2>&1 < /dev/null \
    || { tail -n 20 "$OUT/$name.log"; echo "官方回放失败，看 $OUT/$name.log"; exit 1; }
  DIR="$(find "$OUT/$name" -maxdepth 2 -name result.json -printf '%T@ %h\n' | sort -n | tail -1 | cut -d' ' -f2-)"
  [[ -n "$DIR" ]] || { echo "官方回放没有 result.json"; exit 1; }
  OFFICIAL+=(--official "$DIR"); say "  $DIR"
done

say "3/4 server 回放"
"$ISAAC_PYTHON" "$HERE/tools/h5_to_rows.py" "$H5" "$META" "$OUT/rows.json"
start_server served
"$PYTHON" - "$OUT/rows.json" <<'PY'
import json, os, pathlib, sys, urllib.error, urllib.request
rows = json.loads(pathlib.Path(sys.argv[1]).read_text())
req = urllib.request.Request(
    os.environ["ROBOT_DEVICE_URL"] + "/robot/joints",
    data=json.dumps({"rows": rows}, allow_nan=False).encode(),
    headers={"Authorization": "Bearer " + os.environ["M2A_TOKEN"], "Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=660) as resp:
        print("  joints replay:", resp.status)
except urllib.error.HTTPError as exc:
    body = exc.read().decode("utf-8", errors="replace")
    if exc.code != 409 or '"done": true' not in body:
        print(body, file=sys.stderr)
        sys.exit(1)
    print("  joints replay ended episode cleanly")
PY
stop_server

say "4/4 对比"
"$ISAAC_PYTHON" "$HERE/tools/compare_replay.py" "${OFFICIAL[@]}" --served "$OUT/served/episode" --report "$OUT/report.json"
say "全部通过。结果 $OUT/report.json"
