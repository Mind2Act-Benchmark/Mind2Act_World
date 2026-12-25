# Mind2Act Coding-Agent Sandbox

This directory packages the official Mind2Act dual-arm simulation (`mind2act_eval`) behind a closed-book, zero-cuRobo, pure-RGB HTTP device server (`m2a_server`). Coding agents or model policies interact over six standard HTTP endpoints and are scored natively by `mind2act_eval` at episode end.

The default simulator uses Isaac Sim. The [experimental MuJoCo 4.2 and CPU Cycles backend](docs/MUJOCO.md) runs selected clean layouts on CPU hosts using separately prepared MJCF models. Both backends expose the same device API. Scores from different physics engines should be reported separately.

## Design principles

- **Default Isaac Sim simulation and scoring**: scene construction, ARX X5 physics (120 Hz internal physics, 30 Hz control), termination rules, budgets, and scoring all call `mind2act_eval` directly.
- **What the agent receives**: natural-language task instruction (`GET /spec`), three 640x480 lossless RGB PNG streams (no depth images), live robot state (joints, grippers, base and `link6` poses), three-camera OpenCV intrinsics/extrinsics and `link6` wrist mounts, plus a downloadable ~10 KB client bundle (`device_sdk.py`, editable local FK/IK `robot_kinematics.py`, `public_fk.py`, `X5A.urdf`, and `README.txt` — no binary meshes).
- **What the agent sends**: 30 Hz joint/gripper target trajectories (`POST /robot/trajectory`). The server runs no cuRobo or Cartesian planner and performs no hidden interpolation; local smoothstep helpers live transparently in `device_sdk.py`.
- **Closed-book isolation**: `/camera/*/rgbd`, `/environment/reset`, and all unexposed paths return `404`. No layout files, privileged object poses, or live scores are exposed to the agent.

---

## HTTP Device API (`m2a-device/1.0`)

Every endpoint except `GET /healthz` requires `Authorization: Bearer <M2A_TOKEN>` (minimum 24 characters). By default, the first authenticated client IP claims the episode (`409 taken` for other IPs); set `M2A_BIND_AGENT_IP=0` (or `--no-bind-agent-ip`) behind NAT or Kubernetes services.

| Endpoint | Purpose | Advances physics? |
| --- | --- | --- |
| `GET /healthz` | Readiness probe (`200 {"ready": true}` once simulator is initialized; no token required) | No |
| `GET /spec` | Task `instruction`, protocol rates/bounds, world conventions, 3-camera `camera_calibration` (`intrinsic_cv`, live `extrinsic_cv`, `cam2world_gl`, `mount`), and `devices` manifest with SHA-256 digests | No |
| `GET /devices.tar.gz` | Download all 6 public client files (~10 KB gzip archive, zero 3D meshes) into any local directory | No |
| `GET /robot/state` | Measured left/right 6-joint radians, gripper openings (`0..1`), world base and `link6` poses (`[x,y,z,qw,qx,qy,qz]`), and held command targets | No |
| `GET /camera/{head,left_wrist,right_wrist}` | Current 640x480 lossless RGB PNG (`image/png`) | No |
| `POST /robot/trajectory` | **Single agent motion endpoint**: execute 1..300 caller-supplied 30 Hz joint and/or gripper target rows | Yes |

> Demonstration replay parity checks (`tools/check_isaac.sh` and Harbor `oracle`) optionally enable `POST /robot/joints` via `--allow-joints`; it is disabled by default during evaluation.

---

## Choosing a Deployment Mode

The examples below use Isaac Sim. For CPU simulation, follow the [MuJoCo setup](docs/MUJOCO.md).

| Mode | Best for | Requires Docker? | Requires Harbor? |
| --- | --- | --- | --- |
| **1. Direct process (no Docker)** | Unprivileged Kubernetes dev pods, local data collection, debugging | No | No |
| **2. Standalone Docker / K8s** | Custom agent containers, external evaluation platforms, K8s sidecar/top-level pods | Yes | No |
| **3. Harbor evaluation** | Running Claude Code / Codex or Harbor-compatible benchmark suites | Yes | Yes |

### Step 0: Prepare a data package (shared by all modes)

Verify and unpack either `mind2act-dev-assets` (`release-v1.0.2`) or [`Mind2Act-Mini-Assets`](../docs/mini-world.md) together with the `mind2act_dev` `v1.0.8` wheel into one package directory:

```sh
cd sandbox

# Development assets (mind2act-dev-assets/release-v1.0.2)
python3 tools/make_package.py \
  --release /path/to/mind2act-dev-assets/release-v1.0.2 \
  --wheel /path/to/mind2act_dev-1.0.8-py3-none-any.whl \
  --out /path/to/m2a-package \
  --task PR5 --split validation

# Mind2Act Mini World (720 Clean + Random episodes from Mind2Act-Mini-Assets)
python3 tools/make_package.py \
  --release /path/to/Mind2Act-Mini-Assets \
  --wheel /path/to/mind2act_dev-1.0.8-py3-none-any.whl \
  --out /path/to/mini-package \
  --task PR1 --difficulty medium --mode clean --mode random
```

`tools/make_package.py` detects `INSTANCE-MAP.json` or `SCENES.json`, verifies `SHA256SUMS`, unpacks `.tar.zst` or `.tar.gz` archives (`shared-common.tar.zst` + `mini-<TASK>.tar.zst` for Mini World), installs `code/mind2act_eval/`, validates every selected layout, asset, and variation manifest, and writes a unified `INSTANCE-MAP.json`.

> If you already extracted `Mind2Act-Mini-Assets` following [docs/mini-world.md](../docs/mini-world.md), you can also point `M2A_DATA_DIR` (or `M2A_SPEC` + `M2A_ASSET_ROOT`) directly at `$MINI_ASSETS` (`SCENES.json` is recognized natively). For Random Mini World episodes, `mind2act_eval` automatically resolves `variation-<TASK>.json` from the Mini World catalogue.

---

### Mode 1: Direct Process (No Docker)

Run directly on any Linux GPU host or pod with Isaac Sim 5.1 installed:

```sh
cd sandbox
export M2A_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"

CUDA_VISIBLE_DEVICES=0 \
PYTHONPATH=/path/to/m2a-package/code:"$PWD" \
M2A_PYTHON=/path/to/isaac-sim/python.sh \
M2A_DATA_DIR=/path/to/m2a-package \
M2A_CELL="PR5/easy" \
M2A_OUTPUT=/tmp/m2a-run-01 \
M2A_LOG_DIR=/tmp/m2a-log-01 \
M2A_HOST=127.0.0.1 M2A_PORT=8765 \
bash docker/sim/run.sh
```

- Wait for readiness: `curl -fsS http://127.0.0.1:8765/healthz` returns `200`.
- Disambiguate instance IDs:
  - Development packs with bare IDs: pass `M2A_CELL="CP09/medium"` together with `M2A_INSTANCE_ID="seed000"`, or pass `M2A_INSTANCE_ID="CP09_medium_seed000"`, or pass `M2A_SPEC` + `M2A_ASSET_ROOT` directly.
  - Mini World paired Clean/Random IDs (Clean and Random share the same `instance_id`): pass `M2A_CELL="PR1/medium/random"` (or `M2A_MODE=random`) together with `M2A_INSTANCE_ID="PR1_medium_04b867fb0d33c0b3"`, or pass `M2A_INSTANCE_ID="random_PR1_medium_04b867fb0d33c0b3"`.
- Finalize and read official score: send `SIGUSR1` / `SIGTERM` or `touch /tmp/m2a-run-01/finalize.request`, then read `/tmp/m2a-run-01/outcome.json` once `/tmp/m2a-run-01/finalized` appears.
- Aggregating Mini World runs: `m2a_server` records formal `coding_agent` (`coding-agent-e2e-x4-v1`) budget metadata in `<M2A_OUTPUT>/episode/result.json`, so you can summarize runs under a results root with:

  ```sh
  "$ISAAC_PYTHON" -m mind2act_eval.cli summarize-mini \
    --results-root ./outputs/mini-coding-agent \
    --no-seal-check --allow-incomplete
  ```
- Optional shared Kit/CUDA cache: set `M2A_CACHE_ROOT=/path/to/shared-cache` to acquire the `mind2act_eval.episode_storage` cache lease via `docker/sim/launch_with_cache.py`.

---

### Mode 2: Standalone Simulator Container (Docker / K8s)

Build once and run `m2a-sim:latest` without pre-installing any fixed directory in your agent container:

```sh
cd sandbox

# 1. Build base image (once per machine) and simulator image (~1-2s)
bash docker/build.sh base
bash docker/build.sh sim

# 2. Launch simulator container
export M2A_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
mkdir -p /tmp/m2a-run && chmod 777 /tmp/m2a-run

docker run -d --name m2a-sim-0 --gpus '"device=0"' --shm-size=4g \
  -p 127.0.0.1:8765:8765 \
  -v /path/to/m2a-package:/data:ro \
  -v /tmp/m2a-run:/runs \
  -e M2A_TOKEN="$M2A_TOKEN" \
  -e M2A_CELL="PR5/easy" \
  m2a-sim:latest

# 3. Wait for readiness
curl -fsS http://127.0.0.1:8765/healthz

# 4. Bootstrap any agent container directly from the simulator (~10 KB)
mkdir -p ./devices
curl -fsS -H "Authorization: Bearer $M2A_TOKEN" http://127.0.0.1:8765/devices.tar.gz \
  | tar -xz -C ./devices
PYTHONPATH=./devices ROBOT_DEVICE_URL=http://127.0.0.1:8765 M2A_TOKEN="$M2A_TOKEN" \
  python3 -m device_sdk spec

# 5. Finalize and read outcome.json
docker kill -s SIGUSR1 m2a-sim-0
docker wait m2a-sim-0
cat /tmp/m2a-run/outcome.json
```

Behind NAT or Kubernetes services, add `-e M2A_BIND_AGENT_IP=0`.

---

### Mode 3: Harbor Single-Episode Evaluation

```sh
cd sandbox

# 1. Build optional reference client image (Claude Code + numpy/scipy/pillow/opencv + /opt/devices)
bash docker/build.sh client

# 2. Generate host GPU/data override compose and one Harbor task directory
python3 harbor/make_host_compose.py --gpu 0 --package /path/to/m2a-package > /tmp/host.yaml
# Add --nvidia-runtime when using NVIDIA Container Toolkit; add --cache-root /path/to/cache for shared Kit cache
python3 harbor/make_task.py --layout /path/to/m2a-package/<layout>.json

# 3. Run Harbor (configure copies of harbor/examples/env.example and job.yaml outside the repo)
source /path/to/env.example
harbor run -y -c /path/to/job.yaml
```

The Harbor verifier (`harbor/template/tests/grade.py`) runs in `environment_mode = "separate"` and does not re-implement scoring: it calls `/opt/m2a/bin/finalize.sh` in the simulator container and converts `/runs/outcome.json` (`0..100`) into Harbor's `reward.txt` (`0..1`), omitting `reward.txt` if the simulator crashed (`valid != true`).

---

## Directory Layout

```text
sandbox/
├── m2a_server/          HTTP simulator server + embedded 6-file public client bundle (m2a_server/devices/)
├── docker/              Container builds (sim/ base+sim images, client/ reference image, build.sh)
├── harbor/              Optional Harbor task generator, compose template, verifier, and audit checks
├── tools/               Package builder (make_package.py), CPU gate (check.sh), and GPU replay parity (check_isaac.sh)
└── tests/               Full CPU unit test suite (runs without GPU or Docker in ~20s)
```

## Verification

```sh
cd sandbox
pip install -r requirements-dev.txt
M2A_OFFICIAL_CODE=/path/to/m2a-package/code bash tools/check.sh
```

For GPU bit-for-bit demonstration replay parity against direct `mind2act_eval.runner.run_episode`:

```sh
cd sandbox
ISAAC_PYTHON=/path/to/isaac-sim/python.sh bash tools/check_isaac.sh /tmp/out \
  <layout.json> <asset_root> <episode.hdf5> <replay.json> /path/to/m2a-package/code
```
