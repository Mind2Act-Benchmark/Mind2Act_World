# Coding-Agent HTTP Sandbox

In addition to the structured tool-agent runtime (`--agent`, see [Agent runtime](agent-runtime.md)) and end-to-end policy adapters (`--e2e`, see [Policy interfaces](../policies/README.md)), Mind2Act World provides a self-contained **closed-book, zero-cuRobo, pure-RGB HTTP sandbox** under [`sandbox/`](../sandbox/README.md).

## Key differences from `--agent`

| Dimension | Tool-Agent (`--agent`) | Coding-Agent Sandbox (`sandbox/`) |
| --- | --- | --- |
| Motion interface | Structured `move_eef` tool calls with cuRobo planner | Single `POST /robot/trajectory` (30 Hz joint/gripper rows); zero cuRobo on server |
| Kinematics | Server-side planner | Editable local FK/IK (`robot_kinematics.py`, `public_fk.py`, `X5A.urdf`) downloaded via `GET /devices.tar.gz` |
| Camera calibration | RGB images only | Pure RGB (no depth) + 3-camera OpenCV `intrinsic_cv`, live `extrinsic_cv`, `cam2world_gl`, and wrist `link_T_cam_cv` in `GET /spec` |
| Deployment | Single Python process | Direct process (no Docker), standalone `m2a-sim` Docker/K8s container, or Harbor task packs |
| Scoring | `mind2act_eval.runner.run_episode` | Identical `mind2act_eval.runner.run_episode`, writing `/runs/outcome.json` |

## HTTP API (`m2a-device/1.0`)

All endpoints except `/healthz` require `Authorization: Bearer <M2A_TOKEN>`. Closed-book endpoints (`/camera/*/rgbd`, `/environment/reset`) return `404`.

- `GET /healthz`: unauthenticated readiness probe.
- `GET /spec`: task `instruction`, physics/control rates (`120 Hz` / `30 Hz`), bounds, world conventions, three-camera OpenCV calibration, and `devices` bundle manifest.
- `GET /devices.tar.gz`: ~10 KB gzip bundle containing `device_sdk.py` (Python SDK + CLI), `robot_kinematics.py`, `public_fk.py`, `robot-model/X5A.urdf`, `PROVENANCE.txt`, and `README.txt` (no 3D mesh binaries).
- `GET /robot/state`: measured left/right 6-joint angles, gripper openings, base poses, `link6` flange poses, and held command targets.
- `GET /camera/{head,left_wrist,right_wrist}`: 640x480 lossless RGB PNG.
- `POST /robot/trajectory`: execute 1..300 caller-supplied 30 Hz joint/gripper rows directly through the 120 Hz official physics loop.

## Quick start

See [`sandbox/README.md`](../sandbox/README.md) for complete instructions covering:

1. Preparing a verified `mind2act-dev-assets` (`release-v1.0.2`) or [`Mind2Act-Mini-Assets`](mini-world.md) data package with `sandbox/tools/make_package.py` (supports both Clean and Random Mini World modes).
2. Running without Docker (direct `sandbox/docker/sim/run.sh` or `python -m m2a_server` — suitable for unprivileged Kubernetes pods and local data collection).
3. Running the standalone `m2a-sim:latest` Docker/K8s container (`sandbox/docker/build.sh sim`) with any external agent container.
4. Running Harbor single-episode evaluations (`sandbox/harbor/make_task.py` and `make_host_compose.py`), including paired Clean/Random Mini World episodes.
5. Aggregating Mini World runs with `mind2act_eval.cli summarize-mini --no-seal-check` (formal `coding_agent` / `coding-agent-e2e-x4-v1` budget metadata is written to each episode's `result.json` automatically).
6. Running CPU regression checks (`sandbox/tools/check.sh`) and GPU replay parity verification (`sandbox/tools/check_isaac.sh`).
