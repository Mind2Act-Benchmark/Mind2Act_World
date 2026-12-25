# Optional MuJoCo 4.2 and CPU Cycles backend

Use this backend to exercise the sandbox's HTTP device API on Linux x86-64 without Isaac Sim or a GPU. Isaac Sim remains the default. The experimental path supports prepared **clean** layouts. The initial model set covers one seed at each difficulty for 30 tasks, or 90 instances. Other seeds need their own conversions. Random variations are unsupported.

The evaluator still supplies the task definitions, episode runner, action budget and scoring functions. MuJoCo computes motion and contacts. A separate Blender process renders the head and wrist RGB views from USD meshes, materials and the current physical poses. One 30 Hz command row advances four 120 Hz ticks. MuJoCo may subdivide each tick. Images are produced on demand.

**Interpret scores separately.** Contact geometry, friction, mechanisms, cloth and lighting differ from Isaac Sim. In particular, PR4 interpolates a coarse flex simulation onto the original 81 × 81 surface. CP04 couples the middle rail to half the drawer travel. Cycles handles common material maps but does not reproduce every MDL shader. Successful smoke tests show that the API and scoring path work. They do not establish task success or equivalence to official leaderboard scores. The simulator records `mujoco-4.2.0-cycles-experimental` in `outcome.json`.

## Inputs for the simulator host

Run the commands below from `sandbox/`. Keep the data package, models, trajectories and logs outside the repository and the agent workspace.

- Use the [v1.0.8 evaluator wheel](https://github.com/Mind2Act-Benchmark/Mind2Act_World/releases/tag/v1.0.8) with the [release-v1.0.2 development assets](https://huggingface.co/datasets/Mind2Act-World/mind2act-dev-assets/tree/395a3b083119cedf12780dc227341da900bc40d0/release-v1.0.2). This evaluator accepts the original published PR4, PR5 and PR6 inputs.
- Obtain a trusted, matching MJCF bundle from the benchmark operator. **The prepared models are distributed separately.** The wheel and USD archives alone cannot run this backend. The model directory must contain `index.json` and a subdirectory per model with `model.xml` and its assets. A prepared bundle already includes both X5 arms.

Set the following host paths. Use a fresh package directory so the index contains only the selected layouts.

```sh
export MODELS=/srv/m2a/mujoco
export DATA=/srv/m2a/data
python3 tools/make_package.py \
  --release /srv/m2a/release-v1.0.2 \
  --wheel /srv/m2a/mind2act_dev-1.0.8-py3-none-any.whl \
  --split validation --mujoco-models "$MODELS" --out "$DATA"
```

The optional filter compares each clean release row's instance ID and spec SHA-256 to the model index before unpacking archives. The package builder lists any missing archives. For a smaller package, add a task filter such as `--task PR6` and use `--cell PR6/easy` below. The full model check and `--all` require all indexed layouts. The server checks the actual layout bytes and hashes of the indexed model files before loading the model. Use trusted bundles only.

## Run locally

Use a Python 3.11 virtual environment with the system libraries listed in the [simulator Dockerfile](../docker/mujoco/Dockerfile).

```sh
python3.11 -m venv /srv/m2a/venv
. /srv/m2a/venv/bin/activate
python -m pip install -r docker/mujoco/requirements.txt
export PYTHONPATH="$DATA/code:$PWD"
python tools/check_mujoco.py --package "$DATA" --models "$MODELS"
python tools/check_mujoco.py --package "$DATA" --models "$MODELS" --cell P1/easy
```

The first command after environment setup compiles each indexed scene and holds the arms at rest for one simulated second. The second starts a loopback server for each matching seed, reads all three 640 × 480 PNGs and the robot state, submits a hold and verifies a scored four-tick result. Replace `--cell P1/easy` with `--all` to repeat the HTTP test for the entire model index.

For an interactive episode, keep the same Python environment and run the following commands. Use the [device API](../README.md#http-device-api-m2a-device10) with the generated token. Stop with Ctrl+C to finalize the episode.

```sh
export M2A_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(24))')"
export M2A_BACKEND=mujoco M2A_PYTHON="$VIRTUAL_ENV/bin/python"
export M2A_DATA_DIR="$DATA" M2A_MJCF_DIR="$MODELS" M2A_CELL=P1/easy
export M2A_HOST=127.0.0.1 M2A_PORT=8765
episode="$(mktemp -d)"
export M2A_OUTPUT="$episode/runs" M2A_LOG_DIR="$episode/logs"
bash docker/sim/run.sh
```

For cells with several seeds, set `M2A_INSTANCE_ID` to select a specific one. The simulator defaults to four Cycles samples per pixel and eight rendering threads. Set `M2A_CYCLES_SAMPLES` and `M2A_CYCLES_THREADS` on the simulator to adjust them.

## Run with Harbor

The host needs Docker and Compose v2. Allow the simulator user (UID 1234) to read the selected data and model directories. Build the two images and generate a host-specific Compose overlay. Only the simulator receives the two read-only mounts.

```sh
bash docker/build.sh client
export M2A_SIM_IMAGE=m2a-mujoco:4.2.0
docker build -f docker/mujoco/Dockerfile -t "$M2A_SIM_IMAGE" .
export M2A_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(24))')"
python3 harbor/make_host_compose.py --package "$DATA" --mujoco "$MODELS" > /srv/m2a/host.yaml
```

Choose a spec listed in the filtered `$DATA/INSTANCE-MAP.json`. For example, select the first entry for a smoke test. The verifier uses the same simulator finalization protocol as the default backend.

```sh
spec="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["spec"])' "$DATA/INSTANCE-MAP.json")"
python3 harbor/make_task.py --package "$DATA" --layout "$DATA/$spec" --out /srv/m2a/tasks/smoke
harbor run -y -a nop -n 1 -p /srv/m2a/tasks/smoke --extra-docker-compose /srv/m2a/host.yaml
```

## Assemble models from existing prop conversions

Skip this step when using prepared models. The assembly tool starts with an **existing prop MJCF conversion** and a checkout of [Mind2Act-MuJoCo](https://github.com/Mind2Act-Benchmark/Mind2Act-MuJoCo/tree/ed5705c34d38d2b8c8d9e6a7a5ee7693928600b8). It reads the upstream X5 definition and cooked collision meshes. It cannot convert arbitrary USD files to MJCF.

Use the simulator Python environment. The conversion directory must contain `models/<key>/model.xml` plus local, content-addressed assets. Its `metrics.json` maps each key to `instance`, `spec_sha256` and `xml_sha`. Choose a new output directory.

```sh
python tools/prepare_mujoco.py --models /srv/m2a/converted-props \
  --source /srv/Mind2Act-MuJoCo --output /srv/m2a/mujoco
```

The tool adds the arms and grippers, aligns the physics timestep to the control clock and compiles each model before writing the index. Each index entry maps an instance ID to a model directory key, a layout digest and a table of file digests.
