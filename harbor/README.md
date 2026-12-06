# Mind2Act Harbor

This directory wraps the official Mind2Act evaluation as a [Harbor](https://github.com/harbor-framework/harbor) sandbox. An AI agent such as Claude Code or Codex solves a Mind2Act task inside it, gets scored automatically, and leaves a complete trace.

Two goals:

- **Environment and scoring match the official ones.** Scene, physics (120 Hz), success checks, scoring and the main loop all call the official code `mind2act_eval`; nothing is rewritten here. Replaying a demonstration gives the same score as the official replay, down to every float; `move_eef` planning and execution follow the official implementation. How the agent interacts with the environment differs from the official agent protocol; see "Differences from the official agent protocol".
- **Traces are easy to collect.** Every request, every motion and the final result of every episode are recorded, so episodes can be audited, rescored and later turned into data.

Every command below runs from the repository root.

## Architecture: two containers

```
client container                                   server container

AI agent (Claude Code, Codex)                      m2a_server
  └─ m2a command                                     ├─ cuRobo: turns a target pose into joint rows
       │                                             └─ official run_episode: Isaac Sim physics, checks, scoring
       │   move_eef (target pose)
       ├──────────────────────────────────────────→
       │
       │   reply: new state, camera images, message
       ←──────────────────────────────────────────┤
```

- **Client container:** the AI agent and the `m2a` command (`m2a_client`, a single file). Its only environment variables are `M2A_URL`, `M2A_TOKEN` and `M2A_DIR`. It cannot see the layout, assets, official code or score.
- **Server container:** `m2a_server` runs one episode: one server, one agent, one token, no reset. Layout, assets, official code and scoring live here.
- **Two images shared by every task:** the server image (Isaac Sim, cuRobo, `m2a_server`) and the client image (`m2a`). The data package (official code `code/`, assets, layouts) is not baked into an image; it is mounted at `/data` in the server container, and `M2A_SPEC` at start-up picks the task. Another Mind2Act data package with the same structure only changes the mount, not the images.
- In a Harbor task the two containers are the services `main` and `simulator`.
- After the episode, Harbor starts a separate verifier container that reads the result and writes `reward = score / 100`. An invalid episode gets no reward: it counts as an error, not as 0.

## Running in Harbor

One layout makes one task; the agent is scored when it finishes.

### Requirements

- A Linux machine with an NVIDIA GPU and Docker;
- Harbor 0.27.0 (`uv tool install harbor==0.27.0`) with its default settings;
- A Mind2Act data package: made from the released assets (step 0 below), or a prepared directory with `code/mind2act_eval` and `scene/`, such as `pr5/`;
- For the builds, access to `nvcr.io` (the official Isaac Sim 5.1.0 image, about 23 GB) and GitHub (the cuRobo source, 96 MB).

### Six steps

**0. Make a data package.** Skip this if you already have one such as `pr5/`. It is made from the released assets, downloading only the archives you need. For PR5 validation:

```sh
REV=8690686b0b5de5979c3fb516d5888f0df6df4b31
hf download Mind2Act-World/mind2act-dev-assets --repo-type dataset --revision $REV --local-dir /path/to/assets \
  release-v1.0.1/INSTANCE-MAP.json release-v1.0.1/SHA256SUMS release-v1.0.1/archives/validation-PR5-01.tar.zst
curl -LO https://github.com/Mind2Act/Mind2Act_World/releases/download/v1.0.6/mind2act_dev-1.0.6-py3-none-any.whl
python3 harbor/task/make_package.py --release /path/to/assets/release-v1.0.1 --wheel mind2act_dev-1.0.6-py3-none-any.whl \
  --out /path/to/<package> --task PR5 --split validation
```

The archives needed are the `archive` of each instance in `INSTANCE-MAP.json`; the script lists any that are missing. `INSTANCE-MAP.json` and the archives are checked against `SHA256SUMS`; after unpacking, every layout file is checked too, along with every asset it references. To add another task to the same package, run it again with another `--task` and `--split`.

**1. Build three images.** Once per machine; every task shares them.

```sh
bash harbor/task/build_base_image.sh
bash harbor/task/build_simulator_image.sh
bash harbor/task/build_client_image.sh
```

- **Simulator base `m2a-base:latest`** (`harbor/task/simulator/Dockerfile.base`): starts from the official `nvcr.io/nvidia/isaac-sim:5.1.0`, adds ffmpeg and the two Python packages the official evaluation lacks there (shapely, h5py), and installs the officially pinned cuRobo `d17b54c` (fork `yuechen0614/curobo`) in `/opt/curobo`. Its bundled torch `2.7.0+cu128` already supports sm_120. Python packages are pinned by version and sha256 (`harbor/task/simulator/base-requirements.txt`) and installed with `--no-deps`, leaving Isaac Sim's own packages untouched. NVIDIA's license does not allow redistributing an image containing Isaac Sim, so every machine builds its own.
- **Simulator `m2a-sim:latest`** only copies a few files onto the base and needs no network. **Agent image `m2a-client:latest`** downloads Claude Code and three Python packages for looking at images.
- `APT_MIRROR` and `PIP_INDEX_URL` choose package mirrors for the base and agent images, e.g. `APT_MIRROR=mirrors.example.org PIP_INDEX_URL=https://mirror.example.org/simple`; unset, the official Ubuntu, Debian and PyPI sources are used. The cuRobo source comes from GitHub and is checked against its sha256; if GitHub is slow, point `CUROBO_URL` at a mirror or set `HTTPS_PROXY`, as described at the top of `harbor/task/build_base_image.sh`.
- Rebuild the simulator image after changing `m2a_server` or rebuilding the base; rebuild the agent image after changing `m2a_client`.

**2. Generate this machine's configuration.** Once per machine.

```sh
python3 harbor/task/make_host_compose.py --gpu 5 --package /path/to/<package> > /path/on/this/host/host.yaml
```

It holds this machine's GPU, driver libraries and package path, so it stays outside the repository. For another package, regenerate it with another `--package`; the images stay as they are.

**3. Make tasks.**

```sh
python3 harbor/task/make_task.py --layout /path/to/<package>/<layout>.json
```

In a package made from the released assets, a layout's path is its `spec` in `INSTANCE-MAP.json`. Tasks are written to `harbor/tasks/<id>/`, which is not tracked. For `oracle` to replay a demonstration, first turn the demonstration into joint rows (this needs Isaac's Python) and pass `--rows rows.json` when making the task:

```sh
python3 harbor/tools/h5_to_rows.py <episode.hdf5> <replay.json> rows.json
```

**4. Run.**

Copy `harbor/task/examples/job.yaml` and `harbor/task/examples/env.example` out of the repository, fill in the values, then:

```sh
source /path/to/env.example
harbor run -y -c /path/to/job.yaml
```

`job.yaml` says which tasks to run, which agent and model, where the step 2 configuration is, and how many episodes run at once. `env.example` sets this batch's token and the simulator image.

- Every episode starts its own Isaac Sim, so the example runs one at a time (Harbor's default is 4). Raise `n_concurrent_trials` with more GPUs.
- The example runs every task under `harbor/tasks/`. To run a few, replace `datasets` with `tasks` and list each as `- path: harbor/tasks/<id>`.
- To check the environment with `nop` or `oracle`, change `name` and delete the three model settings under it.

Adding `--install-only` once checks the images and the model connection without letting the agent work on the task.

**5. Read the results.** Each episode is under `jobs/<job name>/<task>__<id>/`:

- `verifier/reward.txt`: the score divided by 100. Without this file the episode failed (simulation or planning broke); it is not a 0;
- `verifier/grade.json`: what the grade is based on;
- `artifacts/simulation/`: the episode's raw output (`outcome.json`, `events.jsonl`, the official evaluation output);
- `agent/`: the agent's conversation.

### Agents

Set `name` under `agents` in `job.yaml` to one of:

| agent | what it does |
|---|---|
| `claude-code` | The agent under evaluation, preinstalled in the image. Set `model_name` and `base_url` to the model and its API endpoint, and `model_api_key_name` to the **name of the environment variable** holding the key; Harbor reads it, so the key appears in no configuration or log. For a model name Harbor does not know, add `skip_model_parsing: true` |
| `nop` | Does nothing; should get a valid 0. Checks the environment |
| `oracle` | Replays the demonstration; should score the same as the official replay. Needs `--rows` when making the task and `M2A_ALLOW_JOINTS=1` in `env.example` |
| `codex` | Not usable yet: it is not preinstalled in the image |

### Network

- Network access is not restricted and no proxy is configured.
- At run time the only requirement is that the agent's container (`main`) reaches the model API.
- Claude Code is preinstalled in the agent image, so Harbor does not download it when an episode starts.

## Using the client

The agent controls the robot only through the `m2a` command. An episode goes roughly like this:

1. `m2a spec`: read once the task description and rubric, the robot manual, the available actions and their limits, the simulation time budget, and the current state of both hands.
2. `m2a observe`: see the current state. The three camera images are saved under `$M2A_DIR/tick_<n>/`; open the files to look at them.
3. Act: `m2a move_eef '{"left_z": 0.9}'` or `m2a wait 120`. Every command prints the new state and saves new images. The `message` field says whether the action ran and how close it got.
4. Look at the images, decide the next step, go back to 3.
5. Stop when done. The final state is the one that is scored.

Exit code: 0 success; 1 refused, or the episode has ended; 2 usage or connection error.

## Interface

### Two units: ticks and rows

- A **tick** is one simulation frame. Each physics step advances the world by 1/120 s, so 120 ticks are one second of simulated time. 120 Hz is set by Mind2Act (`physics_hz` in the layout; Isaac Sim starts with `physics_dt = 1/120`).
- A **row** is one pose target for the robot, 14 numbers: 6 left arm joint angles (radians), left gripper (0 closed, 1 open), 6 right arm joint angles, right gripper. Control runs at 30 Hz, so one row covers 4 ticks (1/30 s). Think of rows as animation keyframes.
- **One action** is a sequence of rows: 30 rows are 1 second, 300 rows 10 seconds. The agent gets new images once the sequence has played.
- Simulated time passes only while an action runs. Thinking, writing code and looking at images cost no ticks.

### HTTP interface and actions

There are two HTTP endpoints. `GET /v1/spec` returns the description: `robot_manual`, `task_recipe` and each action's `meaning` are the text the official evaluation package writes for agents, generated at the start of each episode by the official code for this episode's task, difficulty, table height and robot base positions. The robot manual only drops two sentences that apply to the official agent alone, the 150-call limit and `memory_resolve` / `give_up` (see `m2a_server/agent_text.py`). `POST /v1/step` takes `{"request_id": ..., "action": ...}`; an `action` of `null` only observes. Whatever the action, only joint rows reach the official `run_episode`.

| action | what it does | limits |
|---|---|---|
| observe (`action: null`) | current state and three camera images | no ticks |
| `move_eef` | moves the grasp point to a target pose; the planner fills in the path | see the next section |
| `wait` | holds the current target | 1 to 1200 ticks (at most 10 s) |
| `joints` | sends joint rows directly | **off by default**, only for replaying demonstrations (`--allow-joints`). 1 to 4096 rows; joints are only bounded at ±2π, not by the real limits, and speed is not limited |

Every action needs an unused `request_id`, and only one action runs at a time. A malformed request never reaches the simulation, costs no ticks, and is recorded in `events.jsonl`.

### move_eef

Same semantics as the official RoboProbe `move_eef`. Each hand has 7 dimensions, prefixed `left_` or `right_`:

- `x`, `y`, `z`: world coordinates (metres) of the point between the two fingers that holds an object. Within ±0.8 m of that arm's base, with `z` at least 0.70 m.
- `pitch_deg`, `roll_deg`, `yaw_deg`: angles (degrees) relative to a straight-down grasp. Pitch and yaw within ±180, roll within ±90.
- `gripper`: 0 closed, 1 open.

Give only the dimensions to change; the rest stay as they are. An action is refused when the target is out of reach, planning fails, or at safe speed it would take more than 10 s (300 rows). If one of two hands is refused, neither moves. A refusal costs no ticks and the reply gives the reason; the agent should split the move into shorter ones.

#### Example: the left hand picks up a cup

Say the agent estimates from the images that the cup is at about x = -0.25, y = -0.10, and the table top is at about 0.77 m. It would send, step by step:

```sh
# 1. Open the gripper and move above the cup, a little above the table
m2a move_eef '{"left_x": -0.25, "left_y": -0.10, "left_z": 0.95, "left_gripper": 1}'

# 2. Only go down; x, y and orientation are left out, so they stay
m2a move_eef '{"left_z": 0.82}'

# 3. Close the gripper
m2a move_eef '{"left_gripper": 0}'

# 4. Lift
m2a move_eef '{"left_z": 1.0}'
```

To turn the wrist 90 degrees to grasp the handle, add `"left_yaw_deg": 90`. To move both hands together, give `left_...` and `right_...` in the same command; the two hands get the same number of rows and arrive together.

After each command the reply has a message, the current state and new camera images, for example:

```
Accepted: playing 45 waypoints (1.5s). The last 6 move the gripper, once the arm has arrived.
The next observation reports how close the grasp point landed.
```

The agent looks at the images, judges whether the position is right, and decides the next step.

#### What one move_eef becomes

Taking step 1:

1. cuRobo plans the left arm's joint path from where it is to the target. Its collision world holds only the table top; it does not see objects such as the cup.
2. The path is cut so that each joint turns at most 0.05 rad per row. Say that gives 39 rows; opening the gripper adds 6 more (at most 0.18 per row), 45 in all. The gripper moves only after the arm has arrived.
3. The rows go to the simulation. Each row is those 14 numbers, for example:

```
[-0.12, 1.05, -0.88, 0.02, 0.41, 0.10,  1.0,   0.0, 0.9, -0.8, 0.0, 0.3, 0.0,  0.0]
 └────── 6 left arm joint angles ──────┘  left   └─── 6 right arm joint angles ───┘ right
```

The numbers are only illustrative. Each of the 45 rows covers 4 ticks, 180 ticks in all, or 1.5 s of simulated time.

#### Compared with VLAs and RobotWorld

End-effector poses and joint angles convert into each other through IK, so *what* is controlled is not the key difference. The key difference is whether one action gives an end point or a whole trajectory:

| | controls | one action gives | the path in between |
|---|---|---|---|
| VLA | joint angles or end-effector pose, depending on training data | a dense trajectory, e.g. 32 points | decided point by point by the model |
| RobotWorld (most environments) | native low-level actions, e.g. end-effector deltas | a few "action × repeat count" | split up by the agent |
| official Mind2Act agent, RoboDojo, this sandbox | absolute end-effector pose | one end point | connected by the planner |

- **VLA:** the VLA the official code connects outputs 32 rows per inference (about 1.07 s), executes the first K (fixed per episode), then looks again. 32 is fixed by the model architecture.
- **This sandbox:** `move_eef` only takes an end point, as the official Mind2Act agent protocol defines it, coming from RoboDojo's L3 end-effector agent (the RoboProbe implementation). RobotWorld's RoboDojo tasks use the same `move_eef`. The number of rows follows from the distance, at most 300.
- To let the agent produce trajectories, enable `joints` or add an "end-effector path" action; but that is no longer the official agent protocol, and scores must be labelled accordingly.

## Limits of an episode

- **Simulated time:** the tick limit is the official agent budget, four times the end-to-end budget. For PR5 that is about 10,000 ticks, roughly 85 s of simulated time. The episode ends when it runs out.
- **Wall clock:** the agent timeout in Harbor defaults to 1800 s (`make_task.py --agent-timeout-s`). On timeout, the state at that moment is scored. The official agent gets 6 hours.
- **Model calls:** the official agent has a limit of 150 decisions (one model reply each, one tool call per reply). In Harbor the agent calls the model API directly and the simulation cannot see it, so there is **no** such limit. This is the main difference from the official protocol; results must be labelled as the Harbor protocol.
- **Scoring:** the official code. Success scores 100; otherwise partial credit per completed subgoal.

## Differences from the official agent protocol

The same joint rows give the same result and score as the official code. But what the agent receives and can do differs from the official agent, so scores here are not directly comparable with official agent scores and must be labelled as the Harbor protocol.

| | official agent | here (Claude Code, Codex, ...) |
|---|---|---|
| action tools | `move_eef`, `wait_steps`, `memory_resolve`, `give_up` | `move_eef`, `wait` (same as `wait_steps`), plus `observe` and `spec`; no `memory_resolve` (images are files, always available) and no `give_up` (the episode ends when the agent stops) |
| per turn | exactly one tool call per model reply | unlimited: many turns of thought, or a script sending actions |
| other abilities | none | shell, Python, file system |
| observation | three images, state, last result and remaining budget pushed every turn; only the latest images kept | requested by the agent; how many images it looks at is up to the harness |
| images | passed through the official `vision_model_view_array`, then encoded | plain JPEG (quality 95); whether this matches the official processing is not verified |
| prompts | the official fixed system prompt and per-turn template | Harbor's `instruction.md` plus the official task description, rubric and robot manual from spec, under the harness's own system prompt |
| budget | tick limit, 150 decisions, 6 hours wall clock | same tick limit; no decision limit; 1800 s wall clock by default |

Comparable scores need a separate Harbor agent that runs the official loop; see TODO.

## TODO

- [ ] **Official-protocol track (undecided).** A custom Harbor agent that runs the official agent loop in the client container: push observations every turn, offer only the four official tools, use the official prompts verbatim, call the model API itself and count up to 150 decisions. Only such scores compare with the official agent's.
- [ ] **Full Claude Code and Codex episodes in Harbor.** Claude Code works end to end: in a 3-minute trial on 2026-12-02 it read the description with `m2a`, looked at the images and sent one `move_eef`; after it stopped the episode was valid with 0. In a 10-minute episode it sent 12 `move_eef` (7 accepted, 5 refused as out of reach) and cropped and enlarged images to look at them; but each round of thinking with images took the model 40 to 105 s, only 3 s of simulated time passed, and the task was not completed. Codex is not there yet: it is not preinstalled in the image.
- [ ] **Trace collection.** Each episode now leaves:
  - `events.jsonl`: every request, refused requests, and the start and end of every motion;
  - `outcome.json`: score and validity;
  - `episode/`: the official output; the PR5 evidence is in `episode/PR5/raw-trace.jsonl`;
  - `planner/`: every planning request and result;
  - the agent's conversation and the images it looked at: in Harbor's agent logs and `$M2A_DIR`.

  Still missing: one dataset of observation images, actions and joint states aligned by tick, and video.
- [ ] **Count model calls.** Add a counting-only model proxy to the client container, see how many calls an episode uses, then decide on a limit.

## Development and checks

```
harbor/
  m2a_server/          the server that runs one episode, a Python package
  m2a_client           the agent's command, a single file; installed as m2a in the container
  task/                the Harbor task package
    template/             the task template make_task.py fills in
    simulator/            the simulator image and its base: Dockerfile, Dockerfile.base, base-requirements.txt, run.sh, finalize.sh
    client/               the agent's image: Dockerfile
    examples/             job.yaml, env.example
    make_package.py       makes a data package from the released assets
    make_task.py          makes tasks
    make_host_compose.py  generates this machine's configuration
    build_*_image.sh      builds the three images
    checks/, m2a_agents.py  scripts and agents for checking a task package
  tests/               CPU tests; no GPU or Docker
  tools/               check scripts; GPU checks of the Isaac backend and move_eef
```

### Checks and tests

Lint, project rules and every CPU test, no GPU, about 20 seconds. Needs Python 3.11 with this repository installed, and zstd:

```sh
pip install -e .
pip install -r harbor/requirements-dev.txt
bash harbor/tools/check.sh
```

The tests alone: `python3 -m pytest harbor/tests`; one file: `python3 -m pytest harbor/tests/test_server.py`.

### One local episode (fake simulation)

Needs Python 3.11, numpy, Pillow and `mind2act_eval` (`pip install -e .` above):

```sh
cd harbor
export M2A_TOKEN=$(python3 -c 'import secrets;print(secrets.token_hex(24))')
python3.11 -m m2a_server --backend fake --output /path/to/empty_dir --port 8765
```

In another terminal in `harbor/`, with the same `M2A_TOKEN`:

```sh
./m2a_client spec
./m2a_client observe
./m2a_client wait 60
```

To finish: `touch <output>/finalize.request`, or send the server SIGTERM / Ctrl-C. The result is `<output>/outcome.json`; the `finalized` file appears once it is written, and an episode with `valid` false does not count.

The first source address that connects with the token becomes the episode's agent; other sources get `taken` even with the right token. Operators should therefore check readiness with `/healthz` rather than connecting.

### Checking on a GPU machine (no Docker)

Needs the Python 3.11 of Isaac Sim 5.1, the official dependencies, and a layout with a demonstration, e.g. PR5:

```sh
ID=PR5-easy-train-002-source-semantic-coverage-v1
ISAAC_PYTHON=/path/to/python bash harbor/tools/check_isaac.sh /path/to/out \
  pr5/easy/train/layouts/$ID.json <asset root> \
  pr5/easy/train/demos/$ID/episode.hdf5 pr5/easy/train/demos/$ID/replay.json pr5/code
```

The asset root is the one the package's own `run_episode.sh` passes to `--asset-root`. Four episodes run: an interactive check, the official replay twice, the server replay, then a comparison (`ONCE=1` runs the official replay once). It passes only if the last line says "all passed".

To start one episode with `move_eef` (as in real tasks: no `--allow-joints`, only `move_eef` and `wait`), from `harbor/`:

```sh
"$ISAAC_PYTHON" -m m2a_server --backend isaac --output /path/to/empty_dir \
  --backend-config '{"spec": "<layout json>", "asset_root": "<asset root>", "planner": {}}'
```

- The GPU (`CUDA_VISIBLE_DEVICES`, which the official code requires) and Isaac's EULA are set by whoever starts the server; see `check_isaac.sh`.
- The planner is a separate process the server starts (`planner_service.py`). It listens only on `127.0.0.1`, and its requests and replies have the same format as the official planning service. The robot description is cuRobo's own `robot/x5_v2`, by default in `/opt/curobo`; both arms' mount poses and the table height are read from the scene.
- With the gripper at 0, the reading with nothing held is 0.185: the fingers' target lies 1 cm beyond the physical stop, and the reading is higher only when holding something.
- To check `move_eef`: `harbor/tools/check_move_eef.sh <output dir> <layout.json> <asset root> <official code dir>`, which also needs cuRobo. It sends 19 requests through `m2a`; 15 must arrive and 4 must be refused.
