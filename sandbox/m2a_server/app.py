"""Run one episode behind the device HTTP API, then leave the result for the verifier.

    M2A_TOKEN=... python -m m2a_server --backend fake --output /runs
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

from mind2act_eval.contracts import ConsumerKind, to_json
from mind2act_eval.runner import EpisodeLimits, run_episode

from .http_server import make_server
from .port import ActionPort
from .service import Service

OUTCOME_SCHEMA = "mind2act.server_outcome.v1"


def _row_task(row):
    return str(row.get("task") or row.get("task_id") or "")


def _row_mode(row):
    return str(row.get("mode") or "")


def _case_id(row):
    if row.get("case_id"):
        return str(row["case_id"])
    base = f"{_row_task(row)}_{row.get('difficulty', '')}_{row.get('instance_id', '')}"
    mode = _row_mode(row)
    return f"{mode}_{base}" if mode else base


def _mode_instance_id(row):
    mode = _row_mode(row)
    instance_id = str(row.get("instance_id") or "")
    return f"{mode}_{instance_id}" if mode and instance_id else ""


def resolve_instance(data_dir, *, instance_id=None, cell=None, mode=None):
    """Resolve (spec_path, asset_root_path) from INSTANCE-MAP.json or SCENES.json under ``data_dir``."""
    if not instance_id and not cell:
        raise ValueError("provide instance_id, cell, or both")
    root = Path(data_dir)
    index = next((root / name for name in ("INSTANCE-MAP.json", "SCENES.json") if (root / name).is_file()), None)
    if index is None:
        raise ValueError(f"missing INSTANCE-MAP.json or SCENES.json under {data_dir}")
    rows = json.loads(index.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise ValueError(f"{index.name} must be a JSON list")
    candidates = rows
    if mode:
        candidates = [row for row in candidates if (_row_mode(row) or "clean") == mode]
        if not candidates:
            raise ValueError(f"no instance in {index.name} matches mode: {mode}")
    if cell:
        parts = [part.strip() for part in cell.split("/") if part.strip()]
        if len(parts) not in (2, 3, 4):
            raise ValueError(
                f"cell must be TASK/DIFFICULTY, TASK/DIFFICULTY/(SPLIT|MODE), or TASK/DIFFICULTY/SPLIT/MODE, got: {cell}"
            )
        task, difficulty = parts[0], parts[1]
        split = None
        cell_mode = None
        if len(parts) == 3:
            if parts[2] in ("clean", "random"):
                cell_mode = parts[2]
            else:
                split = parts[2]
        elif len(parts) == 4:
            split, cell_mode = parts[2], parts[3]
        candidates = [
            row for row in candidates
            if _row_task(row) == task
            and row.get("difficulty") == difficulty
            and (split is None or row.get("split") == split)
            and (cell_mode is None or (_row_mode(row) or "clean") == cell_mode)
        ]
        if not candidates:
            raise ValueError(f"no instance in {index.name} matches cell: {cell}")
    if instance_id:
        matches = [
            row for row in candidates
            if row.get("spec") == instance_id
            or _case_id(row) == instance_id
            or _mode_instance_id(row) == instance_id
        ]
        if not matches:
            matches = [row for row in candidates if row.get("instance_id") == instance_id]
        if not matches:
            detail = f"{instance_id} (cell={cell})" if cell else instance_id
            raise ValueError(f"instance_id not found in {index.name}: {detail}")
        distinct_specs = {row.get("spec") for row in matches}
        if len(distinct_specs) > 1:
            choices = ", ".join(_case_id(row) for row in matches[:5])
            raise ValueError(
                f"ambiguous instance_id {instance_id!r} matches {len(distinct_specs)} specs "
                f"({choices}); specify M2A_CELL, M2A_MODE, case_id, or M2A_SPEC"
            )
    else:
        matches = sorted(
            candidates,
            key=lambda row: (
                row.get("split") != "validation",
                (_row_mode(row) or "clean") != "clean",
                row.get("instance_id", ""),
                row.get("spec", ""),
            ),
        )
    spec = Path(os.path.normpath(root / matches[0]["spec"]))
    asset_rel = matches[0]["asset_root"]
    asset_root = Path(os.path.normpath(root / asset_rel)) if asset_rel not in ("", ".") else root
    if not spec.is_file():
        raise ValueError(f"resolved spec does not exist: {spec}")
    if not asset_root.is_dir():
        raise ValueError(f"resolved asset_root does not exist: {asset_root}")
    return str(spec), str(asset_root)


def write_atomic(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_result(output, outcome):
    """Write outcome.json, then the finalized marker.

    Returns 0, or 3 when the result cannot be written.
    """
    try:
        write_atomic(output / "outcome.json", outcome)
        (output / "finalized").write_text("complete\n")
    except OSError as error:
        print(f"m2a: cannot write the result into {output}: {error}", file=sys.stderr, flush=True)
        return 3
    return 0


def parse(argv=None):
    parser = argparse.ArgumentParser(prog="m2a_server")
    parser.add_argument("--backend", required=True, help="module under m2a_server.backends, e.g. fake")
    parser.add_argument("--backend-config", default="{}", help="JSON object passed to the backend")
    parser.add_argument("--output", required=True, type=Path, help="server-owned directory; never share it with the agent")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--physics-ticks", type=int, help="simulated time budget; default is the backend's")
    parser.add_argument("--wall-s", type=float, default=21600., help="stop and score after this much wall time")
    parser.add_argument("--idle-s", type=float, default=1800., help="stop and score after this long without a request")
    parser.add_argument("--allow-joints", action="store_true", help="enable POST /robot/joints for demonstration replay")
    parser.add_argument("--no-bind-agent-ip", action="store_true", help="do not pin the episode to the first client IP")
    parser.add_argument("--devices-dir", type=Path, help="override static public devices directory")
    return parser.parse_args(argv)


def serve(args, *, on_listening=None):
    """Run one episode behind the device HTTP API and write its outcome into ``args.output``."""
    token = os.environ.pop("M2A_TOKEN", "")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("--output must be empty: one server, one episode")
    stop = threading.Event()
    finalize_flag = output / "finalize.request"

    def handle_signals():
        """SIGTERM and Ctrl-C both mean: stop and score."""
        if threading.current_thread() is threading.main_thread():
            for number in (signal.SIGTERM, signal.SIGINT):
                signal.signal(number, lambda *_: stop.set())

    def stop_requested():
        return stop.is_set() or finalize_flag.exists()

    port = ActionPort(stop_requested=stop_requested, idle_s=args.idle_s, wall_s=args.wall_s)
    log_stream = (output / "server.log").open("a", buffering=1)
    events = (output / "events.jsonl").open("a", buffering=1)
    events_lock = threading.Lock()

    def log(text):
        log_stream.write(f"{time.time():.3f} {text}\n")

    def journal(kind, data):
        line = json.dumps({"event": kind, "time": round(time.time(), 3), **data}) + "\n"
        with events_lock:
            if not events.closed:
                events.write(line)

    backend = importlib.import_module("m2a_server.backends." + args.backend).create(json.loads(args.backend_config))
    ticks = args.physics_ticks or backend.physics_ticks
    service = Service(
        port,
        pose_reader=backend.poses,
        camera_calibration_reader=getattr(backend, "camera_calibration", None),
        devices_dir=args.devices_dir,
        allow_joints=args.allow_joints,
        journal=journal,
        log=log,
    )
    httpd = make_server(
        service,
        token,
        args.host,
        args.port,
        log,
        journal,
        bind_agent_ip=not args.no_bind_agent_ip,
    )
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True).start()
    if on_listening is not None:
        on_listening(httpd, port)
    print(json.dumps({"listening": True, "port": httpd.server_port}), flush=True)

    episode = output / "episode"
    episode.mkdir()
    handle_signals()
    try:
        spec, task, context = backend.prepare(episode)
        handle_signals()
        policy_kind = getattr(backend, "policy_kind", None)
        budget_version = getattr(backend, "budget_version", None)
        policy_wall_s = getattr(backend, "policy_wall_s", None)
        budget_source = getattr(backend, "budget_source", None)
        use_formal_budget = (
            policy_kind is not None
            and budget_version is not None
            and policy_wall_s is not None
            and not args.allow_joints
            and (args.physics_ticks is None or args.physics_ticks == backend.physics_ticks)
            and args.wall_s <= policy_wall_s
        )
        if use_formal_budget:
            limits = EpisodeLimits(ticks, policy_wall_s, policy_kind, budget_version)
            run_kwargs = {"budget_source": budget_source} if budget_source else {}
        else:
            limits = EpisodeLimits(ticks, args.wall_s + 3600.)
            run_kwargs = {}
        result = run_episode(
            spec,
            task,
            context,
            port,
            consumer_kind=ConsumerKind.MODEL,
            limits=limits,
            on_worker_exit_prepared=lambda _: None,
            **run_kwargs,
        )
        outcome = {
            "schema": OUTCOME_SCHEMA,
            "valid": result.infra_valid,
            "score": result.score,
            "termination": result.termination.value,
            "stop_detail": port.stop_detail,
            "ticks": result.ticks,
            "physics_ticks": ticks,
            "policy_kind": result.policy_kind,
            "budget_version": result.budget_version,
            "task_id": result.task_id,
            "instance_id": result.instance_id,
            "difficulty": spec.difficulty,
            "score_components": to_json(result.score_components),
            "error": result.error,
            "scoring_version": result.scoring_version,
            "padded_idle_step": port.padded_idle_step,
        }
    except BaseException as error:
        log(traceback.format_exc())
        outcome = {
            "schema": OUTCOME_SCHEMA,
            "valid": False,
            "score": None,
            "termination": "error",
            "error": f"{type(error).__name__}: {error}",
        }
    if args.backend == "mujoco":
        outcome["backend"] = "mujoco-4.2.0-cycles-experimental"
    port.close()
    code = write_result(output, outcome)
    if code:
        return code
    while port.observation is not None and not stop_requested():
        time.sleep(0.1)
    httpd.shutdown()
    httpd.server_close()
    events.close()
    log_stream.close()
    return 0 if outcome["valid"] else 1


def main(argv=None):
    """End with os._exit, as the official worker does: with Isaac loaded, a normal exit may hang."""
    try:
        code = serve(parse(argv))
    except SystemExit as stop:
        code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
        if stop.code is not None and not isinstance(stop.code, int):
            print(stop.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 2
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
