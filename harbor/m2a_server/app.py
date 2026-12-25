"""Run one episode behind the API, then leave the result for the verifier.

    M2A_TOKEN=... python -m m2a_server --backend isaac --backend-config '{...}' --output /runs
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
from .protocol import Rules
from .service import Service

OUTCOME_SCHEMA = "mind2act.server_outcome.v1"


def write_atomic(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_result(output, outcome):
    """Write outcome.json, then the finalized marker.

    Returns 0, or 3 when the result cannot be written. The episode is then lost, and the caller
    ends the process at once: falling into an interpreter shutdown with Isaac loaded may never
    finish, and a process that stays alive keeps its GPU and leaves finalize.sh waiting.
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
    parser.add_argument("--backend", required=True, help="module under m2a_server.backends, e.g. isaac")
    parser.add_argument("--backend-config", default="{}", help="JSON object passed to the backend")
    parser.add_argument("--output", required=True, type=Path, help="server-owned directory; never share it with the agent")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--physics-ticks", type=int, help="simulated time budget; default is the backend's")
    parser.add_argument("--wall-s", type=float, default=21600., help="stop and score after this much wall time")
    parser.add_argument("--idle-s", type=float, default=1800., help="stop and score after this long without a request")
    parser.add_argument("--allow-joints", action="store_true", help="also accept raw joint rows")
    return parser.parse_args(argv)


def serve(args, *, on_listening=None):
    """Run one episode behind the API and write its outcome into ``args.output``.

    The port ends the episode at ``--wall-s`` so that a slow agent is still scored; run_episode's
    own wall limit only guards against a hang. The exit callback handed to run_episode does
    nothing on purpose: closing Isaac there could end this process before the outcome is written,
    so main() ends the process instead. The server then answers "done" until it is stopped, unless
    the result could not be written, which ends it at once with exit code 3. The outcome carries
    ``padded_idle_step``: True when the episode was stopped before any action and so was first
    held still for one row, which the official scorers need to score it at all.
    """
    token = os.environ.pop("M2A_TOKEN", "")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise SystemExit("--output must be empty: one server, one episode")
    stop = threading.Event()
    finalize_flag = output / "finalize.request"

    def handle_signals():
        """SIGTERM and Ctrl-C both mean: stop and score.

        Installed a second time once the simulator is up, because it may have installed its own.
        """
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
    planner = backend.planner
    ticks = args.physics_ticks or backend.physics_ticks
    rules = Rules(eef_bounds=planner.bounds if planner else None, allow_joints=args.allow_joints)
    service = Service(port, rules, planner=planner, public=backend.public, physics_ticks=ticks, journal=journal, log=log)
    httpd = make_server(service, token, args.host, args.port, log, journal)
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
        result = run_episode(spec, task, context, port, consumer_kind=ConsumerKind.MODEL,
                             limits=EpisodeLimits(ticks, args.wall_s + 3600.),
                             on_worker_exit_prepared=lambda _: None)
        outcome = {"schema": OUTCOME_SCHEMA, "valid": result.infra_valid, "score": result.score,
                   "termination": result.termination.value, "stop_detail": port.stop_detail,
                   "ticks": result.ticks, "physics_ticks": ticks, "task_id": result.task_id,
                   "instance_id": result.instance_id, "difficulty": spec.difficulty,
                   "score_components": to_json(result.score_components), "error": result.error,
                   "scoring_version": result.scoring_version, "padded_idle_step": port.padded_idle_step}
    except BaseException as error:
        log(traceback.format_exc())
        outcome = {"schema": OUTCOME_SCHEMA, "valid": False, "score": None, "termination": "error",
                   "error": f"{type(error).__name__}: {error}"}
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
    """End with os._exit, as the official worker does: with Isaac loaded, a normal exit may hang.

    Whatever serve() raises ends here too: its traceback is printed and the exit code is 2, and a
    SystemExit that carries a message instead of a code prints it and exits with 1.
    """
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
