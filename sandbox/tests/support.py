"""Shared by the CPU tests: the repository on the import path, a server in this process, and bounded waits.

Run every test from the repository root with tools/check.sh, or:

    PYTHONPATH=<official code>:. python3 -m unittest discover -s tests -t tests
"""
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from m2a_server import app  # noqa: E402

TOKEN = "t" * 32
DEADLINE_S = 20.


def wait_until(condition, timeout=DEADLINE_S, what="condition"):
    """Poll condition until it is true; raise AssertionError after timeout seconds."""
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out after {timeout} s waiting for {what}")
        time.sleep(0.005)


def http_call(address, method, path, body=None, token=TOKEN, raw=None, headers=None, source="127.0.0.1"):
    connection = http.client.HTTPConnection(*address, timeout=30, source_address=(source, 0))
    data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
    head = dict(headers or {})
    if token:
        head["Authorization"] = "Bearer " + token
    connection.request(method, path, body=data, headers=head)
    response = connection.getresponse()
    payload = response.read()
    ctype = response.getheader("Content-Type", "")
    connection.close()
    value = json.loads(payload) if ctype.startswith("application/json") else payload
    return response.status, value


def row(left1=0., left_gripper=1., right1=0.):
    return [left1, 0., 0., 0., 0., 0., left_gripper, right1, 0., 0., 0., 0., 0., 1.]


class Running:
    """One server in this process: run_episode on a worker thread, HTTP on another."""

    def __init__(self, *options, config=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.output = Path(self.tmp.name) / "runs"
        listening, self.code = threading.Event(), None
        with mock.patch.dict(os.environ, M2A_TOKEN=TOKEN):
            args = app.parse([
                "--backend", "fake",
                "--backend-config", json.dumps(config or {}),
                "--output", str(self.output),
                "--port", "0",
                *options,
            ])

            def note(httpd, port):
                self.address, self.port = ("127.0.0.1", httpd.server_port), port
                listening.set()

            def run():
                self.code = app.serve(args, on_listening=note)

            self.thread = threading.Thread(target=run, daemon=True)
            self.thread.start()
            if not listening.wait(DEADLINE_S):
                raise AssertionError("the server did not start listening")
        wait_until(
            lambda: self.http("GET", "/healthz", token=None)[0] == 200 or (self.output / "finalized").exists(),
            what="the server to be ready",
        )

    def http(self, method, path, body=None, **options):
        return http_call(self.address, method, path, body, **options)

    def state(self):
        return self.http("GET", "/robot/state")

    def camera(self, name):
        return self.http("GET", f"/camera/{name}")

    def trajectory(self, body):
        return self.http("POST", "/robot/trajectory", body)

    def joints(self, rows):
        return self.http("POST", "/robot/joints", {"rows": rows})

    def events(self):
        path = self.output / "events.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def finish(self):
        (self.output / "finalize.request").touch()
        self.thread.join(DEADLINE_S)
        assert not self.thread.is_alive(), "the server did not stop after finalize"
        return json.loads((self.output / "outcome.json").read_text())

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.thread.is_alive():
            self.finish()
        self.tmp.cleanup()
