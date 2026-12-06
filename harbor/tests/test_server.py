"""CPU tests: the real run_episode with a fake simulator behind the real HTTP server."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from support import ROOT, TOKEN, Running, http_call, row, wait_until

from m2a_server import app, protocol
from m2a_server.backends import fake
from m2a_server.port import action_from_row
from mind2act_eval.contracts import ConsumerKind, PolicyStop
from mind2act_eval.runner import EpisodeLimits, run_episode


class ServerTest(unittest.TestCase):
    def test_success_ends_the_episode_and_scores_100(self):
        with Running() as server:
            status, reply = server.step({"type": "move_eef", "targets": {"left_x": .5, "left_gripper": 0}})
            self.assertEqual((status, reply["ok"], reply["done"]), (200, True, True))
            self.assertEqual(server.step({"type": "wait", "ticks": 4})[1]["message"], "The episode has ended.")
            self.assertTrue(server.step(None)[1]["done"])
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 100., "completed"))
        self.assertIs(outcome["padded_idle_step"], False)
        self.assertEqual(server.code, 0)

    def test_observe_is_free_and_returns_images_and_state(self):
        with Running() as server:
            first, second = server.step(None)[1], server.step(None)[1]
            self.assertEqual((first["tick"], second["tick"], first["executed_ticks"]), (0, 0, 0))
            self.assertEqual(set(first["observation"]["images"]), {"head", "left_wrist", "right_wrist"})
            self.assertEqual(len(first["observation"]["left_arm_rad"]), 6)

    def test_spec_says_how_to_read_a_closed_gripper(self):
        with Running() as server:
            gripper = server.http("GET", "/v1/spec")[1]["observation"]["gripper"]
        self.assertTrue(gripper.startswith("0 closed, 1 open"), gripper)
        self.assertRegex(gripper, r"Closed on nothing it reads about 0\.185")
        self.assertIn("0 is never reached", gripper)

    def test_wait_takes_exact_ticks(self):
        with Running() as server:
            for ticks, total in ((1, 1), (5, 6), (120, 126)):
                reply = server.step({"type": "wait", "ticks": ticks})[1]
                self.assertEqual((reply["executed_ticks"], reply["tick"]), (ticks, total))
                self.assertEqual(reply["remaining_ticks"], 1200 - total)
                self.assertEqual(reply["observation"]["tick"], total)

    def test_budget_exhaustion_scores_the_final_state(self):
        with Running("--physics-ticks", "10") as server:
            reply = server.step({"type": "wait", "ticks": 100})[1]
            self.assertEqual((reply["done"], reply["executed_ticks"], reply["remaining_ticks"]), (True, 10, 0))
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["termination"], outcome["score"]), (True, "physics_budget", 0.))

    def test_finalize_scores_an_unfinished_episode(self):
        with Running() as server:
            server.step({"type": "move_eef", "targets": {"left_x": .25}})
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["termination"], outcome["stop_detail"]),
                         (True, "policy_stop", "finalize"))
        self.assertTrue(0 < outcome["score"] < 15, outcome["score"])

    def test_finalize_interrupts_a_running_action(self):
        with Running("--physics-ticks", "4000000", "--allow-joints", config={"tick_s": .001}) as server:
            slow = threading.Thread(target=lambda: server.step({"type": "joints", "rows": [row(.1)] * 4096}))
            slow.start()
            wait_until(lambda: server.port.executed_ticks > 0, what="the action to start")
            outcome = server.finish()
            slow.join(20)
        self.assertTrue(outcome["valid"])
        self.assertLess(outcome["ticks"], 4096 * 4)

    def test_agent_that_never_connects_is_scored(self):
        with Running() as server:
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["ticks"], outcome["score"], outcome["padded_idle_step"]),
                         (True, 4, 0., True))

    def test_stopped_before_any_action_holds_one_row_then_scores(self):
        with Running() as server:
            self.assertEqual(server.step(None)[1]["tick"], 0)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["ticks"], outcome["score"], outcome["stop_detail"],
                          outcome["padded_idle_step"]), (True, 4, 0., "finalize", True))

    def test_idle_and_wall_limits_stop_and_score(self):
        for option, detail in (("--idle-s", "idle_limit"), ("--wall-s", "wall_limit")):
            with Running(option, "0.5") as server:
                server.step(None)
                wait_until((server.output / "finalized").exists, what=detail)
                self.assertTrue(server.step(None)[1]["done"])
                outcome = server.finish()
            self.assertEqual((outcome["valid"], outcome["stop_detail"]), (True, detail))

    def test_irreversible_failure_ends_with_zero(self):
        with Running() as server:
            self.assertTrue(server.step({"type": "move_eef", "targets": {"right_x": 2.5}})[1]["done"])
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 0., "task_failure"))

    def test_simulator_crash_is_invalid_not_zero_and_leaks_nothing(self):
        with Running(config={"fail_at_tick": 5}) as server:
            status, reply = server.step({"type": "wait", "ticks": 60})
            self.assertTrue(reply["done"])
            self.assertNotIn("secret", json.dumps(reply))
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"]), (False, None))
        self.assertEqual(server.code, 1)

    def test_planner_crash_is_invalid_and_does_not_block_others(self):
        with Running() as server:
            replies = []
            slow = threading.Thread(target=lambda: replies.append(
                server.step({"type": "move_eef", "targets": {"left_x": 2.95}})))
            slow.start()
            wait_until(lambda: [e["event"] for e in server.events()] == ["requested"], what="the planner request to start")
            self.assertEqual(server.step({"type": "wait", "ticks": 4})[1]["error"], "busy")
            self.assertTrue(slow.is_alive(), "busy must be answered while the planner is still working")
            slow.join(10)
            self.assertEqual((replies[0][0], replies[0][1]["ok"], replies[0][1]["done"]), (200, False, True))
            self.assertNotIn("secret", json.dumps(replies[0][1]))
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"]), (False, None))

    def test_refused_motion_spends_nothing(self):
        with Running() as server:
            status, reply = server.step({"type": "move_eef", "targets": {"left_x": -.95}})
            self.assertEqual((status, reply["ok"], reply["executed_ticks"], reply["tick"]), (200, False, 0, 0))
            self.assertIn("unreachable", reply["message"])
            self.assertTrue(server.step({"type": "wait", "ticks": 4})[1]["ok"])

    def test_same_id_runs_once(self):
        with Running() as server:
            first = server.step({"type": "wait", "ticks": 8}, "same")[1]
            self.assertEqual(server.step({"type": "wait", "ticks": 8}, "same")[1], first)
            status, reply = server.step({"type": "wait", "ticks": 9}, "same")
            self.assertEqual((status, reply["error"]), (409, "id_reused"))
            self.assertEqual(server.step(None)[1]["tick"], 8)
            for index in range(20):
                server.step({"type": "wait", "ticks": 1}, f"later{index}")
            self.assertEqual(server.step({"type": "wait", "ticks": 8}, "same")[1]["error"], "expired")
            self.assertEqual(server.step(None)[1]["tick"], 28)

    def test_parallel_actions_run_one_at_a_time(self):
        rows = [row(.1)] * 400
        with Running("--physics-ticks", "4000000", "--allow-joints", config={"tick_s": .001}) as server:
            replies = []
            slow = threading.Thread(target=lambda: replies.append(
                server.step({"type": "joints", "rows": rows}, "slow")))
            slow.start()
            wait_until(lambda: server.port.executed_ticks > 0, what="the slow action to start")
            self.assertEqual(server.step({"type": "wait", "ticks": 4}, "other")[1]["error"], "busy")
            self.assertEqual(server.step({"type": "joints", "rows": rows}, "slow")[1]["error"], "in_progress")
            slow.join(60)
            self.assertEqual(replies[0][1]["executed_ticks"], 1600)
            self.assertEqual(server.step(None)[1]["tick"], 1600)

    def test_a_server_belongs_to_the_first_agent(self):
        with Running() as server:
            def other(method="POST", path="/v1/step", body=None, **kwargs):
                return server.http(method, path, body, source="127.0.0.2", **kwargs)

            wait = {"request_id": "other", "action": {"type": "wait", "ticks": 4}}
            self.assertEqual(other(body=wait, token="wrong" * 8)[0], 401)
            self.assertEqual(server.step(None)[0], 200)
            for status, reply in (other(body=wait), other("GET", "/v1/spec")):
                self.assertEqual((status, reply["error"]), (409, "taken"))
            self.assertEqual(other("GET", "/healthz", token=None)[0], 200)
            self.assertEqual(server.step({"type": "wait", "ticks": 4})[1]["tick"], 4)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["ticks"]), (True, 4))

    def test_bad_requests_are_rejected_without_moving(self):
        wait = {"type": "wait", "ticks": 4}
        bad = [
            {}, {"request_id": "a"}, {"request_id": "a", "action": wait, "x": 1}, {"request_id": "", "action": wait},
            {"request_id": "a b", "action": wait}, {"request_id": "a\n", "action": wait}, {"request_id": 1, "action": wait},
            {"request_id": "a", "action": []}, {"request_id": "a", "action": {"type": "reset"}},
            {"request_id": "a", "action": {"type": ["wait"], "ticks": 1}},
            *({"request_id": "a", "action": {"type": "wait", "ticks": t}} for t in (0, -1, 1201, 1.0, True, "4", None)),
            {"request_id": "a", "action": {**wait, "seed": 1}},
            *({"request_id": "a", "action": {"type": "move_eef", "targets": t}}
              for t in ({}, [], None, {"left_q": 1}, {"left_x": "1"}, {"left_x": True}, {"left_x": 99}, {"left_x": 10 ** 400})),
            {"request_id": "a", "action": {"type": "joints", "rows": [row()]}},
        ]
        with Running() as server:
            for body in bad:
                with self.subTest(body=str(body)[:80]):
                    self.assertEqual(server.http("POST", "/v1/step", body)[0], 400)
            raws = [b"", b"x", b"[]", b"\xff", b'{"request_id":"a","request_id":"b","action":null}',
                    b'{"request_id":"a","action":{"type":"move_eef","targets":{"left_x":NaN}}}', b"[" * 50000]
            for raw in raws:
                with self.subTest(raw=raw[:40]):
                    self.assertEqual(server.http("POST", "/v1/step", raw=raw)[0], 400)
            self.assertEqual(server.http("POST", "/v1/step", raw=b"{}", headers={"Transfer-Encoding": "chunked"})[0], 400)
            self.assertEqual(server.http("POST", "/v1/step", raw=b"", headers={"Content-Length": str(protocol.MAX_BODY + 1)})[0], 400)
            self.assertEqual(server.step(None)[1]["tick"], 0)
            rejected = [event for event in server.events() if event["event"] == "rejected"]
        self.assertEqual(len(rejected), len(bad) + len(raws) + 2)
        self.assertEqual({(event["status"], event["error"]) for event in rejected}, {(400, "bad_request")})

    def test_every_refusal_is_journalled_and_only_accepted_actions_are_requested(self):
        with Running() as server:
            self.assertEqual(server.http("POST", "/v1/step", {"request_id": "a", "action": None}, token="wrong" * 8)[0], 401)
            self.assertEqual(server.http("POST", "/v1/step", {"request_id": "a", "action": {"type": "wait"}})[0], 400)
            self.assertEqual(server.step({"type": "wait", "ticks": 4}, "same")[0], 200)
            self.assertEqual(server.step({"type": "wait", "ticks": 5}, "same")[0], 409)
            self.assertEqual(server.http("POST", "/v1/step", {"request_id": "b", "action": None}, source="127.0.0.2")[0], 409)
            events = server.events()
        self.assertEqual([event["request_id"] for event in events if event["event"] == "requested"], ["same"])
        self.assertEqual([(event["status"], event["error"], event["source"]) for event in events if event["event"] == "rejected"],
                         [(400, "bad_request", "127.0.0.1"), (409, "id_reused", "127.0.0.1"), (409, "taken", "127.0.0.2")])

    def test_joint_rows_are_checked(self):
        with Running("--allow-joints") as server:
            for rows in ([], [row()[:13]], [row() + [0.]], [row(left_gripper=1.1)], [row(left1=9.)], [["a"] * 14], "x"):
                self.assertEqual(server.step({"type": "joints", "rows": rows})[0], 400)
            self.assertEqual(server.step({"type": "joints", "rows": [row(.1)] * 3})[1]["executed_ticks"], 12)

    def test_token_and_paths(self):
        with Running() as server:
            for token in (None, "wrong", TOKEN + "x"):
                self.assertEqual(server.http("GET", "/v1/spec", token=token)[0], 401)
                self.assertEqual(server.http("POST", "/v1/step", {"request_id": "a", "action": None}, token=token)[0], 401)
            self.assertEqual(server.http("GET", "/healthz", token=None), (200, {"ready": True}))
            for path in ("/", "/v1/score", "/runs/outcome.json"):
                self.assertEqual(server.http("GET", path)[0], 404)

    def test_replies_do_not_reveal_score_or_layout(self):
        with Running() as server:
            texts = [json.dumps(server.http("GET", "/v1/spec")[1]), json.dumps(server.step(None)[1]),
                     json.dumps(server.step({"type": "move_eef", "targets": {"left_x": .5, "left_gripper": 0}})[1]),
                     json.dumps(server.step({"type": "wait", "ticks": 1})[1])]
        for text in texts:
            for word in ("fake-hidden-instance", "CP01", "score\":", "success", "termination", "evidence", "seed", "completed"):
                self.assertNotIn(word, text)

    def test_output_directory_is_single_use(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "old").touch()
            with mock.patch.dict(os.environ, M2A_TOKEN=TOKEN), self.assertRaises(SystemExit):
                app.serve(app.parse(["--backend", "fake", "--output", folder, "--port", "0"]))


class ListAdapter:
    """A plain in-process adapter: what the official loop does without any server."""
    requires_rgb = False

    def __init__(self, rows):
        self.rows, self.i = [action_from_row(r) for r in rows], 0

    def reset(self, seed):
        pass

    def act(self, observation):
        if self.i == len(self.rows):
            raise PolicyStop("done", "end")
        self.i += 1
        return self.rows[self.i - 1]

    def peek_next_action(self):
        return self.rows[self.i] if self.i < len(self.rows) else None

    def close(self):
        pass


class ParityTest(unittest.TestCase):
    """Same joint rows, with and without the server: same evidence, score and ticks."""

    def compare(self, rows):
        with tempfile.TemporaryDirectory() as folder:
            spec, task, ctx = fake.create({}).prepare(Path(folder))
            run_episode(spec, task, ctx, ListAdapter(rows), consumer_kind=ConsumerKind.MODEL, limits=EpisodeLimits(1200, 600))
            direct = {n: json.loads((Path(folder) / n).read_text()) for n in
                      ("evidence.json", "score.json", "action-execution.json")}
        with Running("--allow-joints") as server:
            server.step({"type": "joints", "rows": rows})
            server.finish()
            served = {n: json.loads((server.output / "episode" / n).read_text()) for n in direct}
        self.assertEqual(direct, served)
        return served["score.json"]["value"]

    def test_parity(self):
        ramp = [row(min(.5, .5 * i / 60), 1. if i < 65 else 0.) for i in range(1, 80)]
        self.assertEqual(self.compare(ramp), 100.)
        self.assertTrue(0 < self.compare(ramp[:30]) < 15)
        self.assertEqual(self.compare([row(.3, .7, .2)] * 400) > 0, True)


class CliTest(unittest.TestCase):
    def test_command_line(self):
        with Running() as server, tempfile.TemporaryDirectory() as folder:
            env = {**os.environ, "M2A_URL": "http://{}:{}".format(*server.address), "M2A_TOKEN": TOKEN, "M2A_DIR": folder,
                   "http_proxy": "http://127.0.0.1:9"}

            def m2a(*args):
                done = subprocess.run([sys.executable, "-I", str(ROOT / "m2a_client"), *args],
                                      env=env, capture_output=True, text=True, timeout=60)
                return done.returncode, json.loads(done.stdout), done.stdout

            self.assertEqual(m2a("spec")[1]["actions"]["wait"]["format"]["type"], "wait")
            code, reply, text = m2a("observe")
            self.assertEqual(code, 0)
            for path in reply["observation"]["images"].values():
                self.assertEqual(Path(path).read_bytes()[:2], b"\xff\xd8")
            self.assertLess(len(text), 2000)
            self.assertEqual(m2a("wait", "8")[1]["tick"], 8)
            self.assertEqual(m2a("move_eef", '{"left_x": -0.95}')[0], 1)
            self.assertEqual(m2a("move_eef", '{"nope": 1}')[0], 2)
            self.assertEqual(m2a("wait", "x")[0], 2)
            code, reply, _ = m2a("move_eef", '{"left_x": 0.5, "left_gripper": 0}')
            self.assertEqual((code, reply["done"]), (1, True))
            env["M2A_TOKEN"] = "wrong"
            self.assertEqual(m2a("observe")[0], 2)


class ExitTest(unittest.TestCase):
    """The server as its own process. Closing the simulator ends the process, as Isaac may."""

    def command(self, output, config):
        path = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
        env = {**os.environ, "M2A_TOKEN": TOKEN, "PYTHONPATH": path}
        return [sys.executable, "-m", "m2a_server", "--backend", "fake", "--port", "0", "--output", str(output),
                "--backend-config", json.dumps({"kit_like": True, **config})], env

    def start(self, folder, **config):
        self.output = Path(folder) / "runs"
        command, env = self.command(self.output, config)
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(process.stderr.close)
        self.addCleanup(process.kill)
        self.address = ("127.0.0.1", json.loads(process.stdout.readline())["port"])
        return process

    def request(self, method, path, body=None):
        return http_call(self.address, method, path, body)

    def outcome(self):
        self.assertTrue((self.output / "finalized").exists())
        return json.loads((self.output / "outcome.json").read_text())

    def ready(self):
        wait_until(lambda: self.request("GET", "/healthz")[0] == 200, what="the server process to be ready")

    def test_sigterm_stops_and_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            process = self.start(folder)
            self.ready()
            process.terminate()
            self.assertEqual(process.wait(20), 0)
            outcome = self.outcome()
            self.assertEqual((outcome["valid"], outcome["stop_detail"]), (True, "finalize"))

    def test_crash_is_written_down_before_the_process_ends(self):
        with tempfile.TemporaryDirectory() as folder:
            process = self.start(folder, fail_at_tick=20)
            self.ready()
            self.request("POST", "/v1/step", {"request_id": "a", "action": {"type": "wait", "ticks": 100}})
            (self.output / "finalize.request").touch()
            self.assertEqual(process.wait(20), 1)
            self.assertEqual((self.outcome()["valid"], self.outcome()["score"]), (False, None))

    def test_simulator_that_does_not_start_ends_by_itself(self):
        with tempfile.TemporaryDirectory() as folder:
            process = self.start(folder, fail_prepare=True)
            self.assertEqual(process.wait(20), 1)
            self.assertFalse(self.outcome()["valid"])

    def test_result_that_cannot_be_written_ends_the_process(self):
        """Exit code 99 would mean the interpreter's shutdown closed the simulator; under Isaac that hangs."""
        with tempfile.TemporaryDirectory() as folder:
            process = self.start(folder)
            self.ready()
            (self.output / "outcome.json").mkdir()
            (self.output / "finalize.request").touch()
            self.assertEqual(process.wait(20), 3)
            self.assertIn("cannot write the result", process.stderr.read())
            self.assertTrue((self.output / "outcome.json").is_dir())
            self.assertFalse((self.output / "finalized").exists())

    def test_refusal_to_start_prints_its_message_and_exits_with_1(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "runs"
            output.mkdir()
            (output / "old").touch()
            command, env = self.command(output, {})
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual((done.returncode, done.stderr.strip()), (1, "--output must be empty: one server, one episode"))

    def test_crash_before_listening_prints_its_traceback_and_exits_with_2(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "file").touch()
            command, env = self.command(Path(folder) / "file" / "runs", {})
            done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 2)
        self.assertIn("Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
