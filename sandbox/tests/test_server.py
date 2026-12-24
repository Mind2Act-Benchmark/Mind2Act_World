"""CPU tests: the real run_episode with a fake simulator behind the device HTTP server."""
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
            status, reply = server.trajectory({
                "arm": "left",
                "positions": [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]] * 60,
                "gripper": 0.0,
            })
            self.assertEqual(status, 200)
            self.assertTrue(server.port.ended)
            self.assertEqual(len(reply["left_arm"]), 6)
            status2, ended = server.trajectory({"arm": "left", "gripper": [0.0] * 15})
            self.assertEqual((status2, ended["error"], ended["done"]), (409, "ended", True))
            self.assertEqual(server.state()[0], 200)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 100.0, "completed"))
        self.assertIs(outcome["padded_idle_step"], False)
        self.assertEqual(server.code, 0)

    def test_state_and_cameras_are_free_and_return_png_and_poses(self):
        with Running() as server:
            s1, st1 = server.state()
            s2, st2 = server.state()
            self.assertEqual((s1, s2), (200, 200))
            self.assertEqual(st1, st2)
            self.assertEqual(len(st1["left_arm"]), 6)
            self.assertEqual(len(st1["left_base_pose"]), 7)
            self.assertEqual(len(st1["left_ee_pose"]), 7)
            for name in ("head", "left_wrist", "right_wrist"):
                code, raw = server.camera(name)
                self.assertEqual(code, 200)
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertEqual(server.port.executed_ticks, 0)

    def test_rgbd_and_reset_return_404(self):
        with Running() as server:
            for method, path in (
                ("GET", "/camera/head/rgbd"),
                ("GET", "/camera/left_wrist/rgbd"),
                ("POST", "/environment/reset"),
                ("POST", "/robot/command"),
                ("GET", "/"),
                ("GET", "/v1/score"),
                ("GET", "/runs/outcome.json"),
            ):
                self.assertEqual(server.http(method, path)[0], 404, f"{method} {path}")

    def test_trajectory_executes_exact_rows_and_holds_other_actuators(self):
        with Running() as server:
            status, reply = server.trajectory({"arm": "left", "gripper": [0.25] * 15})
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 60)
            self.assertAlmostEqual(reply["left_gripper_command"], 0.25)
            status, reply2 = server.trajectory({
                "arm": "right",
                "positions": [[0.1, 0.0, 0.0, 0.0, 0.0, 0.0]] * 30,
            })
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 180)
            self.assertAlmostEqual(reply2["left_gripper_command"], 0.25)

    def test_trajectory_supports_constant_and_per_row_grippers(self):
        with Running() as server:
            status, reply = server.trajectory({
                "arm": "left",
                "positions": [[0.02 * i, 0.0, 0.0, 0.0, 0.0, 0.0] for i in range(1, 6)],
                "gripper": [0.9, 0.8, 0.7, 0.6, 0.5],
            })
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 20)
            self.assertAlmostEqual(reply["left_gripper_command"], 0.5)
            status, reply2 = server.trajectory({
                "arm": "both",
                "positions": [[0.0] * 12, [0.0] * 12],
                "gripper": [0.4, 0.6],
            })
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 28)
            self.assertAlmostEqual(reply2["left_gripper_command"], 0.4)
            self.assertAlmostEqual(reply2["right_gripper_command"], 0.6)
            status, reply3 = server.trajectory({
                "arm": "both",
                "gripper": [[0.3, 0.7], [0.2, 0.8]],
            })
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 36)
            self.assertAlmostEqual(reply3["left_gripper_command"], 0.2)
            self.assertAlmostEqual(reply3["right_gripper_command"], 0.8)

    def test_budget_exhaustion_scores_the_final_state(self):
        with Running("--physics-ticks", "10") as server:
            status, _ = server.trajectory({"arm": "left", "gripper": [1.0] * 30})
            self.assertEqual(status, 200)
            self.assertEqual(server.port.executed_ticks, 10)
            self.assertTrue(server.port.ended)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["termination"], outcome["score"]), (True, "physics_budget", 0.0))

    def test_finalize_scores_an_unfinished_episode(self):
        with Running() as server:
            server.trajectory({"arm": "left", "positions": [[0.25, 0.0, 0.0, 0.0, 0.0, 0.0]] * 30})
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["termination"], outcome["stop_detail"]),
                         (True, "policy_stop", "finalize"))
        self.assertTrue(0 < outcome["score"] < 15, outcome["score"])

    def test_finalize_interrupts_a_running_action(self):
        with Running("--physics-ticks", "4000000", "--allow-joints", config={"tick_s": 0.001}) as server:
            slow = threading.Thread(target=lambda: server.joints([row(0.1)] * 4096))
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
                         (True, 4, 0.0, True))

    def test_stopped_before_any_action_holds_one_row_then_scores(self):
        with Running() as server:
            self.assertEqual(server.state()[0], 200)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["ticks"], outcome["score"], outcome["stop_detail"],
                          outcome["padded_idle_step"]), (True, 4, 0.0, "finalize", True))

    def test_idle_and_wall_limits_stop_and_score(self):
        for option, detail in (("--idle-s", "idle_limit"), ("--wall-s", "wall_limit")):
            with Running(option, "0.5") as server:
                server.state()
                wait_until((server.output / "finalized").exists, what=detail)
                self.assertEqual(server.trajectory({"arm": "left", "gripper": [1.0] * 3})[0], 409)
                outcome = server.finish()
            self.assertEqual((outcome["valid"], outcome["stop_detail"]), (True, detail))

    def test_irreversible_failure_ends_with_zero(self):
        with Running() as server:
            server.trajectory({"arm": "right", "positions": [[2.5, 0.0, 0.0, 0.0, 0.0, 0.0]] * 90})
            self.assertTrue(server.port.ended)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 0.0, "task_failure"))

    def test_simulator_crash_is_invalid_not_zero_and_leaks_nothing(self):
        with Running(config={"fail_at_tick": 5}) as server:
            status, reply = server.trajectory({"arm": "left", "gripper": [1.0] * 15})
            self.assertEqual(status, 200)
            self.assertNotIn("secret", json.dumps(reply))
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"]), (False, None))
        self.assertEqual(server.code, 1)

    def test_parallel_actions_run_one_at_a_time(self):
        rows = [row(0.1)] * 400
        with Running("--physics-ticks", "4000000", "--allow-joints", config={"tick_s": 0.001}) as server:
            replies = []
            slow = threading.Thread(target=lambda: replies.append(server.joints(rows)))
            slow.start()
            wait_until(lambda: server.port.executed_ticks > 0, what="the slow action to start")
            status, busy = server.trajectory({"arm": "left", "gripper": [1.0] * 3})
            self.assertEqual((status, busy["error"]), (409, "busy"))
            slow.join(60)
            self.assertEqual(replies[0][0], 200)
            self.assertEqual(server.port.executed_ticks, 1600)

    def test_a_server_belongs_to_the_first_agent(self):
        with Running() as server:
            def other(method="GET", path="/robot/state", body=None, **kwargs):
                return server.http(method, path, body, source="127.0.0.2", **kwargs)

            self.assertEqual(other(token="wrong" * 8)[0], 401)
            self.assertEqual(server.state()[0], 200)
            for status, reply in (
                other("GET", "/robot/state"),
                other("GET", "/camera/head"),
                other("POST", "/robot/trajectory", {"arm": "left", "gripper": [1.0] * 3}),
            ):
                self.assertEqual((status, reply["error"]), (409, "taken"))
            self.assertEqual(other("GET", "/healthz", token=None)[0], 200)
            self.assertEqual(server.trajectory({"arm": "left", "gripper": [1.0] * 3})[0], 200)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["ticks"]), (True, 12))

    def test_bad_requests_are_rejected_without_moving(self):
        bad_trajs = [
            {},
            {"arm": "left"},
            {"arm": "center", "gripper": [0.5]},
            {"arm": "left", "gripper": 0.5},
            {"arm": "both", "gripper": [0.5, 0.5]},
            {"arm": "left", "gripper": []},
            {"arm": "left", "gripper": [1.5]},
            {"arm": "left", "positions": []},
            {"arm": "left", "positions": [[0.0] * 6] * 301},
            {"arm": "left", "positions": [[0.0] * 5]},
            {"arm": "left", "positions": [[9.0, 0.0, 0.0, 0.0, 0.0, 0.0]]},
            {"arm": "left", "positions": [[0.0] * 6, [0.0] * 6], "gripper": [0.5]},
            {"arm": "both", "positions": [[0.0] * 6]},
            {"arm": "both", "positions": [[0.0] * 12], "gripper": 0.5},
            {"arm": "both", "gripper": [[0.5]]},
            {"arm": "left", "gripper": [0.5], "extra": 1},
        ]
        with Running() as server:
            for body in bad_trajs:
                with self.subTest(body=str(body)[:80]):
                    self.assertEqual(server.trajectory(body)[0], 400)
            self.assertEqual(server.joints([row()])[0], 400)
            raws = [
                b"", b"x", b"[]", b"\xff",
                b'{"arm":"left","arm":"right","gripper":[0.5]}',
                b'{"arm":"left","gripper":[NaN]}',
                b"[" * 50000,
            ]
            for raw in raws:
                with self.subTest(raw=raw[:40]):
                    self.assertEqual(server.http("POST", "/robot/trajectory", raw=raw)[0], 400)
            self.assertEqual(server.http("POST", "/robot/trajectory", raw=b"{}", headers={"Transfer-Encoding": "chunked"})[0], 400)
            self.assertEqual(server.http("POST", "/robot/trajectory", raw=b"", headers={"Content-Length": str(protocol.MAX_BODY + 1)})[0], 400)
            self.assertEqual(server.port.executed_ticks, 0)
            rejected = [event for event in server.events() if event["event"] == "rejected"]
        self.assertEqual(len(rejected), len(bad_trajs) + 1 + len(raws) + 2)
        self.assertEqual({(event["status"], event["error"]) for event in rejected}, {(400, "bad_request")})

    def test_joint_rows_are_checked(self):
        with Running("--allow-joints") as server:
            for rows in ([], [row()[:13]], [row() + [0.0]], [row(left_gripper=1.1)], [row(left1=9.0)], [["a"] * 14], "x"):
                self.assertEqual(server.joints(rows)[0], 400)
            self.assertEqual(server.joints([row(0.1)] * 3)[0], 200)
            self.assertEqual(server.port.executed_ticks, 12)

    def test_token_and_paths(self):
        with Running() as server:
            for token in (None, "wrong", TOKEN + "x"):
                self.assertEqual(server.http("GET", "/robot/state", token=token)[0], 401)
                self.assertEqual(server.http("GET", "/camera/head", token=token)[0], 401)
                self.assertEqual(
                    server.http("POST", "/robot/trajectory", {"arm": "left", "gripper": [1.0] * 3}, token=token)[0],
                    401,
                )
            self.assertEqual(server.http("GET", "/healthz", token=None), (200, {"ready": True}))

    def test_replies_do_not_reveal_score_or_layout(self):
        with Running() as server:
            texts = [
                json.dumps(server.http("GET", "/spec")[1]),
                json.dumps(server.state()[1]),
                json.dumps(server.trajectory({
                    "arm": "left",
                    "positions": [[0.5, 0, 0, 0, 0, 0]] * 60,
                    "gripper": 0.0,
                })[1]),
            ]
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
            server.joints(rows)
            server.finish()
            served = {n: json.loads((server.output / "episode" / n).read_text()) for n in direct}
        self.assertEqual(direct, served)
        return served["score.json"]["value"]

    def test_parity(self):
        ramp = [row(min(0.5, 0.5 * i / 60), 1.0 if i < 65 else 0.0) for i in range(1, 80)]
        self.assertEqual(self.compare(ramp), 100.0)
        self.assertTrue(0 < self.compare(ramp[:30]) < 15)
        self.assertEqual(self.compare([row(0.3, 0.7, 0.2)] * 400) > 0, True)


class DeviceSdkTest(unittest.TestCase):
    """Exercise the real m2a_server/devices/device_sdk.py module against the server."""

    def test_device_sdk_end_to_end(self):
        with Running() as server, tempfile.TemporaryDirectory() as folder:
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT / "m2a_server" / "devices"),
                "ROBOT_DEVICE_URL": "http://{}:{}".format(*server.address),
                "M2A_TOKEN": TOKEN,
                "http_proxy": "http://127.0.0.1:9",
            }
            script = (
                "from pathlib import Path\n"
                "from device_sdk import Arm, Camera, DualArm, get_spec\n"
                "spec = get_spec()\n"
                "assert spec['protocol_version'] == 'm2a-device/1.0' and spec['physics_hz'] == 120\n"
                f"out = Path({folder!r})\n"
                "for cam in ('head', 'left_wrist', 'right_wrist'):\n"
                "    p = Path(Camera(cam).capture(out / f'{cam}.png'))\n"
                "    assert p.read_bytes()[:8] == b'\\x89PNG\\r\\n\\x1a\\n'\n"
                "left = Arm('left')\n"
                "st = left.get_state()\n"
                "assert len(st['left_arm']) == 6 and len(st['left_ee_pose']) == 7\n"
                "DualArm().set_gripper_positions(0.0, 1.0, duration=0.2)\n"
                "left.set_joint_positions([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], duration=2.0)\n"
            )
            done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 100.0, "completed"))

    def test_device_sdk_cli_end_to_end(self):
        with Running() as server, tempfile.TemporaryDirectory() as folder:
            env = {
                **os.environ,
                "PYTHONPATH": str(ROOT / "m2a_server" / "devices"),
                "ROBOT_DEVICE_URL": "http://{}:{}".format(*server.address),
                "M2A_TOKEN": TOKEN,
                "http_proxy": "http://127.0.0.1:9",
            }
            out = Path(folder)

            def run_cli(*args):
                done = subprocess.run([sys.executable, "-m", "device_sdk", *args], env=env,
                                      capture_output=True, text=True, timeout=60)
                self.assertEqual(done.returncode, 0, done.stderr)
                return json.loads(done.stdout)

            self.assertTrue(run_cli("health")["ready"])
            spec = run_cli("spec")
            self.assertEqual((spec["protocol_version"], spec["control_hz"]), ("m2a-device/1.0", 30))
            st = run_cli("state")
            self.assertEqual(len(st["left_arm"]), 6)
            cam_png = out / "head.png"
            run_cli("camera", "head", str(cam_png))
            self.assertTrue(cam_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            run_cli("command", "--arm", "left", "--gripper", "0.0", "--duration", "0.2")
            traj_file = out / "traj.json"
            traj_file.write_text(json.dumps([[0.5, 0.0, 0.0, 0.0, 0.0, 0.0]] * 30))
            run_cli("trajectory", "--arm", "left", "--file", str(traj_file))
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 100.0, "completed"))

    def test_spec_requires_auth_and_spends_no_ticks(self):
        with Running() as server:
            self.assertEqual(server.http("GET", "/spec", token="")[0], 401)
            code, spec = server.http("GET", "/spec")
            self.assertEqual(code, 200)
            self.assertEqual(spec["protocol_version"], "m2a-device/1.0")
            self.assertEqual((spec["physics_hz"], spec["control_hz"]), (120, 30))
            self.assertEqual(spec["cameras"], ["head", "left_wrist", "right_wrist"])
            self.assertEqual(spec["camera_resolution"], [640, 480])
            self.assertEqual(spec["world"]["quaternion_order"], "wxyz")
            self.assertEqual(spec["world"]["up"], "+z")
            cal = spec["camera_calibration"]
            self.assertEqual(set(cal), {"head", "left_wrist", "right_wrist"})
            self.assertEqual(cal["head"]["mount"], {"type": "static"})
            for name in ("head", "left_wrist", "right_wrist"):
                entry = cal[name]
                self.assertEqual(entry["resolution"], [640, 480])
                k = entry["intrinsic_cv"]
                ext = entry["extrinsic_cv"]
                c2w = entry["cam2world_gl"]
                self.assertEqual((len(k), len(k[0])), (3, 3))
                self.assertEqual((len(ext), len(ext[0])), (3, 4))
                self.assertEqual((len(c2w), len(c2w[0])), (4, 4))
                self.assertGreater(k[0][0], 0.0)
                self.assertGreater(k[1][1], 0.0)
                prod = protocol.matmul4([*ext, [0.0, 0.0, 0.0, 1.0]], protocol.cam2world_gl_to_cv(c2w))
                for r in range(4):
                    for c in range(4):
                        self.assertAlmostEqual(prod[r][c], 1.0 if r == c else 0.0, places=9)
            _, st = server.state()
            for name, arm in (("left_wrist", "left"), ("right_wrist", "right")):
                mount = cal[name]["mount"]
                self.assertEqual((mount["type"], mount["arm"], mount["parent_link"]), ("link", arm, "link6"))
                expected_cv = protocol.matmul4(protocol.pose7_to_matrix(st[arm + "_ee_pose"]), mount["link_T_cam_cv"])
                actual_cv = protocol.cam2world_gl_to_cv(cal[name]["cam2world_gl"])
                for r in range(4):
                    for c in range(4):
                        self.assertAlmostEqual(expected_cv[r][c], actual_cv[r][c], places=9)
            self.assertEqual(server.port.executed_ticks, 0)
            self.assertEqual(server.http("GET", "/camera/head/rgbd")[0], 404)
            server.trajectory({"arm": "left", "positions": [[0.25, 0.0, 0.0, 0.0, 0.0, 0.0]] * 30})
            code2, spec2 = server.http("GET", "/spec")
            self.assertEqual(code2, 200)
            cal2 = spec2["camera_calibration"]
            self.assertEqual(cal2["head"]["extrinsic_cv"], cal["head"]["extrinsic_cv"])
            self.assertEqual(cal2["left_wrist"]["mount"]["link_T_cam_cv"], cal["left_wrist"]["mount"]["link_T_cam_cv"])
            self.assertNotEqual(cal2["left_wrist"]["extrinsic_cv"], cal["left_wrist"]["extrinsic_cv"])
            outcome = server.finish()
        self.assertTrue(outcome["valid"])

    def test_devices_endpoints_serve_lightweight_bundle_without_meshes(self):
        import hashlib
        import io
        import tarfile

        with Running() as server, tempfile.TemporaryDirectory() as folder:
            self.assertEqual(server.http("GET", "/devices.tar.gz", token="")[0], 401)
            for removed in ("/devices", "/devices/device_sdk.py", "/devices/../README.md", "/devices/robot-model/meshes/camera.glb"):
                self.assertEqual(server.http("GET", removed)[0], 404, removed)
            code, spec = server.http("GET", "/spec")
            self.assertEqual(code, 200)
            self.assertEqual(spec["instruction"], fake.INSTRUCTION)
            manifest = spec["devices"]
            self.assertEqual(manifest["archive"], "/devices.tar.gz")
            listed = [row["path"] for row in manifest["files"]]
            self.assertEqual(listed, list(protocol.DEVICE_FILES))
            for row in manifest["files"]:
                self.assertNotIn("meshes/", row["path"])
                expected = (ROOT / "m2a_server" / "devices" / row["path"]).read_bytes()
                self.assertEqual(len(expected), row["bytes"])
                self.assertEqual(hashlib.sha256(expected).hexdigest(), row["sha256"])
            acode, archive_raw = server.http("GET", "/devices.tar.gz")
            self.assertEqual(acode, 200)
            self.assertLess(len(archive_raw), 32 * 1024)
            self.assertEqual(len(archive_raw), manifest["archive_bytes"])
            self.assertEqual(hashlib.sha256(archive_raw).hexdigest(), manifest["archive_sha256"])
            self.assertEqual(server.port.executed_ticks, 0)
            extracted = Path(folder) / "fetched_devices"
            extracted.mkdir()
            with tarfile.open(fileobj=io.BytesIO(archive_raw), mode="r:gz") as tar:
                self.assertEqual(tar.getnames(), list(protocol.DEVICE_FILES))
                tar.extractall(extracted)
            for rel in protocol.DEVICE_FILES:
                self.assertEqual((extracted / rel).read_bytes(), (ROOT / "m2a_server" / "devices" / rel).read_bytes())
            env = {
                **os.environ,
                "PYTHONPATH": str(extracted),
                "ROBOT_DEVICE_URL": "http://{}:{}".format(*server.address),
                "M2A_TOKEN": TOKEN,
                "http_proxy": "http://127.0.0.1:9",
            }
            script = (
                "from device_sdk import Arm, get_spec\n"
                "spec = get_spec()\n"
                "assert spec['devices']['archive'] == '/devices.tar.gz'\n"
                "assert isinstance(spec['instruction'], str) and len(spec['instruction']) > 0\n"
                "left = Arm('left')\n"
                "st = left.get_state()\n"
                "try:\n"
                "    import scipy\n"
                "except ImportError:\n"
                "    scipy = None\n"
                "if scipy is not None:\n"
                "    kin = left.kinematics()\n"
                "    pose = kin.fk([0.0] * 6)\n"
                "    res = kin.ik(pose, [0.0] * 6)\n"
                "    assert res['ok'] and res['position_error_m'] < 1e-6\n"
                "left.set_joint_positions([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], duration=2.0)\n"
                "left.set_gripper_pos(0.0, duration=0.2)\n"
            )
            done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            outcome = server.finish()
        self.assertEqual((outcome["valid"], outcome["score"], outcome["termination"]), (True, 100.0, "completed"))


class ExitTest(unittest.TestCase):
    """The server as its own process. Closing the simulator ends the process, as Isaac may."""

    def command(self, output, config):
        path = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
        env = {**os.environ, "M2A_TOKEN": TOKEN, "PYTHONPATH": path}
        return [
            sys.executable, "-m", "m2a_server",
            "--backend", "fake",
            "--port", "0",
            "--output", str(output),
            "--backend-config", json.dumps({"kit_like": True, **config}),
        ], env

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
            self.request("POST", "/robot/trajectory", {"arm": "left", "gripper": [1.0] * 30})
            (self.output / "finalize.request").touch()
            self.assertEqual(process.wait(20), 1)
            self.assertEqual((self.outcome()["valid"], self.outcome()["score"]), (False, None))

    def test_simulator_that_does_not_start_ends_by_itself(self):
        with tempfile.TemporaryDirectory() as folder:
            process = self.start(folder, fail_prepare=True)
            self.assertEqual(process.wait(20), 1)
            self.assertFalse(self.outcome()["valid"])

    def test_result_that_cannot_be_written_ends_the_process(self):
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

    def test_resolve_instance_from_data_package(self):
        from m2a_server.app import resolve_instance

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            for split, iid in (("train", "TRN-CP01-easy-001"), ("validation", "VAL-CP01-easy-001")):
                spec = data / split / "CP01" / "specs" / f"{iid}.json"
                spec.parent.mkdir(parents=True)
                spec.write_text("{}")
            rows = [
                {"instance_id": "TRN-CP01-easy-001", "task": "CP01", "difficulty": "easy",
                 "split": "train", "spec": "train/CP01/specs/TRN-CP01-easy-001.json", "asset_root": "train/CP01"},
                {"instance_id": "VAL-CP01-easy-001", "task": "CP01", "difficulty": "easy",
                 "split": "validation", "spec": "validation/CP01/specs/VAL-CP01-easy-001.json",
                 "asset_root": "validation/CP01"},
            ]
            (data / "INSTANCE-MAP.json").write_text(json.dumps(rows))
            spec, root = resolve_instance(data, cell="CP01/easy")
            self.assertTrue(spec.endswith("VAL-CP01-easy-001.json"))
            self.assertTrue(root.endswith("validation/CP01"))
            spec, _ = resolve_instance(data, cell="CP01/easy/train")
            self.assertTrue(spec.endswith("TRN-CP01-easy-001.json"))
            spec, _ = resolve_instance(data, instance_id="TRN-CP01-easy-001")
            self.assertTrue(spec.endswith("TRN-CP01-easy-001.json"))
            with self.assertRaises(ValueError):
                resolve_instance(data, cell="CP99/hard")
            for diff in ("medium", "hard"):
                sp = data / "CP09" / "specs" / diff / "seed000.json"
                sp.parent.mkdir(parents=True)
                sp.write_text("{}")
            dup_rows = [
                {"instance_id": "seed000", "task_id": "CP09", "difficulty": "medium", "split": "train",
                 "spec": "CP09/specs/medium/seed000.json", "asset_root": "CP09"},
                {"instance_id": "seed000", "task_id": "CP09", "difficulty": "hard", "split": "train",
                 "spec": "CP09/specs/hard/seed000.json", "asset_root": "CP09"},
            ]
            (data / "INSTANCE-MAP.json").write_text(json.dumps(dup_rows))
            with self.assertRaisesRegex(ValueError, "ambiguous.*M2A_CELL"):
                resolve_instance(data, instance_id="seed000")
            with self.assertRaises(ValueError):
                resolve_instance(data)
            spec, _ = resolve_instance(data, instance_id="seed000", cell="CP09/hard")
            self.assertTrue(spec.endswith("CP09/specs/hard/seed000.json"))
            spec, _ = resolve_instance(data, instance_id="seed000", cell="CP09/medium/train")
            self.assertTrue(spec.endswith("CP09/specs/medium/seed000.json"))
            with self.assertRaises(ValueError):
                resolve_instance(data, instance_id="seed000", cell="CP09/easy")
            spec, _ = resolve_instance(data, instance_id="CP09_hard_seed000")
            self.assertTrue(spec.endswith("CP09/specs/hard/seed000.json"))
            spec, _ = resolve_instance(data, instance_id="CP09/specs/medium/seed000.json")
            self.assertTrue(spec.endswith("CP09/specs/medium/seed000.json"))
            spec, _ = resolve_instance(data, cell="CP09/medium")
            self.assertTrue(spec.endswith("CP09/specs/medium/seed000.json"))

    def test_resolve_instance_from_mini_world_scenes_json(self):
        from m2a_server.app import resolve_instance

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            iid = "M_easy_0afeff50be06b450"
            rows = []
            for mode in ("clean", "random"):
                spec_rel = f"specs/M1/easy/{mode}/{iid}.json"
                spec_path = data / spec_rel
                spec_path.parent.mkdir(parents=True)
                spec_path.write_text("{}")
                rows.append({
                    "task_id": "M1",
                    "difficulty": "easy",
                    "instance_id": iid,
                    "split": "mini",
                    "mode": mode,
                    "spec": spec_rel,
                    "asset_root": ".",
                    "variation_manifest": "variation-M1.json" if mode == "random" else None,
                })
            (data / "SCENES.json").write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, "ambiguous.*M2A_MODE"):
                resolve_instance(data, instance_id=iid)
            spec, root = resolve_instance(data, instance_id=iid, mode="random")
            self.assertTrue(spec.endswith(f"specs/M1/easy/random/{iid}.json"))
            self.assertEqual(root, str(data))
            spec, _ = resolve_instance(data, instance_id=iid, cell="M1/easy/clean")
            self.assertTrue(spec.endswith(f"specs/M1/easy/clean/{iid}.json"))
            spec, _ = resolve_instance(data, cell="M1/easy/mini/random")
            self.assertTrue(spec.endswith(f"specs/M1/easy/random/{iid}.json"))
            spec, _ = resolve_instance(data, instance_id=f"random_{iid}")
            self.assertTrue(spec.endswith(f"specs/M1/easy/random/{iid}.json"))
            spec, _ = resolve_instance(data, instance_id=f"clean_M1_easy_{iid}")
            self.assertTrue(spec.endswith(f"specs/M1/easy/clean/{iid}.json"))

    def test_formal_coding_agent_budget_metadata_is_written_to_result_and_outcome(self):
        import contextlib
        import io
        from mind2act_eval.budgets import task_policy_limits
        from mind2act_eval.contracts import InstanceSpec, Result
        from mind2act_eval.mini_summary import _validate_loaded_result
        from m2a_server import app as server_app
        from m2a_server.backends import fake

        probe_spec = InstanceSpec("PR1", "fake-mini-instance", "medium", "fake", "v1", "v1", "v1", seed=7)
        formal_limits, formal_source = task_policy_limits(probe_spec, "coding_agent")

        class FormalFakeBackend(fake.FakeBackend):
            physics_ticks = formal_limits["physics_ticks"]
            policy_kind = "coding_agent"
            budget_version = formal_source["budget_version"]
            policy_wall_s = formal_limits["wall_s"]
            budget_source = formal_source

            def prepare(self, output):
                _, task, ctx = super().prepare(output)
                return probe_spec, task, ctx

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"

            def finalize_immediately(_httpd, _port):
                (output / "finalize.request").write_text("stop\n")

            args = server_app.parse(["--backend", "fake", "--output", str(output), "--port", "0"])
            with (
                mock.patch.dict(os.environ, {"M2A_TOKEN": TOKEN}),
                mock.patch.object(
                    fake, "create", lambda _cfg: FormalFakeBackend(physics_ticks=formal_limits["physics_ticks"])
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = server_app.serve(args, on_listening=finalize_immediately)
            self.assertEqual(code, 0)
            outcome = json.loads((output / "outcome.json").read_text())
            self.assertEqual(outcome["policy_kind"], "coding_agent")
            self.assertEqual(outcome["budget_version"], "coding-agent-e2e-x4-v1")
            episode_dir = output / "episode"
            result_data = json.loads((episode_dir / "result.json").read_text())
            self.assertEqual(result_data["policy_kind"], "coding_agent")
            self.assertEqual(result_data["budget_version"], "coding-agent-e2e-x4-v1")
            self.assertEqual(result_data["budget_limits"]["wall_s"], 21600)
            self.assertTrue((episode_dir / "run-budget.json").is_file())
            self.assertTrue((episode_dir / "call-budget.json").is_file())
            loaded_spec = InstanceSpec.from_dict(json.loads((episode_dir / "spec.json").read_text()))
            loaded_result = Result(**result_data)
            _validate_loaded_result(episode_dir, loaded_spec, {"mode": "clean"}, loaded_result, strict_seal=False)

    def test_run_sh_resolves_cell_and_gracefully_finalizes_on_sigusr1(self):
        import signal
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            free_port = sock.getsockname()[1]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = root / "data"
            spec = data / "validation" / "CP01" / "specs" / "VAL-CP01-easy-001.json"
            spec.parent.mkdir(parents=True)
            spec.write_text("{}")
            (data / "INSTANCE-MAP.json").write_text(json.dumps([{
                "instance_id": "VAL-CP01-easy-001", "task": "CP01", "difficulty": "easy",
                "split": "validation", "spec": "validation/CP01/specs/VAL-CP01-easy-001.json",
                "asset_root": "validation/CP01",
            }]))
            runs = root / "runs"
            logs = root / "logs"
            path = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
            env = {
                **os.environ,
                "PYTHONPATH": path,
                "M2A_TOKEN": TOKEN,
                "M2A_DATA_DIR": str(data),
                "M2A_CELL": "CP01/easy",
                "M2A_OUTPUT": str(runs),
                "M2A_LOG_DIR": str(logs),
                "M2A_HOST": "127.0.0.1",
                "M2A_PORT": str(free_port),
                "M2A_BACKEND": "fake",
                "M2A_BIND_AGENT_IP": "0",
                "M2A_PYTHON": sys.executable,
            }
            proc = subprocess.Popen(
                ["bash", str(ROOT / "docker" / "sim" / "run.sh")],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.addCleanup(proc.kill)
            self.addCleanup(proc.stdout.close)
            self.addCleanup(proc.stderr.close)

            def is_ready():
                try:
                    return http_call(("127.0.0.1", free_port), "GET", "/healthz")[0] == 200
                except OSError:
                    return False

            wait_until(is_ready, what="run.sh simulator to become ready")
            self.assertTrue((logs / "server.pid").is_file())
            proc.send_signal(signal.SIGUSR1)
            self.assertEqual(proc.wait(20), 0, proc.stderr.read())
            self.assertTrue((runs / "finalized").is_file())
            outcome = json.loads((runs / "outcome.json").read_text())
            self.assertEqual((outcome["valid"], outcome["stop_detail"]), (True, "finalize"))

    def test_run_sh_bridges_m2a_cache_root_and_preserves_sigusr1_finalize(self):
        import signal
        import socket

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            free_port = sock.getsockname()[1]

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            data = root / "data"
            spec = data / "train" / "CP09" / "specs" / "hard" / "seed003.json"
            spec.parent.mkdir(parents=True)
            spec.write_text("{}")
            (data / "INSTANCE-MAP.json").write_text(json.dumps([
                {"instance_id": "seed003", "task": "CP09", "difficulty": "medium", "split": "train",
                 "spec": "train/CP09/specs/medium/seed003.json", "asset_root": "train/CP09"},
                {"instance_id": "seed003", "task": "CP09", "difficulty": "hard", "split": "train",
                 "spec": "train/CP09/specs/hard/seed003.json", "asset_root": "train/CP09"},
            ]))
            runs = root / "runs"
            logs = root / "logs"
            cache_root = root / "cache"
            cache_root.mkdir()
            path = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
            env = {
                **os.environ,
                "PYTHONPATH": path,
                "M2A_TOKEN": TOKEN,
                "M2A_DATA_DIR": str(data),
                "M2A_CELL": "CP09/hard",
                "M2A_INSTANCE_ID": "seed003",
                "M2A_CACHE_ROOT": str(cache_root),
                "M2A_OUTPUT": str(runs),
                "M2A_LOG_DIR": str(logs),
                "M2A_HOST": "127.0.0.1",
                "M2A_PORT": str(free_port),
                "M2A_BACKEND": "fake",
                "M2A_BIND_AGENT_IP": "0",
                "M2A_PYTHON": sys.executable,
            }
            proc = subprocess.Popen(
                ["bash", str(ROOT / "docker" / "sim" / "run.sh")],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            self.addCleanup(proc.kill)
            self.addCleanup(proc.stdout.close)
            self.addCleanup(proc.stderr.close)

            def is_ready():
                try:
                    return http_call(("127.0.0.1", free_port), "GET", "/healthz")[0] == 200
                except OSError:
                    return False

            wait_until(is_ready, what="run.sh simulator with M2A_CACHE_ROOT to become ready")
            locks = list((cache_root / "kit-cache").rglob("active.lock"))
            self.assertEqual(len(locks), 1)
            proc.send_signal(signal.SIGUSR1)
            self.assertEqual(proc.wait(20), 0, proc.stderr.read())
            self.assertTrue((runs / "finalized").is_file())
            outcome = json.loads((runs / "outcome.json").read_text())
            self.assertEqual((outcome["valid"], outcome["stop_detail"]), (True, "finalize"))


if __name__ == "__main__":
    unittest.main()
