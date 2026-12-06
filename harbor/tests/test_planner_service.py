"""CPU tests of the planner service: its config, its protocol and its lifetime, with cuRobo replaced.

The planning itself (cuRobo) is only exercised on the GPU machine, by harbor/tools/check_move_eef.sh.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import urllib.request

from support import ROOT, wait_until

from m2a_server import planner_service

MOUNTS = {"left": [-0.3, -0.45, 0.765, 1., 0., 0., 0.], "right": [0.3, -0.45, 0.765, 1., 0., 0., 0.]}
CONFIG = {"mounts": MOUNTS, "table_height_world": 0.768}
FAKE_ENGINE = """
import sys
from m2a_server import planner_service


class Engine:
    def __init__(self, robot_dir, mounts, table_height, dt):
        self.table_height = table_height

    def plan(self, arm, joints, target_pose):
        if target_pose[2] < 0:
            return None
        return {"status": "Success", "position": [list(joints), [self.table_height] * 6], "velocity": [[0.] * 6] * 2}


planner_service.Engine = Engine
planner_service.main(sys.argv[1:])
"""


class ConfigTest(unittest.TestCase):
    def test_public_config_is_checked(self):
        mounts, height = planner_service.check_public_config(CONFIG)
        self.assertEqual((mounts, height), (MOUNTS, 0.768))
        tilted = {**MOUNTS, "left": [-0.3, -0.45, 0.765, 1., 1., 0., 0.]}
        lower = {**MOUNTS, "left": [-0.3, -0.45, 0.7, 1., 0., 0., 0.]}
        for bad in ({}, {"mounts": MOUNTS}, {**CONFIG, "extra": 1}, {**CONFIG, "mounts": {"left": MOUNTS["left"]}},
                    {**CONFIG, "mounts": tilted}, {**CONFIG, "mounts": lower},
                    {**CONFIG, "table_height_world": True}, {**CONFIG, "table_height_world": float("nan")},
                    {**CONFIG, "table_height_world": "0.768"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                planner_service.check_public_config(bad)

    def test_robot_config_keeps_moving_links_and_adds_the_table(self):
        kinematics = {"base_link": "base_link", "ee_link": "link6", "collision_link_names": ["base_link", "link1", "link6"],
                      "cspace": {"joint_names": ["joint1"], "retract_config": [0.25], "unknown": 1}, "not_a_key": 1}
        robot, scene, cspace = planner_service.robot_config(kinematics, Path("/robot"), 0.003)
        kinematics_out = robot["robot_cfg"]["kinematics"]
        self.assertEqual(kinematics_out["collision_link_names"], ["link1", "link6"])
        self.assertEqual(kinematics_out["tool_frames"], ["link6"])
        self.assertEqual(kinematics_out["urdf_path"], "/robot/X5A.urdf")
        self.assertNotIn("not_a_key", kinematics_out)
        self.assertEqual(cspace, {"joint_names": ["joint1"], "default_joint_position": [0.25]})
        self.assertAlmostEqual(scene["cuboid"]["table"]["pose"][2], 0.003 - 0.025)
        self.assertEqual(kinematics["collision_link_names"], ["base_link", "link1", "link6"])


class ServiceTest(unittest.TestCase):
    """The service as its own process, as the server starts it, with a stand-in engine."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.robot = self.folder / "robot"
        self.robot.mkdir()
        for name in ("curobo_tmp.yml", "X5A.urdf"):
            (self.robot / name).write_text(name)
        (self.folder / "public.json").write_text(json.dumps(CONFIG))
        self.output = self.folder / "service"

    def command(self, *extra):
        return [sys.executable, "-c", FAKE_ENGINE, "--robot-dir", str(self.robot), "--public-config",
                str(self.folder / "public.json"), "--output", str(self.output), "--port", "0", *extra]

    def environment(self):
        path = os.pathsep.join(p for p in (str(ROOT), os.environ.get("PYTHONPATH")) if p)
        return {**os.environ, "PYTHONPATH": path}

    def ready(self):
        wait_until((self.output / "ready.json").exists, what="ready.json")
        return json.loads((self.output / "ready.json").read_text())

    def post(self, url, body):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        request = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as response:
            return json.loads(response.read())

    def test_requests_and_replies_follow_the_official_protocol(self):
        process = subprocess.Popen(self.command(), env=self.environment(), stdout=subprocess.DEVNULL)
        self.addCleanup(process.wait, 10)
        self.addCleanup(process.kill)
        ready = self.ready()
        self.assertTrue(ready["url"].startswith("http://127.0.0.1:"))
        self.assertEqual(set(ready["robot_sha256"]), {"curobo_tmp.yml", "X5A.urdf"})
        good = {"arm": "left", "q": [0.] * 6, "target_pose": [0., -0.2, 0.9, 1., 0., 0., 0.]}
        reply = self.post(ready["url"], good)
        self.assertEqual(reply["status"], "Success")
        self.assertAlmostEqual(reply["position"][1][0], 0.768 - 0.765)
        self.assertEqual(self.post(ready["url"], {**good, "target_pose": [0., 0., -1., 1., 0., 0., 0.]}), {"status": "Fail"})
        for bad in ({**good, "arm": "middle"}, {**good, "q": [0.] * 5}, {**good, "extra": 1},
                    {**good, "q": [float("nan")] * 6}, b"not json"):
            with self.subTest(bad=bad):
                self.assertEqual(self.post(ready["url"], bad)["status"], "Error")
        logged = [json.loads(line) for line in (self.output / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([entry["result"]["status"] for entry in logged], ["Success", "Fail"] + ["Error"] * 5)

    def test_it_ends_when_its_parent_is_gone(self):
        launcher = subprocess.run(
            ["bash", "-c", 'python_cmd=("$@"); "${python_cmd[@]}" --parent-pid $$ >/dev/null & echo $!; '
                           'for _ in $(seq 200); do [[ -f "$READY" ]] && exit 0; sleep 0.05; done; exit 1',
             "launcher", *self.command()],
            env={**self.environment(), "READY": str(self.output / "ready.json")},
            capture_output=True, text=True, timeout=30)
        self.assertEqual(launcher.returncode, 0, launcher.stderr)
        pid = int(launcher.stdout.split()[0])
        wait_until(lambda: not Path(f"/proc/{pid}").exists() or _zombie(pid), what="the orphaned service to exit")


def _zombie(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


if __name__ == "__main__":
    unittest.main()
