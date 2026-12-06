"""The Isaac backend on real layouts, with Isaac, the stage and the planner process replaced.

Says nothing about physics or images. Every layout in tests/fixtures is set up; a layout of a
task and difficulty missing from EXPECTED_TICKS fails until its official agent budget is added.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from support import ROOT

from m2a_server import agent_text
from m2a_server.backends import isaac

FIXTURES = ROOT / "tests" / "fixtures"
EXPECTED_TICKS = {("CP01", "easy"): 30880, ("PR5", "easy"): 10192, ("PR5", "medium"): 10448, ("PR5", "hard"): 10000}
MOUNTS = {"left": [-0.3, -0.45, 0.765, 1., 0., 0., 0.], "right": [0.3, -0.45, 0.765, 1., 0., 0., 0.]}


def layouts():
    return sorted(FIXTURES.glob("*.json"))


class LayoutTest(unittest.TestCase):
    def prepare(self, spec_path, *, assets=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root, output = Path(tmp.name).resolve() / "assets", Path(tmp.name).resolve() / "episode"
        output.mkdir()
        if assets:
            for relative in json.loads(spec_path.read_text())["assets"].values():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch() if path.suffix else path.mkdir(exist_ok=True)
        sim, robot = mock.Mock(), mock.Mock()
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"), mock.patch("mind2act_eval.sim.IsaacSimulator", sim), \
                mock.patch("mind2act_eval.robot.X5Robot", robot), \
                mock.patch("mind2act_eval.sim.material_closure.verify_native_mdl_search", lambda receipt: receipt):
            backend = isaac.create({"spec": str(spec_path), "asset_root": str(root)})
            try:
                return backend, backend.prepare(output), sim, root
            finally:
                self.started = sim.called

    def test_every_fixture_layout_is_set_up_with_the_official_agent_budget(self):
        self.assertTrue(layouts(), "tests/fixtures has no layout")
        for spec_path in layouts():
            with self.subTest(layout=spec_path.name):
                layout = json.loads(spec_path.read_text())
                backend, (spec, task, context), sim, root = self.prepare(spec_path)
                key = (layout["task_id"], layout["difficulty"])
                self.assertIn(key, EXPECTED_TICKS, "add the official agent budget of this task and difficulty")
                self.assertEqual((spec.instance_id, task.task_id, backend.physics_ticks),
                                 (layout["instance_id"], layout["task_id"], EXPECTED_TICKS[key]))
                self.assertEqual(set(sim.call_args.kwargs["cameras"] or {}), set(layout["config"].get("cameras") or {}))
                self.assertEqual((backend.public["task_id"], backend.public["difficulty"]), key)
                self.assertIsNotNone(agent_text.recipe(*key), "the official package has no recipe for this layout")
                self.assertIs(sim.call_args.kwargs["observe_wrist_cameras"], True)
                self.assertIs(context.sim, sim.return_value)
                if "station" in spec.assets:
                    context.sim.open_stage.assert_called_once_with(root / spec.assets["station"])

    def test_missing_assets_fail_before_isaac_starts(self):
        with self.assertRaises(FileNotFoundError):
            self.prepare(layouts()[0], assets=False)
        self.assertFalse(self.started)


class PlannerWiringTest(unittest.TestCase):
    """_start_planner: mounts and table from the stage, the service's command line, and the refusals."""

    def backend(self, **planner):
        return isaac.create({"spec": str(layouts()[0]), "asset_root": "/nonexistent", "planner": planner})

    def start(self, backend, mounts=MOUNTS, height=0.768):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        output = Path(tmp.name)
        with mock.patch.object(isaac, "station_geometry", return_value=(mounts, height)), \
                mock.patch.object(isaac.subprocess, "Popen") as popen, \
                mock.patch("mind2act_eval.adapters.roboprobe.kinematics.X5Kinematics") as kinematics, \
                mock.patch.dict(os.environ, LD_PRELOAD="/lib/preload.so"):
            backend._start_planner(stage=object(), server_output=output)
        return output, popen, kinematics

    def test_the_service_gets_the_stage_geometry_and_a_clean_environment(self):
        backend = self.backend()
        output, popen, kinematics = self.start(backend)
        self.assertEqual(json.loads((output / "planner" / "public-config.json").read_text()),
                         {"mounts": MOUNTS, "table_height_world": 0.768})
        command, options = popen.call_args.args[0], popen.call_args.kwargs
        self.assertEqual(command[1:3], ["-m", "m2a_server.planner_service"])
        self.assertEqual(command[command.index("--parent-pid") + 1], str(os.getpid()))
        self.assertNotIn("LD_PRELOAD", options["env"])
        self.assertEqual(kinematics.call_args.args[1], MOUNTS)
        self.assertIsNotNone(backend.planner.verifier)
        manual = backend.planner.texts["robot_manual"]
        self.assertIn("(-0.300, -0.450, 0.765)", manual)
        self.assertIn("0.768", manual)
        self.assertIn("left_z=[0.7, 1.565]", backend.planner.texts["move_eef"])

    def test_official_texts_that_do_not_fit_stop_the_start(self):
        with mock.patch.object(isaac.agent_text, "render", side_effect=ValueError("wording changed")), \
                self.assertRaisesRegex(ValueError, "wording changed"):
            self.start(self.backend())

    def test_an_arm_mounted_elsewhere_is_refused_before_the_service_starts(self):
        moved = {**MOUNTS, "right": [0.32, -0.45, 0.765, 1., 0., 0., 0.]}
        with self.assertRaisesRegex(ValueError, "right arm is mounted"):
            self.start(self.backend(), mounts=moved)
        output, popen, _ = self.start(self.backend(base_origins={"left": MOUNTS["left"][:3], "right": moved["right"][:3]}),
                                      mounts=moved)
        popen.assert_called_once()

    def test_a_stage_without_a_table_needs_its_height(self):
        with self.assertRaisesRegex(ValueError, "table_height_world"):
            self.start(self.backend(), height=None)
        output, _, _ = self.start(self.backend(table_height_world=0.77), height=None)
        self.assertEqual(json.loads((output / "planner" / "public-config.json").read_text())["table_height_world"], 0.77)

    def test_unknown_planner_options_are_refused(self):
        with self.assertRaisesRegex(ValueError, "planner options are"):
            self.backend(robot="x5")


if __name__ == "__main__":
    unittest.main()
