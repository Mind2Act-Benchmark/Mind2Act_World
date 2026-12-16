"""The Isaac backend on real layouts, with Isaac Sim mocked out.

Every layout in tests/fixtures is set up; a layout of a task and difficulty missing from
EXPECTED_TICKS fails until its official agent budget is added.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from support import ROOT

from m2a_server.backends import isaac

FIXTURES = ROOT / "tests" / "fixtures"
EXPECTED_TICKS = {("CP01", "easy"): 30880, ("PR5", "easy"): 10192, ("PR5", "medium"): 10448, ("PR5", "hard"): 10000}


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
        with (
            mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            mock.patch("mind2act_eval.sim.IsaacSimulator", sim),
            mock.patch("mind2act_eval.robot.X5Robot", robot),
            mock.patch("mind2act_eval.sim.material_closure.verify_native_mdl_search", lambda receipt: receipt),
        ):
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
                self.assertEqual(
                    (spec.instance_id, task.task_id, backend.physics_ticks),
                    (layout["instance_id"], layout["task_id"], EXPECTED_TICKS[key]),
                )
                self.assertEqual(set(sim.call_args.kwargs["cameras"] or {}), set(layout["config"].get("cameras") or {}))
                self.assertEqual((backend.public["task_id"], backend.public["difficulty"]), key)
                self.assertIs(sim.call_args.kwargs["observe_wrist_cameras"], True)
                self.assertIs(context.sim, sim.return_value)
                if "station" in spec.assets:
                    context.sim.open_stage.assert_called_once_with(root / spec.assets["station"])

    def test_missing_assets_fail_before_isaac_starts(self):
        with self.assertRaises(FileNotFoundError):
            self.prepare(layouts()[0], assets=False)
        self.assertFalse(self.started)

    def test_camera_calibration_combines_intrinsics_extrinsics_and_wrist_mounts(self):
        from m2a_server import protocol

        backend, _, _, _ = self.prepare(layouts()[0])
        backend._sim.stage = object()
        backend._sim._camera_config = {
            "head": {"path": "/World/HeadCamera", "resolution": [640, 480]},
            "left_wrist": {"path": "/World/RobotLeft/Asset/camera/PhysCoWristCamera", "resolution": [640, 480]},
            "right_wrist": {"path": "/World/RobotRight/Asset/camera/PhysCoWristCamera", "resolution": [640, 480]},
        }
        poses = {
            "/World/HeadCamera": [0.0, -0.5, 1.4, 1.0, 0.0, 0.0, 0.0],
            "/World/RobotLeft/Asset/link6": [-0.3, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0],
            "/World/RobotRight/Asset/link6": [0.3, -0.2, 0.9, 1.0, 0.0, 0.0, 0.0],
            "/World/RobotLeft/Asset/camera/PhysCoWristCamera": [-0.26, -0.2, 0.95, 0.5, -0.5, 0.5, -0.5],
            "/World/RobotRight/Asset/camera/PhysCoWristCamera": [0.34, -0.2, 0.95, 0.5, -0.5, 0.5, -0.5],
        }
        intrinsics = {
            "/World/HeadCamera": protocol.intrinsic_matrix(640, 480, 18.0, 20.955, 15.71625),
            "/World/RobotLeft/Asset/camera/PhysCoWristCamera": protocol.intrinsic_matrix(640, 480, 13.0, 20.955, 15.71625),
            "/World/RobotRight/Asset/camera/PhysCoWristCamera": protocol.intrinsic_matrix(640, 480, 13.0, 20.955, 15.71625),
        }
        with (
            mock.patch.object(isaac, "_prim_pose7", side_effect=lambda _stage, path: poses[path]),
            mock.patch.object(isaac, "_camera_intrinsic_cv", side_effect=lambda _stage, path, _res: intrinsics[path]),
        ):
            cal = backend.camera_calibration()
        self.assertEqual(set(cal), {"head", "left_wrist", "right_wrist"})
        self.assertEqual(cal["head"]["mount"], {"type": "static"})
        self.assertAlmostEqual(cal["head"]["intrinsic_cv"][0][0], 640.0 * 18.0 / 20.955, places=6)
        for name, arm in (("left_wrist", "left"), ("right_wrist", "right")):
            mount = cal[name]["mount"]
            self.assertEqual((mount["type"], mount["arm"], mount["parent_link"]), ("link", arm, "link6"))
            link_path = isaac.ROBOT_ROOTS[arm] + isaac.FLANGE_SUFFIX
            reconstructed = protocol.matmul4(protocol.pose7_to_matrix(poses[link_path]), mount["link_T_cam_cv"])
            actual = protocol.cam2world_gl_to_cv(cal[name]["cam2world_gl"])
            for r in range(4):
                for c in range(4):
                    self.assertAlmostEqual(reconstructed[r][c], actual[r][c], places=9)

    def test_isaac_backend_sets_formal_coding_agent_budget_and_variation_manifest(self):
        spec_path = layouts()[0]
        backend = isaac.create({
            "spec": str(spec_path),
            "asset_root": str(spec_path.parent),
            "variation_manifest": "variation-PR1.json",
        })
        self.assertEqual(backend.policy_kind, "coding_agent")
        self.assertEqual(backend.budget_version, "coding-agent-e2e-x4-v1")
        self.assertEqual(backend.policy_wall_s, 21600)
        self.assertEqual(backend.budget_source["budget_version"], "coding-agent-e2e-x4-v1")
        self.assertEqual(backend.inputs.variation_manifest, "variation-PR1.json")


if __name__ == "__main__":
    unittest.main()
