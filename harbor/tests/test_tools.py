"""Comparison and conversion tools, on made-up files; the checker of the project's own rules."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT)]

import compare_replay                                                                   # noqa: E402
import h5_to_rows                                                                       # noqa: E402
import lint_rules                                                                       # noqa: E402
from m2a_server import protocol                                                         # noqa: E402

RUN = {"result.json": {"infra_valid": True, "score": 100.0, "ticks": 6400, "termination": "completed"},
       "score.json": {"value": 100.0, "components": {"task_success": True}},
       "action-execution.json": {"interpolated_ticks": 6396, "held_ticks": 4},
       "evidence.json": {"tick": 6400, "values": {"credited_foods": 3, "inside": [[1, 2, 3]], "position": [0.1, 0.2]}},
       "robot-receipt.json": {"motion_readback": {"final": {"positions": {"left": [0.5]}}}}}


class CompareTest(unittest.TestCase):
    def compare(self, served=lambda run: None, second=None):
        with tempfile.TemporaryDirectory() as folder:
            arguments = []
            for name, change in (("official1", lambda run: None), ("official2", second), ("served", served)):
                if change is None:
                    continue
                run = copy.deepcopy(RUN)
                change(run)
                path = Path(folder) / name
                path.mkdir()
                for file, value in run.items():
                    (path / file).write_text(json.dumps(value))
                arguments += ["--served" if name == "served" else "--official", str(path)]
            with contextlib.redirect_stdout(io.StringIO()):
                return compare_replay.main([*arguments, "--report", str(Path(folder) / "report.json")])

    def test_verdicts(self):
        def set_position(value):
            return lambda run: run["evidence.json"]["values"].update(position=[0.1, value])

        self.assertEqual(self.compare(), 0)
        self.assertEqual(self.compare(lambda run: run["result.json"].update(termination="trajectory_exhausted")), 0)
        self.assertEqual(self.compare(set_position(0.2005)), 0)
        self.assertEqual(self.compare(set_position(0.21)), 1)
        self.assertEqual(self.compare(set_position(0.21), second=set_position(0.206)), 0)
        for change in (lambda run: run["result.json"].update(score=10.0),
                       lambda run: run["result.json"].update(ticks=6404),
                       lambda run: run["result.json"].update(infra_valid=False),
                       lambda run: run["action-execution.json"].update(held_ticks=8),
                       lambda run: run["evidence.json"]["values"].update(inside=[[1, 2]]),
                       lambda run: run["evidence.json"]["values"].update(credited_foods=True),
                       lambda run: run["evidence.json"]["values"].pop("credited_foods"),
                       lambda run: run["robot-receipt.json"]["motion_readback"]["final"]["positions"].update(left=[0.6]),
                       lambda run: run.pop("robot-receipt.json")):
            self.assertEqual(self.compare(change), 1)
            self.assertEqual(self.compare(second=change), 2)


class TraceTest(unittest.TestCase):
    """PR5 evidence points at a trace file by absolute path; the path itself must not count as a difference."""

    def run_folder(self, root, position, score=30.0):
        folder = Path(root) / "episode"
        (folder / "PR5").mkdir(parents=True)
        trace = folder / "PR5" / "raw-trace.jsonl"
        frames = [{"tick": t, "position": [0.1, position], "contacts": [{"impulse_ns": [position]}]} for t in (1, 2)]
        trace.write_text("".join(json.dumps(f) + "\n" for f in frames))
        run = {**RUN, "score.json": {"value": score, "components": {"stage": score}},
               "evidence.json": {"tick": 2, "values": {"raw_trace": {"path": str(trace), "sha256": root[-4:], "bytes": 1, "frames": 2}}}}
        for name, value in run.items():
            (folder / name).write_text(json.dumps(value))
        return str(folder)

    def test_traces_are_compared_by_content(self):
        for position, score, expected in ((0.2, 30.0, 0), (0.2005, 30.0, 0), (0.3, 30.0, 1), (0.2, 15.0, 1)):
            with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = compare_replay.main(["--official", self.run_folder(a, 0.2), "--served", self.run_folder(b, position, score)])
                self.assertEqual(code, expected, (position, score))


class LintRulesTest(unittest.TestCase):
    def test_every_dockerfile_counts_as_configuration(self):
        for name in ("task/simulator/Dockerfile", "task/simulator/Dockerfile.base", "task/client/Dockerfile",
                     "task/template/tests/Dockerfile"):
            self.assertEqual(lint_rules.kind(name), "config", name)
            self.assertEqual(lint_rules.breaches(name), [], name)
        self.assertIsNone(lint_rules.kind("task/simulator/base-requirements.txt"))


@unittest.skipUnless(importlib.util.find_spec("h5py"), "needs h5py")
class RowsTest(unittest.TestCase):
    def test_rows_are_what_the_official_replay_sends(self):
        import h5py
        import numpy as np
        from mind2act_eval.replay import H5Replay, ReplayMetadata
        spec = json.loads((ROOT / "tests/fixtures/CP01_easy_episode_0005.json").read_text())
        metadata = dict(episode_id="e", source_id=spec["source_id"], physics_hz=120, control_hz=30, rgb_hz=30, arm_unit="rad",
                        gripper_unit="normalized", gripper_open=1., gripper_closed=0., instance_spec=spec)
        with tempfile.TemporaryDirectory() as folder:
            folder, rng = Path(folder), np.random.default_rng(0)
            with h5py.File(folder / "e.hdf5", "w") as file:
                for side in ("left", "right"):
                    file[f"action/{side}_arm_joint_states"] = rng.normal(size=(1600, 6)).astype(np.float32)
                    file[f"action/{side}_ee_joint_states"] = rng.random((1600, 1)).astype(np.float32)
            (folder / "m.json").write_text(json.dumps(metadata))
            with contextlib.redirect_stdout(io.StringIO()):
                h5_to_rows.main(folder / "e.hdf5", folder / "m.json", folder / "rows.json")
            body = json.dumps({"request_id": "a", "action": {"type": "joints", "rows": json.loads((folder / "rows.json").read_text())}})
            self.assertLess(len(body), protocol.MAX_BODY)
            _, action = protocol.Rules(allow_joints=True).check_step(protocol.parse_body(body.encode()))
            from m2a_server.port import action_from_row
            replay = H5Replay(folder / "e.hdf5", ReplayMetadata(**metadata))
            self.addCleanup(replay.close)
            self.assertEqual([action_from_row(row) for row in action["rows"]], [replay._action_at(i) for i in range(1600)])
        self.assertEqual(h5_to_rows.MAX_ROWS, protocol.MAX_JOINT_ROWS)


if __name__ == "__main__":
    unittest.main()
