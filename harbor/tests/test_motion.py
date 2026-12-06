"""CPU tests of move_eef: its pose conventions and its executor, with a stand-in for the planner."""

from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from support import Running

from m2a_server import eef_pose
from m2a_server.backends import fake
from m2a_server.motion import EefMotion, Refused

BASES = {"left": np.array([-0.3, -0.45, 0.765]), "right": np.array([0.3, -0.45, 0.765])}
REST = (0.25, 1.1345, 1.7453, -1.1345, -0.5, 0.3)

class FakeKinematics:
    """Flange 0.3 + 0.1 q1 ahead and 0.4 + 0.1 q2 above the base, always pointing straight down."""

    def flange_pose(self, arm, radians):
        radians = np.asarray(radians, dtype=float)
        return np.r_[BASES[arm] + [0.2, 0.3 + 0.1 * radians[0], 0.4 + 0.1 * radians[1]], eef_pose.TOP_DOWN_QUAT_WXYZ]

def joints_for(arm, pose, start=None):
    """The joints whose fake forward kinematics gives this flange pose; the rest stay as in start."""
    offset = np.asarray(pose)[:3] - BASES[arm]
    end = np.array(REST if start is None else start, dtype=float)
    end[0], end[1] = (offset[1] - 0.3) / 0.1, (offset[2] - 0.4) / 0.1
    return end

class FakePlannerService:
    """A straight joint path to the requested pose; named arms are refused."""

    def __init__(self, refuse=(), waypoints=12):
        self.calls, self.refuse, self.waypoints = [], set(refuse), waypoints

    def __call__(self, *, arm, q, target_pose):
        self.calls.append((arm, np.array(q), np.array(target_pose)))
        if arm in self.refuse:
            return {"status": "Fail"}
        return {"status": "Success", "position": np.linspace(q, joints_for(arm, target_pose, q), self.waypoints).tolist()}


class BrokenPlanner:
    def __init__(self, reply):
        self.reply = reply

    def __call__(self, **request):
        return self.reply

def observed(left=REST, right=REST, left_gripper=1., right_gripper=1.):
    return SimpleNamespace(left_arm=tuple(left), right_arm=tuple(right),
                           left_gripper=left_gripper, right_gripper=right_gripper)

def motion(refuse=(), **options):
    service = FakePlannerService(refuse)
    return EefMotion({arm: tuple(base) for arm, base in BASES.items()}, **options).attach(FakeKinematics(), service), service

class PoseTest(unittest.TestCase):
    def test_straight_down_is_the_zero_orientation(self):
        np.testing.assert_allclose(eef_pose.tool_axis(eef_pose.TOP_DOWN_QUAT_WXYZ), [0., 0., -1.], atol=1e-12)
        self.assertEqual(eef_pose.quat_to_angles(eef_pose.TOP_DOWN_QUAT_WXYZ), (0., 0., 0.))

    def test_angles_round_trip(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            angles = (rng.uniform(-180, 180), rng.uniform(-89, 89), rng.uniform(-180, 180))
            back = eef_pose.quat_to_angles(eef_pose.angles_to_quat(*angles))
            for wanted, got in zip(angles, back, strict=True):
                self.assertAlmostEqual(wanted, got, places=6)

    def test_grasp_point_round_trip_keeps_the_grasp_point_turning_in_place(self):
        rng = np.random.default_rng(2)
        for _ in range(100):
            values = {"x": rng.uniform(-.5, .5), "y": rng.uniform(-.6, .4), "z": rng.uniform(.8, 1.3),
                      "pitch_deg": rng.uniform(-90, 90), "roll_deg": rng.uniform(-89, 89), "yaw_deg": rng.uniform(-180, 180)}
            pose = eef_pose.values_to_pose(values)
            self.assertAlmostEqual(np.linalg.norm(pose[3:]), 1., places=12)
            back = eef_pose.pose_to_values(pose)
            for name, wanted in values.items():
                self.assertAlmostEqual(back[name], wanted, places=9)
            turned = eef_pose.values_to_pose({**values, "yaw_deg": values["yaw_deg"] + 40})
            np.testing.assert_allclose(eef_pose.pose_to_values(turned)["x"], values["x"], atol=1e-12)

    def test_fourteen_dimensions_and_their_bounds(self):
        self.assertEqual(eef_pose.labels()[:7], ("left_x", "left_y", "left_z", "left_pitch_deg", "left_roll_deg",
                                                  "left_yaw_deg", "left_gripper"))
        self.assertEqual(len(eef_pose.labels()), 14)
        self.assertEqual(eef_pose.bounds("left_x", BASES), (-1.1, 0.5))
        self.assertEqual(eef_pose.bounds("right_y", BASES), (-1.25, 0.35))
        self.assertEqual(eef_pose.bounds("left_z", BASES), (0.7, 1.565))
        self.assertEqual(eef_pose.bounds("left_roll_deg", BASES), (-90., 90.))
        self.assertEqual(eef_pose.bounds("right_gripper", BASES), (0., 1.))

class ExecutorTest(unittest.TestCase):
    def test_state_is_the_grasp_point_with_the_grippers(self):
        planner, _ = motion()
        state = planner.state(observed(left_gripper=.4))
        flange = FakeKinematics().flange_pose("left", REST)
        self.assertEqual(sorted(state), sorted(eef_pose.labels()))
        self.assertAlmostEqual(state["left_z"], flange[2] - eef_pose.GRASP_POINT_OFFSET_M, places=12)
        self.assertAlmostEqual(state["left_y"], flange[1], places=12)
        self.assertEqual((state["left_pitch_deg"], state["left_yaw_deg"], state["left_gripper"]), (0., 0., .4))
        self.assertEqual(state["right_gripper"], 1.)

    def test_a_named_dimension_moves_that_arm_and_nothing_else(self):
        planner, service = motion()
        before = planner.state(observed())
        rows, message = planner.plan({"left_z": before["left_z"] - .052}, observed(), None)
        arm, joints, target = service.calls[0]
        self.assertEqual(arm, "left")
        np.testing.assert_allclose(joints, REST)
        held = FakeKinematics().flange_pose("left", REST)
        self.assertEqual((len(service.calls), len(rows)), (1, 11))
        np.testing.assert_allclose(target[:3], held[:3] - [0, 0, .052], atol=1e-12)
        np.testing.assert_allclose(target[3:], held[3:])
        for row in rows:
            self.assertEqual((row.right_arm, row.right_gripper, row.left_gripper), (REST, 1., 1.))
        steps = np.abs(np.diff([REST[:1] + row.left_arm[1:] for row in rows], axis=0)).max()
        self.assertLessEqual(steps, .05 + 1e-6)
        np.testing.assert_allclose(rows[-1].left_arm, joints_for("left", target), atol=1e-6)
        self.assertTrue(message.startswith("Accepted: playing 11 waypoints (0.4s)."), message)

    def test_unnamed_dimensions_hold_their_measured_values(self):
        planner, service = motion()
        before = planner.state(observed())
        planner.plan({"left_yaw_deg": 30., "left_x": -.2}, observed(), None)
        for name in ("y", "z"):
            self.assertAlmostEqual(eef_pose.pose_to_values(service.calls[0][2])[name], before["left_" + name], places=12)

    def test_a_refused_pose_moves_no_arm(self):
        planner, service = motion(refuse={"left"})
        with self.assertRaises(Refused) as refused:
            planner.plan({"left_z": 1.1, "right_z": 1.1}, observed(), None)
        self.assertEqual(str(refused.exception), "left arm pose unreachable (planner status: Fail). The robot did not "
                                                 "move; choose another pose. Neither arm moved.")
        self.assertEqual([call[0] for call in service.calls], ["left"])

    def test_both_arms_take_the_same_number_of_steps(self):
        planner, service = motion()
        before = planner.state(observed())
        rows, _ = planner.plan({"left_z": before["left_z"] - .052, "right_z": before["right_z"] + .104}, observed(), None)
        self.assertEqual([call[0] for call in service.calls], ["left", "right"])
        self.assertEqual(len(rows), 21)
        np.testing.assert_allclose(rows[-1].left_arm, joints_for("left", service.calls[0][2]), atol=1e-6)
        np.testing.assert_allclose(rows[-1].right_arm, joints_for("right", service.calls[1][2]), atol=1e-6)
        travel = [row.right_arm[1] for row in rows]
        self.assertAlmostEqual(travel[-1] - travel[0], 1.04 * 20 / 21, places=9)
        self.assertLessEqual(np.abs(np.diff(travel)).max(), .05 + 1e-9)

    def test_the_jaw_moves_after_the_arm_has_arrived(self):
        planner, _ = motion()
        before = planner.state(observed())
        rows, message = planner.plan({"left_z": before["left_z"] - .052, "left_gripper": 0.}, observed(), None)
        self.assertEqual(len(rows), 17)
        self.assertEqual({row.left_gripper for row in rows[:11]}, {1.})
        self.assertEqual({row.left_gripper for row in rows[11:]}, {0.})
        self.assertTrue(message.endswith("The last 6 move the gripper, once the arm has arrived. "
                                          "The next observation reports how close the grasp point landed."), message)

    def test_a_jaw_alone_holds_both_arms(self):
        planner, service = motion()
        rows, _ = planner.plan({"right_gripper": .2}, observed(), None)
        self.assertEqual((service.calls, len(rows)), ([], 5))
        self.assertEqual({(row.left_arm, row.right_arm, row.left_gripper, row.right_gripper) for row in rows},
                         {(REST, REST, 1., .2)})

    def test_an_unnamed_jaw_keeps_its_previous_target(self):
        planner, _ = motion()
        rows, _ = planner.plan({"left_gripper": 0.}, observed(), observed(left_gripper=1., right_gripper=.9))
        self.assertEqual({row.right_gripper for row in rows}, {.9})
        previous = SimpleNamespace(left_gripper=.3, right_gripper=.9)
        rows, _ = planner.plan({"right_gripper": 1.}, observed(), previous)
        self.assertEqual({(row.left_gripper, row.right_gripper) for row in rows}, {(.3, 1.)})

    def test_a_motion_over_the_cap_is_refused(self):
        planner, _ = motion()
        rows, _ = planner.plan({"left_z": 1.5}, observed(), None)
        self.assertEqual(len(rows), 75)
        planner, _ = motion(max_duration_s=2.)
        with self.assertRaises(Refused) as refused:
            planner.plan({"left_z": 1.5}, observed(), None)
        self.assertEqual(str(refused.exception), "this motion needs 2.5s at the safe speed, over the 2s playout cap; "
                                                 "split it into smaller motions")

    def test_a_motion_that_is_already_there_is_one_row(self):
        planner, _ = motion()
        before = planner.state(observed())
        rows, message = planner.plan({"left_z": before["left_z"]}, observed(), None)
        self.assertEqual(len(rows), 1)
        np.testing.assert_allclose(rows[0].left_arm, REST, atol=1e-9)
        self.assertTrue(message.startswith("Accepted: playing 1 waypoints (0.0s)."), message)

    def test_arrival_is_reported_once_against_what_was_asked(self):
        planner, _ = motion()
        before = planner.state(observed())
        self.assertEqual(planner.arrival(observed()), "")
        planner.plan({"left_z": before["left_z"] - .05}, observed(), None)
        after = list(REST)
        after[1] -= .45
        self.assertEqual(planner.arrival(observed(left=after)), "Arrival check for the previous move_eef target: "
                                                               "left 5 mm and 0.0 deg away.")
        self.assertEqual(planner.arrival(observed()), "")

    def test_a_broken_planner_is_not_the_agents_fault(self):
        planner = EefMotion({arm: tuple(base) for arm, base in BASES.items()})
        planner.attach(FakeKinematics(), BrokenPlanner({"status": "Success"}))
        with self.assertRaises(Refused) as refused:
            planner.plan({"left_z": 1.2}, observed(), None)
        self.assertIn("planner status: Success", str(refused.exception))
        for reply in ({"status": "Success", "position": [[1., 2.]]},
                      {"status": "Success", "position": [[float("nan")] * 6]}, {"status": "Success", "position": []}):
            planner = EefMotion({arm: tuple(base) for arm, base in BASES.items()})
            planner.attach(FakeKinematics(), BrokenPlanner(reply))
            with self.assertRaises(RuntimeError):
                planner.plan({"left_z": 1.2}, observed(), None)

class ThroughTheServerTest(unittest.TestCase):
    def test_move_eef_over_http_with_the_real_run_episode(self):
        planner, _ = motion(refuse={"right"})
        with mock.patch.object(fake.FakeBackend, "planner", planner), Running() as server:
            status, spec = server.http("GET", "/v1/spec")
            self.assertEqual(set(spec["actions"]), {"move_eef", "wait"})
            self.assertEqual(len(spec["actions"]["move_eef"]["bounds"]), 14)
            grasp = server.step(None)[1]["observation"]["grasp_point"]
            self.assertEqual(len(grasp), 14)
            refused = server.step({"type": "move_eef", "targets": {"right_z": 1.}})[1]
            self.assertEqual((refused["ok"], refused["executed_ticks"], refused["tick"]), (False, 0, 0))
            self.assertTrue(refused["message"].endswith("Neither arm moved."))
            moved = server.step({"type": "move_eef", "targets": {"left_z": grasp["left_z"] - .052}})[1]
            self.assertEqual((moved["ok"], moved["executed_ticks"]), (True, 44))
            self.assertIn("Accepted: playing 11 waypoints", moved["message"])
            self.assertTrue(moved["message"].endswith("Arrival check for the previous move_eef target: left 0 mm and 0.0 deg away."))
            bad = server.step({"type": "move_eef", "targets": {"left_w": 1.}})
            self.assertEqual((bad[0], bad[1]["error"]), (400, "bad_request"))

if __name__ == "__main__":
    unittest.main()
