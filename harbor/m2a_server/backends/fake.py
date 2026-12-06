"""CPU stand-in for Isaac Sim. It checks the plumbing only and is not a benchmark task.

It is driven by the real run_episode. Success: left joint 1 near 0.5 rad with
the left gripper closed. Failure: right joint 1 beyond 2 rad.
"""
from dataclasses import dataclass
import os
import time
from types import SimpleNamespace

import numpy as np

from mind2act_eval.contracts import Action, BuildContext, Health, InstanceSpec, NativeEvidence, Observation, Score
from mind2act_eval.scoring import SCORING_VERSION
from ..motion import MotionPlanner, Refused

INSTRUCTION = "Fake task: turn the left arm base to the target and close the left gripper."
TARGET = 0.5


class FakeSim:
    def __init__(self, tick_s=0.):
        self.world, self.ticks, self.wants_rgb, self.tick_s = self, 0, True, tick_s

    def step(self, *, render):
        self.ticks += 1
        if self.tick_s:
            time.sleep(self.tick_s)

    def prepare_observation(self, requires_rgb):
        self.wants_rgb = requires_rgb

    def rgb(self):
        if not self.wants_rgb:
            return {}
        images = {}
        for index, name in enumerate(("head", "left_wrist", "right_wrist")):
            image = np.zeros((480, 640, 3), dtype=np.uint8)
            image[..., index] = 90
            column = self.ticks % 600
            image[:, column:column + 40] = 255
            images[name] = image
        return images

    def close(self):
        pass


class KitLikeSim(FakeSim):
    """Tests: closing it kills the process, as SimulationApp.close() may."""
    os_exit_prepared = False

    def prepare_for_os_exit(self):
        self.os_exit_prepared = True

    def close(self):
        os._exit(99)


class FakeRobot:
    def __init__(self):
        self.arms = {"left": np.zeros(6), "right": np.zeros(6)}
        self.grippers = {"left": 1., "right": 1.}

    def apply(self, action):
        for side in self.arms:
            delta = np.asarray(getattr(action, side + "_arm")) - self.arms[side]
            self.arms[side] = self.arms[side] + np.clip(delta, -.02, .02)
            self.grippers[side] = float(getattr(action, side + "_gripper"))


class FakeScene:
    def __init__(self, spec, ctx):
        self.spec, self.ctx = spec, ctx

    def observe(self, tick):
        robot = self.ctx.robot
        return Observation(tick, tick / 120, tuple(robot.arms["left"]), tuple(robot.arms["right"]),
                           robot.grippers["left"], robot.grippers["right"], rgb=self.ctx.sim.rgb(),
                           instruction=INSTRUCTION, protocol_version=self.spec.protocol_version)

    def _values(self):
        robot = self.ctx.robot
        error = abs(float(robot.arms["left"][0]) - TARGET)
        return {"error": error, "closed": robot.grippers["left"] <= .05, "right": float(robot.arms["right"][0])}

    def evidence(self, tick):
        return NativeEvidence(self.spec.task_id, self.spec.instance_id, tick, self._values())

    def health(self):
        return Health(True)

    def is_complete(self):
        return self.is_success()

    def is_success(self):
        values = self._values()
        return bool(values["error"] < .02 and values["closed"])

    def irreversible_failure(self):
        return "right_arm_out" if self._values()["right"] > 2. else None

    def close(self):
        pass


def score(evidence):
    values = evidence.values
    if values["right"] > 2.:
        value, success = 0., False
    else:
        success = values["error"] < .02 and values["closed"]
        value = 100. if success else 15. * max(0., 1. - values["error"] / TARGET)
    return Score(value, {"task_success": success, "scoring_version": SCORING_VERSION})


class FakePlanner(MotionPlanner):
    """Not kinematics: x of each side maps to joint 1, so move_eef can be exercised."""
    bounds = {f"{side}_{axis}": limits for side in ("left", "right")
              for axis, limits in (("x", (-1., 3.)), ("gripper", (0., 1.)))}

    def state(self, obs):
        return {"left_x": obs.left_arm[0], "left_gripper": obs.left_gripper,
                "right_x": obs.right_arm[0], "right_gripper": obs.right_gripper}

    def plan(self, targets, obs, last):
        """Left x below -0.9 is refused as unreachable; above 2.9 the planner itself breaks, after a while."""
        if targets.get("left_x", 0.) < -.9:
            raise Refused("left arm target is unreachable. Nothing moved.")
        if targets.get("left_x", 0.) > 2.9:
            time.sleep(.3)
            raise RuntimeError("fake planner crash at /secret/path")
        arms = {"left": list(obs.left_arm), "right": list(obs.right_arm)}
        goal = {side: targets.get(side + "_x", arms[side][0]) for side in arms}
        steps = max(1, int(np.ceil(max(abs(goal[s] - arms[s][0]) for s in arms) / .05)))
        before = {s: (getattr(last, s + "_gripper") if last else getattr(obs, s + "_gripper")) for s in arms}
        rows = []
        for index in range(1, steps + 1):
            moved = {s: (arms[s][0] + (goal[s] - arms[s][0]) * index / steps, *arms[s][1:]) for s in arms}
            rows.append(Action(moved["left"], moved["right"], before["left"], before["right"]))
        after = {s: targets.get(s + "_gripper", before[s]) for s in arms}
        rows.append(Action(rows[-1].left_arm, rows[-1].right_arm, after["left"], after["right"]))
        return rows, f"Executed {len(rows)} control rows."


@dataclass
class FakeBackend:
    """Options for tests: ``fail_at_tick`` raises inside the simulator at that tick, ``tick_s`` makes
    simulation slow, ``kit_like`` makes closing the simulator end the process, ``fail_prepare``
    means the simulator does not start.
    """

    physics_ticks: int = 1200
    fail_at_tick: int = 0
    tick_s: float = 0.
    kit_like: bool = False
    fail_prepare: bool = False
    planner = FakePlanner()
    public = {"task": "fake", "robot": "fake dual arm"}

    def prepare(self, output):
        spec = InstanceSpec("CP01", "fake-hidden-instance", "easy", "fake", "v1", "v1", "v1", seed=7)
        sim = (KitLikeSim if self.kit_like else FakeSim)(self.tick_s)
        if self.fail_prepare:
            raise RuntimeError("fake simulator did not start")
        if self.fail_at_tick:
            original = sim.step

            def step(*, render):
                original(render=render)
                if sim.ticks >= self.fail_at_tick:
                    raise RuntimeError("fake simulator crash at /secret/path")
            sim.step = step
        task = SimpleNamespace(build=FakeScene, scorer=score)
        return spec, task, BuildContext(sim, FakeRobot(), None, output)


def create(config):
    return FakeBackend(**config)
