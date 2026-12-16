"""CPU stand-in for Isaac Sim. Exercises the plumbing without GPU or Isaac.

Driven by the real run_episode. Success: left joint 1 near 0.5 rad with
the left gripper closed. Failure: right joint 1 beyond 2 rad.
"""
from dataclasses import dataclass
import os
import time
from types import SimpleNamespace

import numpy as np

from mind2act_eval.contracts import BuildContext, Health, InstanceSpec, NativeEvidence, Observation, Score
from mind2act_eval.scoring import SCORING_VERSION

from ..protocol import (
    CAMERA_RESOLUTION,
    cam2world_gl_to_cv,
    extrinsic_cv_from_cam2world_gl,
    intrinsic_matrix,
    matmul4,
    pose7_to_matrix,
)

INSTRUCTION = "Fake task: turn the left arm base to the target and close the left gripper."
TARGET = 0.5
BASE_POSES = {
    "left": [-0.3, -0.45, 0.765, 1.0, 0.0, 0.0, 0.0],
    "right": [0.3, -0.45, 0.765, 1.0, 0.0, 0.0, 0.0],
}
HEAD_CAM2WORLD_GL = pose7_to_matrix([0.0, -0.55, 1.45, 0.8660254037844387, 0.5, 0.0, 0.0])
WRIST_LINK_T_CAM_GL = pose7_to_matrix([0.04, 0.0, 0.05, 0.5, -0.5, 0.5, -0.5])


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
            image[:, column : column + 40] = 255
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
        self.grippers = {"left": 1.0, "right": 1.0}

    def apply(self, action):
        for side in self.arms:
            delta = np.asarray(getattr(action, side + "_arm")) - self.arms[side]
            self.arms[side] = self.arms[side] + np.clip(delta, -0.02, 0.02)
            self.grippers[side] = float(getattr(action, side + "_gripper"))


class FakeScene:
    def __init__(self, spec, ctx):
        self.spec, self.ctx = spec, ctx

    def observe(self, tick):
        robot = self.ctx.robot
        return Observation(
            tick,
            tick / 120,
            tuple(robot.arms["left"]),
            tuple(robot.arms["right"]),
            robot.grippers["left"],
            robot.grippers["right"],
            rgb=self.ctx.sim.rgb(),
            instruction=INSTRUCTION,
            protocol_version=self.spec.protocol_version,
        )

    def _values(self):
        robot = self.ctx.robot
        error = abs(float(robot.arms["left"][0]) - TARGET)
        return {"error": error, "closed": robot.grippers["left"] <= 0.05, "right": float(robot.arms["right"][0])}

    def evidence(self, tick):
        return NativeEvidence(self.spec.task_id, self.spec.instance_id, tick, self._values())

    def health(self):
        return Health(True)

    def is_complete(self):
        return self.is_success()

    def is_success(self):
        values = self._values()
        return bool(values["error"] < 0.02 and values["closed"])

    def irreversible_failure(self):
        return "right_arm_out" if self._values()["right"] > 2.0 else None

    def close(self):
        pass


def score(evidence):
    values = evidence.values
    if values["right"] > 2.0:
        value, success = 0.0, False
    else:
        success = values["error"] < 0.02 and values["closed"]
        value = 100.0 if success else 15.0 * max(0.0, 1.0 - values["error"] / TARGET)
    return Score(value, {"task_success": success, "scoring_version": SCORING_VERSION})


@dataclass
class FakeBackend:
    """Options for tests: fail_at_tick, tick_s, kit_like, fail_prepare."""

    physics_ticks: int = 1200
    fail_at_tick: int = 0
    tick_s: float = 0.0
    kit_like: bool = False
    fail_prepare: bool = False
    public = {"task": "fake", "robot": "fake dual arm"}

    def poses(self, obs):
        ee = {
            "left": [BASE_POSES["left"][0] + float(obs.left_arm[0]), -0.25, 0.95, 1.0, 0.0, 0.0, 0.0],
            "right": [BASE_POSES["right"][0] + float(obs.right_arm[0]), -0.25, 0.95, 1.0, 0.0, 0.0, 0.0],
        }
        return {k: list(v) for k, v in BASE_POSES.items()}, ee

    def camera_calibration(self, obs):
        _, ee = self.poses(obs)
        width, height = CAMERA_RESOLUTION
        link_t_cam_cv = cam2world_gl_to_cv(WRIST_LINK_T_CAM_GL)
        wrist_k = intrinsic_matrix(width, height, 13.0, 20.955, 15.71625)
        calibration = {
            "head": {
                "resolution": [width, height],
                "intrinsic_cv": intrinsic_matrix(width, height, 18.0, 20.955, 15.71625),
                "extrinsic_cv": extrinsic_cv_from_cam2world_gl(HEAD_CAM2WORLD_GL),
                "cam2world_gl": [list(row) for row in HEAD_CAM2WORLD_GL],
                "mount": {"type": "static"},
            }
        }
        for arm in ("left", "right"):
            cam2world_gl = matmul4(pose7_to_matrix(ee[arm]), WRIST_LINK_T_CAM_GL)
            calibration[arm + "_wrist"] = {
                "resolution": [width, height],
                "intrinsic_cv": [list(row) for row in wrist_k],
                "extrinsic_cv": extrinsic_cv_from_cam2world_gl(cam2world_gl),
                "cam2world_gl": cam2world_gl,
                "mount": {
                    "type": "link",
                    "arm": arm,
                    "parent_link": "link6",
                    "link_T_cam_cv": [list(row) for row in link_t_cam_cv],
                },
            }
        return calibration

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
