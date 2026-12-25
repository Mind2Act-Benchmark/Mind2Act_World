"""move_eef -> joint rows. Planning lives here, outside ActionPort and run_episode."""
from math import ceil

import numpy as np

from mind2act_eval.contracts import Action

from . import eef_pose


class Refused(Exception):
    """The motion cannot be executed; nothing moved. The text goes back to the agent."""


class MotionPlanner:
    """Interface. bounds: {dimension: (low, high)} published to the agent. texts, once the station
    is known, are the official descriptions for it (agent_text.render)."""
    bounds = {}
    texts = None

    def state(self, observation):
        """Measured grasp-point state in the same dimensions move_eef takes."""
        raise NotImplementedError

    def plan(self, targets, observation, last_target):
        """Return (list of Action, message) or raise Refused."""
        raise NotImplementedError


class EefMotion(MotionPlanner):
    """The official move_eef, played the way RoboProbe's EEF policy plays it (9ffacc54, Apache-2.0).

    Named dimensions replace the measured ones, the rest hold. Each arm with a pose dimension
    is planned from its measured joints; if either arm is refused, neither moves. The planned
    joint paths are resampled so that no joint moves more than 0.05 rad in one 30 Hz step, both
    arms over the same number of steps, and the jaws move only after the arms have arrived.
    A jaw that is not named keeps its previous target, which before the first row is the reading.
    A request that names nothing new still takes one row; arrival() then checks the next
    observation against what was asked.

    kinematics.flange_pose(arm, radians) -> [x, y, z, qw, qx, qy, qz] of the flange in the world.
    plan_arm(arm=, q=, target_pose=) is the planner service: the official request and reply.
    Both arrive with attach(), once the simulator is up. ``verifier``, when set, is called once
    with the first observation.
    """

    def __init__(self, base_origins, *, max_duration_s=10.0, arm_step_rad=0.05, gripper_step=0.18, control_hz=30):
        self.bounds = {label: eef_pose.bounds(label, base_origins) for label in eef_pose.labels()}
        self.max_duration_s, self.control_hz = float(max_duration_s), float(control_hz)
        self._arm_step, self._gripper_step = float(arm_step_rad), float(gripper_step)
        self._max_steps = max(1, int(ceil(self.max_duration_s * self.control_hz)))
        self._kinematics = self._plan_arm = None
        self._requested = {}
        self.verifier = None

    def attach(self, kinematics, plan_arm):
        self._kinematics, self._plan_arm = kinematics, plan_arm
        return self

    @property
    def kinematics(self):
        return self._kinematics

    def _flange(self, observation, arm):
        if self._kinematics is None:
            raise RuntimeError("move_eef planner is not attached")
        return np.asarray(self.kinematics.flange_pose(arm, getattr(observation, arm + "_arm")), dtype=np.float64)

    def state(self, observation):
        if self.verifier is not None:
            verifier, self.verifier = self.verifier, None
            verifier(observation)
        values = (eef_pose.pose_to_values(self._flange(observation, arm)) for arm in eef_pose.ARMS)
        return {f"{arm}_{axis}": value
                for arm, measured in zip(eef_pose.ARMS, values, strict=True)
                for axis, value in {**measured, "gripper": float(getattr(observation, arm + "_gripper"))}.items()}

    def plan(self, targets, observation, last):
        by_arm = {}
        for label, value in targets.items():
            arm, _, axis = label.partition("_")
            by_arm.setdefault(arm, {})[axis] = float(value)

        paths, requested = {}, {}
        for arm in sorted(by_arm):
            named = {axis: value for axis, value in by_arm[arm].items() if axis != "gripper"}
            if not named:
                continue
            measured = eef_pose.pose_to_values(self._flange(observation, arm))
            target = eef_pose.values_to_pose({**measured, **named})
            path = self._plan(arm, np.array(getattr(observation, arm + "_arm"), dtype=float), target)
            paths[arm], requested[arm] = path, target

        before = {arm: (float(getattr(last, arm + "_gripper")) if last is not None
                        else float(getattr(observation, arm + "_gripper"))) for arm in eef_pose.ARMS}
        jaws = {arm: (before[arm], by_arm[arm]["gripper"]) for arm in by_arm if "gripper" in by_arm[arm]}
        arm_steps = self._arm_steps(paths)
        steps = arm_steps + self._jaw_steps(jaws)
        if steps > self._max_steps:
            raise Refused(f"this motion needs {steps / self.control_hz:.1f}s at the safe speed, over the "
                          f"{self.max_duration_s:g}s playout cap; split it into smaller motions")
        if steps == 0:
            arm_steps = steps = 1
        synchronized = {arm: self._resample(path, arm_steps) for arm, path in paths.items()}

        rows = []
        for index in range(steps):
            arms = {arm: [float(value) for value in getattr(observation, arm + "_arm")] for arm in eef_pose.ARMS}
            grippers = dict(before)
            for arm in by_arm:
                if arm in synchronized:
                    arms[arm] = [float(value) for value in synchronized[arm][min(index, arm_steps - 1)]]
                if arm in jaws and index >= arm_steps:
                    grippers[arm] = jaws[arm][1]
            rows.append(Action(tuple(arms["left"]), tuple(arms["right"]), grippers["left"], grippers["right"]))

        self._requested = requested
        message = f"Accepted: playing {steps} waypoints ({steps / self.control_hz:.1f}s)."
        if steps > arm_steps:
            message += f" The last {steps - arm_steps} move the gripper, once the arm has arrived."
        if requested:
            message += " The next observation reports how close the grasp point landed."
        return rows, message

    def arrival(self, observation):
        """How far the previous move ended up from what was asked; empty when nothing is pending."""
        pending, self._requested = self._requested, {}
        parts = []
        for arm, target in sorted(pending.items()):
            measured = self._flange(observation, arm)
            reached, wanted = eef_pose.pose_to_values(measured), eef_pose.pose_to_values(target)
            offset = float(np.linalg.norm([reached[axis] - wanted[axis] for axis in eef_pose.POSITION_AXES]))
            parts.append(f"{arm} {offset * 1000:.0f} mm and "
                         f"{eef_pose.orientation_error_deg(measured[3:], target[3:]):.1f} deg away")
        return ("Arrival check for the previous move_eef target: " + "; ".join(parts) + ".") if parts else ""

    def _plan(self, arm, joints, target):
        """One arm's joint path (N x 6), or Refused when the planner will not take the pose."""
        planned = self._plan_arm(arm=arm, q=joints, target_pose=target)
        if not isinstance(planned, dict) or planned.get("status") != "Success" or planned.get("position") is None:
            status = str(planned.get("status", "Fail")) if isinstance(planned, dict) else "Fail"
            raise Refused(f"{arm} arm pose unreachable (planner status: {status}). The robot did not move; "
                          "choose another pose. Neither arm moved.")
        path = np.asarray(planned["position"], dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 6 or not np.isfinite(path).all():
            raise RuntimeError(f"planner returned path shape {path.shape}; expected finite (N, 6)")
        if len(path) == 0:
            raise RuntimeError("planner returned an empty joint path")
        return path

    def _arm_steps(self, paths):
        """Waypoints that keep every joint within its per-step limit.

        The path is resampled uniformly, so a step's travel is the path's travel over the count.
        A plan can double back, so each joint's total variation is the honest measure.
        """
        steps = 0
        for path in paths.values():
            if len(path) >= 2:
                travel = np.abs(np.diff(path, axis=0)).sum(axis=0)
                steps = max(steps, int(np.ceil(travel / self._arm_step).max()))
        return steps

    def _jaw_steps(self, jaws):
        return max((int(ceil(abs(target - start) / self._gripper_step)) for start, target in jaws.values()), default=0)

    @staticmethod
    def _resample(path, steps):
        """steps waypoints ending on the planned target.

        The planner's first point is where the arm already is, so it is not a waypoint: at
        steps == 1 it would be the only row and the arm would never set off.
        """
        source, target = np.linspace(0.0, 1.0, len(path)), np.linspace(0.0, 1.0, steps + 1)[1:]
        return np.stack([np.interp(target, source, path[:, joint]) for joint in range(6)], axis=1)
