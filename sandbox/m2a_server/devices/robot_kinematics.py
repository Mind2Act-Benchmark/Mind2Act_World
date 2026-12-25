"""Editable, agent-side X5 kinematics. No network calls or robot execution.

The FK comes from the benchmark's public URDF implementation (public_fk.py).
IK is a local scipy least-squares solve, not a motion planner or collision test.
All poses are world [x,y,z,qw,qx,qy,qz], metres and unit quaternions.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from public_fk import X5Kinematics, _quaternion_matrix

MODEL = Path(__file__).resolve().parent / 'robot-model' / 'X5A.urdf'
if not MODEL.exists():
    MODEL = Path(__file__).resolve().parents[1] / 'robot-model' / 'X5A.urdf'


class Kinematics:
    """Public robot model at the base pose read from the device.

Change the seed, tolerances or this implementation to explore alternate joint
solutions. inspect_result['ok'] only means a pose was matched, never collision-free.
The URDF and meshes describe the robot, not the task's scene or collision overlays.
"""
    def __init__(self, side, base_pose, urdf=MODEL):
        if side not in ('left', 'right'):
            raise ValueError('side must be left or right')
        self.side = side
        self.model = X5Kinematics(urdf, {'left': base_pose, 'right': base_pose})
        tree = ET.parse(urdf).getroot()
        self.urdf_limits = np.array([
            [float(tree.find(f"joint[@name='joint{i}']/limit").get(k)) for k in ('lower', 'upper')]
            for i in range(1, 7)
        ])
        self.command_limits = np.clip(self.urdf_limits, -2*np.pi, 2*np.pi)

    def fk(self, q):
        """Return link6/flange world pose for six joint radians."""
        return self.model.flange_pose(self.side, q).tolist()

    def ik(self, pose, seed, *, position_tolerance=0.001,
           rotation_tolerance=0.01, rotation_weight=0.1, max_evaluations=300,
           bounds=None):
        """Solve one pose, returning q and residuals; nothing moves.

        Local bounded least squares, seeded explicitly by the caller. Rotation
        residual is a rotation vector in radians, weighted in the objective by
        rotation_weight metres/radian. No retries, alternate seeds, collision
        checks or trajectory generation are performed implicitly.
        """
        goal, start = np.asarray(pose, float), np.asarray(seed, float)
        if goal.shape != (7,) or start.shape != (6,) or not np.isfinite(np.r_[goal,start]).all():
            raise ValueError('pose needs seven finite values; seed needs six')
        norm = np.linalg.norm(goal[3:])
        if norm < 1e-12:
            raise ValueError('zero quaternion')
        if min(position_tolerance, rotation_tolerance, rotation_weight) <= 0:
            raise ValueError('tolerances and rotation_weight must be positive')
        desired_rotation = _quaternion_matrix(goal[3:] / norm)

        def errors(q):
            actual = self.model.flange_pose(self.side, q)
            rotation = Rotation.from_matrix(desired_rotation @ _quaternion_matrix(actual[3:]).T).as_rotvec()
            return actual[:3] - goal[:3], rotation

        def residual(q):
            position, rotation = errors(q)
            return np.r_[position, rotation_weight * rotation]

        limits = self.command_limits if bounds is None else np.asarray(bounds, float)
        if limits.shape != (6,2) or not np.isfinite(limits).all() or np.any(limits[:,0] >= limits[:,1]):
            raise ValueError('bounds must be six [lower, upper] pairs')
        if np.any(start < limits[:,0]) or np.any(start > limits[:,1]):
            raise ValueError('seed outside requested bounds')
        result = least_squares(residual, start, bounds=(limits[:,0], limits[:,1]),
                               max_nfev=max_evaluations, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        pe, re = errors(result.x)
        position_error, rotation_error = float(np.linalg.norm(pe)), float(np.linalg.norm(re))
        return dict(q=result.x.tolist(), pose=self.fk(result.x),
                    ok=position_error <= position_tolerance and rotation_error <= rotation_tolerance,
                    position_error_m=position_error, rotation_error_rad=rotation_error,
                    max_joint_delta_rad=float(np.max(np.abs(result.x - start))),
                    optimizer_success=bool(result.success), message=result.message,
                    evaluations=int(result.nfev), collision_checked=False)


def interpolate_joints(start, goal, steps, *, smooth=True):
    """Explicit client-side waypoints; one returned row is one 1/30 s command.

    Omits the initial pose, includes the goal. Both endpoints may have six or
    twelve joints. Inspect/replace the array before execute_joint_trajectory().
    This interpolates joint space and makes no collision-free guarantee.
    """
    a, b = np.asarray(start, float), np.asarray(goal, float)
    if a.shape != b.shape or a.shape not in ((6,), (12,)) or not np.isfinite(np.r_[a,b]).all():
        raise ValueError('matching finite six- or twelve-joint endpoints required')
    if type(steps) is not int or not 1 <= steps <= 300:
        raise ValueError('steps must be an integer from 1 to 300')
    t = np.arange(1, steps+1, dtype=float) / steps
    if smooth:
        t = 3*t*t - 2*t*t*t
    return (a[None,:] + t[:,None]*(b-a)[None,:]).tolist()
