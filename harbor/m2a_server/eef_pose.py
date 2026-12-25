"""Grasp-point dimensions of move_eef, as the official EEF tool defines them.

Adapted from RoboProbe's policy/RoboDojo_Agent_L3_Inspect_EEF/pose.py at 9ffacc54 (Apache-2.0),
the surface the official move_eef tool speaks. Every position is the point between the jaws
where an object is held, in the world frame. Orientation is three angles in degrees measured
from a straight-down grasp. Only numpy is needed, so the executor can be tested without Isaac.

Constants: TOP_DOWN_QUAT_WXYZ is the flange (link6) orientation of a straight-down grasp, the
zero of the angle triple; its outward tool axis, the flange's own +x, points along world -z.
GRASP_POINT_OFFSET_M is the distance from the flange to the centre of the gripping face, along
the flange's own +x. GRASP_REACH_M and MIN_GRASP_Z are position bounds, a box around each arm's
base that only rejects gross errors; the planner refuses what is really unreachable.
"""
import math

import numpy as np

TOP_DOWN_QUAT_WXYZ = (0.5, -0.5, 0.5, 0.5)

GRASP_POINT_OFFSET_M = 0.1501
JAW_DEPTH_M = 0.015

GRASP_REACH_M = 0.80
MIN_GRASP_Z = 0.70

POSITION_AXES = ("x", "y", "z")
ANGLE_AXES = ("pitch_deg", "roll_deg", "yaw_deg")
ANGLE_BOUNDS = {"pitch_deg": (-180.0, 180.0), "roll_deg": (-90.0, 90.0), "yaw_deg": (-180.0, 180.0)}
GRIPPER_BOUNDS = (0.0, 1.0)
ARMS = ("left", "right")

_GIMBAL_EPS = 1e-7
_REFERENCE = np.asarray(TOP_DOWN_QUAT_WXYZ, dtype=np.float64)


def arm_labels(arm):
    """Every dimension of one arm, in the order the tool advertises them."""
    return (*(f"{arm}_{axis}" for axis in POSITION_AXES), *(f"{arm}_{axis}" for axis in ANGLE_AXES),
            f"{arm}_gripper")


def labels():
    """All 14 dimensions, left arm first."""
    return tuple(label for arm in ARMS for label in arm_labels(arm))


def bounds(label, base_origins):
    """Advertised [low, high] of one dimension. base_origins: {arm: (x, y, z)} in the world."""
    arm, _, axis = label.partition("_")
    if axis == "gripper":
        return GRIPPER_BOUNDS
    if axis in ANGLE_BOUNDS:
        return ANGLE_BOUNDS[axis]
    index = POSITION_AXES.index(axis)
    low, high = base_origins[arm][index] - GRASP_REACH_M, base_origins[arm][index] + GRASP_REACH_M
    if axis == "z":
        low = MIN_GRASP_Z
    return (round(low, 3), round(high, 3))


def quat_multiply(left, right):
    """Compose two wxyz quaternions: left applied after right."""
    w0, x0, y0, z0 = (float(value) for value in left)
    w1, x1, y1, z1 = (float(value) for value in right)
    return np.array([w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1, w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
                     w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1, w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1])


def quat_conjugate(quaternion):
    w, x, y, z = (float(value) for value in quaternion)
    return np.array([w, -x, -y, -z])


def quat_normalize(quaternion):
    array = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    if array.size != 4 or not np.isfinite(array).all():
        raise ValueError("a quaternion needs four finite numbers")
    norm = float(np.linalg.norm(array))
    if norm <= 1e-8:
        raise ValueError("a quaternion must have non-zero norm")
    return array / norm


def quat_to_matrix(quaternion):
    """Rotation matrix of a unit wxyz quaternion; the columns are the body axes."""
    w, x, y, z = quat_normalize(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _axis_quat(axis, radians):
    half = radians / 2.0
    quaternion = np.zeros(4, dtype=np.float64)
    quaternion[0], quaternion[axis + 1] = math.cos(half), math.sin(half)
    return quaternion


def angles_to_quat(pitch_deg, roll_deg, yaw_deg):
    """wxyz flange quaternion of one angle triple.

    The angles are extrinsic rotations about the world axes applied to the top-down
    reference: pitch about world +x, then roll about world +y, then yaw about world +z.
    """
    rotation = _axis_quat(0, math.radians(float(pitch_deg)))
    rotation = quat_multiply(_axis_quat(1, math.radians(float(roll_deg))), rotation)
    rotation = quat_multiply(_axis_quat(2, math.radians(float(yaw_deg))), rotation)
    return quat_multiply(rotation, _REFERENCE)


def quat_to_angles(quaternion):
    """Recover (pitch_deg, roll_deg, yaw_deg) from a wxyz flange quaternion.

    At roll +/-90 deg pitch and yaw are one and the same rotation: yaw is set to 0 and the
    whole of it goes to pitch.
    """
    matrix = quat_to_matrix(quat_multiply(quat_normalize(quaternion), quat_conjugate(_REFERENCE)))
    roll = math.asin(float(np.clip(-matrix[2, 0], -1.0, 1.0)))
    if abs(math.cos(roll)) > _GIMBAL_EPS:
        pitch = math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))
        yaw = math.atan2(float(matrix[1, 0]), float(matrix[0, 0]))
    else:
        yaw = 0.0
        sign = 1.0 if matrix[2, 0] < 0 else -1.0
        pitch = math.atan2(sign * float(matrix[0, 1]), float(matrix[1, 1]))
    return (math.degrees(pitch) + 0.0, math.degrees(roll) + 0.0, math.degrees(yaw) + 0.0)


def tool_axis(quaternion):
    """World direction the jaw points along: the flange's own +x axis."""
    return quat_to_matrix(quaternion)[:, 0]


def pose_to_values(pose):
    """Split a [x, y, z, qw, qx, qy, qz] flange pose into named values at the grasp point.

    This and values_to_pose are the only two places the grasp-point offset is applied.
    """
    array = np.asarray(pose, dtype=np.float64).reshape(-1)
    if array.size < 7 or not np.isfinite(array[:7]).all():
        raise ValueError("a flange pose needs seven finite numbers")
    pitch, roll, yaw = quat_to_angles(array[3:7])
    position = array[:3] + GRASP_POINT_OFFSET_M * tool_axis(array[3:7])
    return {"x": float(position[0]), "y": float(position[1]), "z": float(position[2]),
            "pitch_deg": pitch, "roll_deg": roll, "yaw_deg": yaw}


def values_to_pose(values):
    """Rebuild the [x, y, z, qw, qx, qy, qz] flange pose the planner takes.

    The offset comes off along the *target* orientation's tool axis, so a rotation about
    the grasp point keeps the grasp point where it is.
    """
    quaternion = angles_to_quat(values["pitch_deg"], values["roll_deg"], values["yaw_deg"])
    grasp = np.asarray([values["x"], values["y"], values["z"]], dtype=np.float64)
    return np.concatenate([grasp - GRASP_POINT_OFFSET_M * tool_axis(quaternion), quaternion])


def orientation_error_deg(left, right):
    """Angle in degrees between two wxyz orientations."""
    dot = float(abs(np.dot(quat_normalize(left), quat_normalize(right))))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))
