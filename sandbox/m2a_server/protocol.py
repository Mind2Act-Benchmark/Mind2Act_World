"""Request validation and joint-row expansion for the device HTTP API.

A rejected request never reaches the simulator and never spends simulated time.
A joint row has 14 numbers: six for the left arm, left gripper, six for the right arm,
and right gripper.
"""
import json
import math

PROTOCOL_VERSION = "m2a-device/1.0"
PHYSICS_HZ = 120
CONTROL_HZ = 30
CAMERAS = ("head", "left_wrist", "right_wrist")
CAMERA_RESOLUTION = (640, 480)
DEVICE_FILES = (
    "README.txt",
    "device_sdk.py",
    "public_fk.py",
    "robot_kinematics.py",
    "robot-model/X5A.urdf",
    "robot-model/PROVENANCE.txt",
)
ARM_JOINTS = 6
ROW = 14
GRIPPERS = (6, 13)
MAX_TRAJECTORY_ROWS = 300
MAX_JOINT_ROWS = 4096
MAX_BODY = 2 * 1024 * 1024
MAX_DEPTH = 8
JOINT_BOUNDS = (-2.0 * math.pi, 2.0 * math.pi)
WORLD_SPEC = {
    "up": "+z",
    "handedness": "right",
    "length_unit": "m",
    "angle_unit": "rad",
    "quaternion_order": "wxyz",
    "camera_axes": "OpenCV (+x right, +y down, +z forward)",
    "projection": "p_cam = extrinsic_cv @ [x, y, z, 1]; [u, v, 1] ~ intrinsic_cv @ p_cam",
}


class BadRequest(ValueError):
    """The request does not match the published device format."""


def pose7_to_matrix(pose7):
    """Convert [x, y, z, qw, qx, qy, qz] to a 4x4 column-vector SE(3) matrix."""
    x, y, z, w, qx, qy, qz = (float(v) for v in pose7)
    norm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz)
    if norm > 0.0:
        w, qx, qy, qz = w / norm, qx / norm, qy / norm, qz / norm
    return [
        [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * w), 2.0 * (qx * qz + qy * w), x],
        [2.0 * (qx * qy + qz * w), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * w), y],
        [2.0 * (qx * qz - qy * w), 2.0 * (qy * qz + qx * w), 1.0 - 2.0 * (qx * qx + qy * qy), z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def matmul4(left, right):
    """Multiply two 4x4 matrices."""
    return [
        [sum(left[r][k] * right[k][c] for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def invert_se3(matrix):
    """Invert a rigid 4x4 SE(3) transform."""
    rot_t = [[matrix[c][r] for c in range(3)] for r in range(3)]
    tx, ty, tz = matrix[0][3], matrix[1][3], matrix[2][3]
    inv_t = [-(rot_t[r][0] * tx + rot_t[r][1] * ty + rot_t[r][2] * tz) for r in range(3)]
    return [
        [*rot_t[0], inv_t[0]],
        [*rot_t[1], inv_t[1]],
        [*rot_t[2], inv_t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def cam2world_gl_to_cv(cam2world_gl):
    """Convert an OpenGL/USD camera-to-world 4x4 matrix to OpenCV camera axes."""
    return [
        [row[0], -row[1], -row[2], row[3]]
        for row in cam2world_gl
    ]


def extrinsic_cv_from_cam2world_gl(cam2world_gl):
    """World-to-camera 3x4 OpenCV extrinsic matrix from a 4x4 OpenGL cam2world matrix."""
    return invert_se3(cam2world_gl_to_cv(cam2world_gl))[:3]


def intrinsic_matrix(
    width,
    height,
    focal_length,
    horizontal_aperture,
    vertical_aperture=None,
    horizontal_offset=0.0,
    vertical_offset=0.0,
):
    """Build a 3x3 OpenCV pinhole intrinsic matrix from USD camera parameters."""
    w = float(width)
    h = float(height)
    fl = float(focal_length)
    h_ap = float(horizontal_aperture)
    v_ap = float(vertical_aperture) if vertical_aperture and vertical_aperture > 0.0 else h_ap * (h / w)
    fx = w * fl / h_ap
    fy = h * fl / v_ap
    cx = w * (0.5 + float(horizontal_offset) / h_ap)
    cy = h * (0.5 - float(vertical_offset) / v_ap)
    return [
        [fx, 0.0, cx],
        [0.0, fy, cy],
        [0.0, 0.0, 1.0],
    ]


def public_spec(*, instruction=None, camera_calibration=None, devices=None):
    """Public protocol specification returned by GET /spec."""
    spec = {
        "protocol_version": PROTOCOL_VERSION,
        "physics_hz": PHYSICS_HZ,
        "control_hz": CONTROL_HZ,
        "cameras": list(CAMERAS),
        "camera_resolution": list(CAMERA_RESOLUTION),
        "arm_joints": ARM_JOINTS,
        "joint_bounds": list(JOINT_BOUNDS),
        "gripper_range": [0.0, 1.0],
        "max_trajectory_rows": MAX_TRAJECTORY_ROWS,
        "world": dict(WORLD_SPEC),
        "endpoints": {
            "health": "GET /healthz",
            "spec": "GET /spec",
            "devices_archive": "GET /devices.tar.gz",
            "state": "GET /robot/state",
            "camera": "GET /camera/{head,left_wrist,right_wrist}",
            "trajectory": "POST /robot/trajectory",
        },
    }
    if instruction is not None:
        spec["instruction"] = str(instruction)
    if camera_calibration is not None:
        spec["camera_calibration"] = camera_calibration
    if devices is not None:
        spec["devices"] = devices
    return spec


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BadRequest("duplicate key: " + key)
        result[key] = value
    return result


def _no_constant(name):
    raise BadRequest("not a finite number: " + name)


def parse_body(raw):
    """Strict JSON object: UTF-8, no duplicate keys, no NaN/Infinity, bounded nesting."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise BadRequest("body must be UTF-8 JSON") from None
    depth = deepest = 0
    in_string = escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            deepest = max(deepest, depth)
        elif char in "]}":
            depth -= 1
    if deepest > MAX_DEPTH:
        raise BadRequest("body is nested too deeply")
    try:
        value = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except BadRequest:
        raise
    except ValueError:
        raise BadRequest("body is not valid JSON") from None
    if not isinstance(value, dict):
        raise BadRequest("body must be a JSON object")
    return value


def number(value, where, low=None, high=None):
    if type(value) not in (int, float):
        raise BadRequest(where + " must be a number")
    try:
        result = float(value)
    except OverflowError:
        raise BadRequest(where + " must be finite") from None
    if not math.isfinite(result):
        raise BadRequest(where + " must be finite")
    if low is not None and not low <= result <= high:
        raise BadRequest(f"{where} must be within [{low:g}, {high:g}]")
    return result


def _validate_arm(body):
    arm = body.get("arm")
    if arm not in ("left", "right", "both"):
        raise BadRequest("arm must be 'left', 'right', or 'both'")
    return arm


def _parse_arm_positions(arm, positions):
    expected = 12 if arm == "both" else ARM_JOINTS
    if not isinstance(positions, list) or not 1 <= len(positions) <= MAX_TRAJECTORY_ROWS:
        raise BadRequest(f"positions must be a list of 1 to {MAX_TRAJECTORY_ROWS} rows")
    parsed = []
    for row_index, wp in enumerate(positions):
        if not isinstance(wp, list) or len(wp) != expected:
            raise BadRequest(f"positions[{row_index}] must be a list of {expected} numbers")
        parsed.append([number(v, f"positions[{row_index}][{i}]", *JOINT_BOUNDS) for i, v in enumerate(wp)])
    return parsed


def _parse_grippers(arm, raw_g, row_count):
    if arm == "both":
        if isinstance(raw_g, list) and len(raw_g) == 2 and all(type(v) in (int, float) for v in raw_g):
            if row_count is None:
                raise BadRequest("constant gripper requires 'positions' to determine row count")
            pair = (number(raw_g[0], "gripper[0]", 0.0, 1.0), number(raw_g[1], "gripper[1]", 0.0, 1.0))
            return [pair] * row_count
        if not isinstance(raw_g, list) or not 1 <= len(raw_g) <= MAX_TRAJECTORY_ROWS:
            raise BadRequest(f"gripper must be [left, right] or 1 to {MAX_TRAJECTORY_ROWS} [left, right] rows")
        if row_count is not None and len(raw_g) != row_count:
            raise BadRequest(f"gripper row count ({len(raw_g)}) must match positions ({row_count})")
        pairs = []
        for idx, item in enumerate(raw_g):
            if not isinstance(item, list) or len(item) != 2:
                raise BadRequest(f"gripper[{idx}] must be a list of 2 numbers for arm='both'")
            pairs.append((
                number(item[0], f"gripper[{idx}][0]", 0.0, 1.0),
                number(item[1], f"gripper[{idx}][1]", 0.0, 1.0),
            ))
        return pairs
    if type(raw_g) in (int, float):
        if row_count is None:
            raise BadRequest("constant gripper requires 'positions' to determine row count")
        return [number(raw_g, "gripper", 0.0, 1.0)] * row_count
    if not isinstance(raw_g, list) or not 1 <= len(raw_g) <= MAX_TRAJECTORY_ROWS:
        raise BadRequest(f"gripper must be a number or 1 to {MAX_TRAJECTORY_ROWS} numbers")
    if row_count is not None and len(raw_g) != row_count:
        raise BadRequest(f"gripper row count ({len(raw_g)}) must match positions ({row_count})")
    return [number(v, f"gripper[{idx}]", 0.0, 1.0) for idx, v in enumerate(raw_g)]


def expand_trajectory_rows(body, state, held_targets):
    """Validate POST /robot/trajectory and return exact 30 Hz 14-D joint rows without interpolation."""
    if "arm" not in body:
        raise BadRequest("trajectory must include 'arm'")
    unknown = sorted(set(body) - {"arm", "positions", "gripper"})
    if unknown:
        raise BadRequest("unknown field: " + unknown[0][:40])
    if "positions" not in body and "gripper" not in body:
        raise BadRequest("trajectory must include 'positions' or 'gripper'")
    arm = _validate_arm(body)
    pos_rows = _parse_arm_positions(arm, body["positions"]) if "positions" in body else None
    row_count = len(pos_rows) if pos_rows is not None else None
    grip_rows = _parse_grippers(arm, body["gripper"], row_count) if "gripper" in body else None
    steps = len(pos_rows) if pos_rows is not None else len(grip_rows)

    base = (
        list(held_targets)
        if held_targets is not None
        else list(state["left_arm"]) + [state["left_gripper"]] + list(state["right_arm"]) + [state["right_gripper"]]
    )
    offset = 0 if arm == "left" else 7
    rows = []
    for index in range(steps):
        current = list(base)
        if pos_rows is not None:
            wp = pos_rows[index]
            if arm == "both":
                current[:6] = wp[:6]
                current[7:13] = wp[6:]
            else:
                current[offset : offset + 6] = wp
        if grip_rows is not None:
            g = grip_rows[index]
            if arm == "both":
                current[6], current[13] = g
            else:
                current[offset + 6] = g
        base = current
        rows.append(current)
    return rows


def check_joints(body, *, allow_joints):
    """Validate POST /robot/joints (demonstration replay only, gated by --allow-joints)."""
    if not allow_joints:
        raise BadRequest("joints endpoint is disabled; start server with --allow-joints")
    if set(body) != {"rows"}:
        raise BadRequest("joints request must have exactly this field: rows")
    rows = body["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_JOINT_ROWS:
        raise BadRequest(f"rows must be a list of 1 to {MAX_JOINT_ROWS} rows")
    checked = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != ROW:
            raise BadRequest(f"rows[{index}] must have {ROW} numbers")
        checked.append([
            number(value, f"rows[{index}][{i}]", *((0.0, 1.0) if i in GRIPPERS else JOINT_BOUNDS))
            for i, value in enumerate(row)
        ])
    return checked
