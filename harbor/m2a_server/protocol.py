"""Request format. Everything the outside world may send is checked here.

A rejected request never reaches the simulator and never spends simulated time. A joint row is
ROW = 14 numbers: six for the left arm, the left gripper, six for the right arm, the right gripper.
"""
import json
import math
import re

ARM_JOINTS = 6
ROW = 14
GRIPPERS = (6, 13)
MAX_WAIT_TICKS = 1200
MAX_JOINT_ROWS = 4096
MAX_BODY = 2 * 1024 * 1024
MAX_DEPTH = 8
REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


class BadRequest(ValueError):
    """The request does not match the published format."""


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


def _keys(value, required, where):
    if set(value) != set(required):
        raise BadRequest(f"{where} must have exactly these fields: {', '.join(required)}")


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


def _wait(action, _rules):
    _keys(action, ("type", "ticks"), "wait")
    ticks = action["ticks"]
    if type(ticks) is not int or not 1 <= ticks <= MAX_WAIT_TICKS:
        raise BadRequest(f"ticks must be an integer within [1, {MAX_WAIT_TICKS}]")
    return {"type": "wait", "ticks": ticks}


def _move_eef(action, rules):
    _keys(action, ("type", "targets"), "move_eef")
    targets = action["targets"]
    if not isinstance(targets, dict) or not targets:
        raise BadRequest("targets must be an object naming at least one dimension")
    unknown = sorted(set(targets) - set(rules.eef_bounds))
    if unknown:
        raise BadRequest("unknown target: " + unknown[0][:40])
    return {"type": "move_eef", "targets": {
        name: number(value, name, *rules.eef_bounds[name]) for name, value in targets.items()}}


def _joints(action, rules):
    _keys(action, ("type", "rows"), "joints")
    rows = action["rows"]
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_JOINT_ROWS:
        raise BadRequest(f"rows must be a list of 1 to {MAX_JOINT_ROWS} rows")
    checked = []
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != ROW:
            raise BadRequest(f"rows[{index}] must have {ROW} numbers")
        checked.append([
            number(value, f"rows[{index}][{i}]", *((0., 1.) if i in GRIPPERS else rules.joint_bounds))
            for i, value in enumerate(row)])
    return {"type": "joints", "rows": checked}


_ACTIONS = {"move_eef": _move_eef, "wait": _wait, "joints": _joints}


class Rules:
    """What this server accepts. Built once from the backend and the launch options."""

    def __init__(self, *, eef_bounds=None, allow_joints=False, joint_bounds=(-2 * math.pi, 2 * math.pi)):
        self.eef_bounds = dict(eef_bounds or {})
        self.joint_bounds = joint_bounds
        self.enabled = tuple(name for name, on in (
            ("move_eef", bool(self.eef_bounds)), ("wait", True), ("joints", allow_joints)) if on)

    def check_step(self, body):
        """Return (request_id, action). action is None for a plain observation."""
        _keys(body, ("request_id", "action"), "request")
        request_id, action = body["request_id"], body["action"]
        if not isinstance(request_id, str) or not REQUEST_ID.match(request_id):
            raise BadRequest("request_id must be 1-64 letters, digits, '_' or '-'")
        if action is None:
            return request_id, None
        if not isinstance(action, dict):
            raise BadRequest("action must be an object or null")
        kind = action.get("type")
        if not isinstance(kind, str) or kind not in self.enabled:
            raise BadRequest("action type must be one of: " + ", ".join(self.enabled))
        return request_id, _ACTIONS[kind](action, self)

    def describe(self, texts=None):
        """The enabled formats. texts, from agent_text.render, supplies the official move_eef and wait
        descriptions; without them each format carries a short description of its own."""
        texts = texts or {}
        formats = {
            "move_eef": {"format": {"type": "move_eef", "targets": {"<dimension>": "<number>"}},
                         "bounds": {name: list(b) for name, b in self.eef_bounds.items()},
                         "meaning": texts.get("move_eef", "Move to absolute world-frame grasp-point targets; name only the "
                                                           "dimensions to change.")},
            "wait": {"format": {"type": "wait", "ticks": f"<integer 1..{MAX_WAIT_TICKS}>"},
                     "meaning": texts.get("wait", "Hold the current targets. 120 ticks are one simulated second.")},
            "joints": {"format": {"type": "joints", "rows": [["<14 numbers>"]]},
                       "meaning": "Absolute targets, one row per 4 ticks: left arm joints 1-6 (rad), left gripper "
                                  "(0 closed, 1 open), right arm joints 1-6, right gripper.",
                       "max_rows": MAX_JOINT_ROWS},
        }
        return {name: formats[name] for name in self.enabled}
