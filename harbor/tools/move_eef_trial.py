"""Drive one server through the moves that show move_eef works, through the real client.

    M2A_URL=... M2A_TOKEN=... python move_eef_trial.py <output dir> <path to m2a_client>

Only move_eef and wait are used, as in the formal task. After each accepted move the arm is
given half a second to settle and the grasp point is read again, so the error is where the arm
ended up, not where it was on the last row. Prints one line per move and writes trial.json.
Exit 0 when every check holds. CLOSED_EMPTY is what the gripper reads when closed on nothing:
gripper 0 sends the fingers to -0.01 m, a centimetre past their stop at 0 m, so that they
squeeze what they hold; with nothing between them they stop at 0 m, which reads 0.01 / 0.054.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

OUT, CLIENT = Path(sys.argv[1]), sys.argv[2]
OUT.mkdir(parents=True, exist_ok=True)
SETTLE_TICKS = 60
POSITION_TOLERANCE_M, ANGLE_TOLERANCE_DEG, GRIPPER_TOLERANCE = 0.010, 5.0, 0.02
DOWN = {"pitch_deg": 0.0, "roll_deg": 0.0, "yaw_deg": 0.0}
CLOSED_EMPTY = 0.01 / 0.054


def m2a(*args):
    """(exit code, reply). The client prints one JSON object; 2 means the request was rejected."""
    done = subprocess.run([sys.executable, CLIENT, *args], capture_output=True, text=True, timeout=600,
                          env={**os.environ, "M2A_DIR": str(OUT / "images")})
    return done.returncode, json.loads(done.stdout)


def miss(targets, grasp):
    """Largest miss among the named position (m) and angle (deg) dimensions."""
    position = angle = 0.0
    for name, wanted in targets.items():
        if name.rpartition("_")[2] in ("x", "y", "z"):
            position = max(position, abs(grasp[name] - wanted))
        elif name.endswith("_deg"):
            angle = max(angle, abs(grasp[name] - wanted))
    return position, angle


code, spec = m2a("spec")
assert code == 0 and set(spec["actions"]) == {"move_eef", "wait"}, spec
assert len(spec["actions"]["move_eef"]["bounds"]) == 14
code, reply = m2a("observe")
assert code == 0, reply
grasp = reply["observation"]["grasp_point"]
assert sorted(grasp) == sorted(spec["actions"]["move_eef"]["bounds"]), grasp
print(f"start: left ({grasp['left_x']:.4f}, {grasp['left_y']:.4f}, {grasp['left_z']:.4f}) "
      f"({grasp['left_pitch_deg']:.1f}, {grasp['left_roll_deg']:.1f}, {grasp['left_yaw_deg']:.1f}) deg; "
      f"right ({grasp['right_x']:.4f}, {grasp['right_y']:.4f}, {grasp['right_z']:.4f}) "
      f"({grasp['right_pitch_deg']:.1f}, {grasp['right_roll_deg']:.1f}, {grasp['right_yaw_deg']:.1f}) deg", flush=True)

records, failures = [], []


def expect(condition, name, text):
    if not condition:
        failures.append(f"{name}: {text}")


def record(name, targets, **outcome):
    line = {"move": name, "targets": targets, **outcome}
    records.append(line)
    print(json.dumps(line, ensure_ascii=False), flush=True)


def accepted(name, targets, rows=None):
    """An accepted move: its named dimensions must be reached.

    Only a move that names a pose gets an arrival check in its reply.
    """
    global grasp
    code, reply = m2a("move_eef", json.dumps(targets))
    if not reply["ok"]:
        record(name, targets, ok=False, ticks=reply["executed_ticks"], message=reply["message"])
        expect(False, name, "refused: " + reply["message"])
        return
    at_once = miss(targets, reply["observation"]["grasp_point"])
    code, settled = m2a("wait", str(SETTLE_TICKS))
    grasp = settled["observation"]["grasp_point"]
    position, angle = miss(targets, grasp)
    jaw = max((abs(grasp[key] - max(value, CLOSED_EMPTY)) for key, value in targets.items()
               if key.endswith("_gripper")), default=0.0)
    played = reply["executed_ticks"]
    record(name, targets, ok=True, rows=played // 4, message=reply["message"],
           at_once_mm=round(at_once[0] * 1000, 4), at_once_deg=round(at_once[1], 4),
           settled_mm=round(position * 1000, 4), settled_deg=round(angle, 4), jaw=round(jaw, 4))
    expect(played > 0 and played % 4 == 0, name, f"{played} ticks played")
    if any(not key.endswith("_gripper") for key in targets):
        expect("Arrival check for the previous move_eef target" in reply["message"], name, "no arrival check")
    expect(position <= POSITION_TOLERANCE_M, name, f"settled {position * 1000:.1f} mm from the named position")
    expect(angle <= ANGLE_TOLERANCE_DEG, name, f"settled {angle:.1f} deg from the named orientation")
    expect(jaw <= GRIPPER_TOLERANCE, name, f"gripper {jaw:.3f} from the named value")
    expect(rows is None or played == 4 * rows, name, f"{played // 4} rows, expected {rows}")
    expect(not reply["done"] and not settled["done"], name, "the episode ended early")


def not_taken(name, targets):
    """A refused or rejected request: nothing moves and no simulated time passes.

    A rejected request carries no observation, so the grasp point is compared with itself.
    """
    global grasp
    code, reply = m2a("move_eef", json.dumps(targets))
    after = (reply.get("observation") or {}).get("grasp_point", grasp)
    changed = max(abs(after[key] - grasp[key]) for key in grasp)
    record(name, targets, ok=False, exit_code=code, error=reply.get("error"), ticks=reply.get("executed_ticks", 0),
           message=reply.get("message"), largest_change=changed)
    grasp = after
    expect(reply["ok"] is False, name, "it was accepted")
    expect(reply.get("executed_ticks", 0) == 0, name, f"spent {reply.get('executed_ticks', 0)} ticks")
    expect(changed <= 1e-9, name, "the arms moved")
    expect("Neither arm moved" in reply.get("message", "") or reply.get("error") == "bad_request", name, "wrong reply")


accepted("left: down 5 cm", {"left_z": grasp["left_z"] - .05})
accepted("left: yaw 30 deg", {"left_yaw_deg": grasp["left_yaw_deg"] + 30.})
accepted("left: to z 0.95", {"left_z": .95})
accepted("left: turn straight down", {f"left_{axis}": value for axis, value in DOWN.items()})
accepted("left: over a free spot", {"left_x": -.22, "left_y": -.22})
accepted("left: down to 1.2 cm above the table", {"left_z": .78})
accepted("left: up with the jaws closing", {"left_z": .90, "left_gripper": 0.})
accepted("left: open the jaws", {"left_gripper": 1.})
accepted("right: to z 0.95", {"right_z": .95})
accepted("right: turn straight down", {f"right_{axis}": value for axis, value in DOWN.items()})
accepted("right: over a free spot", {"right_x": .22, "right_y": -.22})
accepted("right: down to 1.2 cm above the table", {"right_z": .78})
accepted("right: up again", {"right_z": .90})
accepted("both arms at once", {"left_z": grasp["left_z"] - .03, "right_z": grasp["right_z"] - .03})
accepted("already there", {"left_z": grasp["left_z"]}, rows=1)
not_taken("out of bounds", {"left_w": 1.})
not_taken("beyond reach", {"left_x": .45, "left_y": -.45, "left_z": 1.3})
not_taken("through the table", {"right_z": .70})
not_taken("both arms named, one refused", {"left_z": grasp["left_z"] + .02, "right_x": -.45, "right_y": -.45, "right_z": 1.3})
code, reply = m2a("observe")
record("end", {}, tick=reply["tick"], remaining_ticks=reply["remaining_ticks"], done=reply["done"])
(OUT / "trial.json").write_text(json.dumps({"moves": records, "failures": failures}, indent=1) + "\n")
for failure in failures:
    print("FAILED " + failure, flush=True)
print(f"{len(records) - 1} requests, {len(failures)} failed checks", flush=True)
sys.exit(1 if failures else 0)
