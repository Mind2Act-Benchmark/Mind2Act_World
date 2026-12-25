"""Check prepared simulator files without exposing the dataset to an agent.

    python tools/check_mujoco.py --package DATA --models MODELS
    python tools/check_mujoco.py --package DATA --models MODELS --cell P1/easy
    python tools/check_mujoco.py --package DATA --models MODELS --all

The first form holds both arms at the authored rest pose for one second per model.
The second starts a loopback server for each indexed seed in the cell, reads all cameras,
submits a hold and requests finalization. --all checks every indexed instance, one server
at a time, reporting failures before exiting with a nonzero status. Run in the simulator Python
environment with the official code and sandbox on PYTHONPATH.
"""

import argparse
import http.client
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time

from m2a_server.backends.mujoco.assets import checked_model


def check_models(package, models):
    from types import SimpleNamespace
    from m2a_server.backends.mujoco.assembly import compile_episode
    import mujoco as mj
    import numpy as np

    if mj.mj_versionString() != "4.2.0" or mj.__version__ != "4.2.0":
        raise ValueError("Requires MuJoCo 4.2.0")
    rows = {r["instance_id"]: r for r in json.loads((package / "INSTANCE-MAP.json").read_bytes())}
    entries = json.loads((models / "index.json").read_bytes())
    if not entries:
        raise ValueError("Empty model index")
    for instance in sorted(entries):
        layout = package / rows[instance]["spec"]
        xml = checked_model(models, instance, layout)
        spec = SimpleNamespace(**json.loads(layout.read_bytes()))
        model = compile_episode(xml, spec)
        data = mj.MjData(model)
        rest = spec.config["robot_rest"]
        if len(rest) != 8:
            raise ValueError("Expected eight rest values")
        names = [f"{side}_link{i}" for side in ("left", "right") for i in range(1, 9)]
        indices = [model.joint(n).qposadr[0] for n in names]
        servos = [model.actuator(n).id for n in names]
        data.qpos[indices] = data.ctrl[servos] = np.tile(rest, 2)
        mj.mj_forward(model, data)
        mj.mj_step(model, data, nstep=round(1 / model.opt.timestep))
        mj.mj_forward(model, data)
        if (
            not np.isclose(data.time, 1)
            or data.warning.number.any()
            or not all(np.isfinite(a).all() for a in (data.qpos, data.qvel, data.qacc, data.xpos, data.flexvert_xpos))
        ):
            raise ValueError(f"Integration failure for {xml.parent.name}")
        delta = abs(data.qpos[indices] - data.ctrl[servos]).reshape(2, 8)
        print(
            json.dumps(
                dict(
                    model=xml.parent.name,
                    seconds=data.time,
                    max_arm_delta_rad=float(delta[:, :6].max()),
                    max_finger_delta_m=float(delta[:, 6:].max()),
                )
            )
        )


def check_server(package, models, cell, folder, instance=""):
    from PIL import Image

    root = Path(__file__).resolve().parents[1]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(24)
    output = folder / "out"
    env = {k: v for k, v in os.environ.items() if not k.startswith("M2A_")}
    env.update(
        PYTHONPATH=os.pathsep.join([str(package / "code"), str(root)]),
        M2A_BACKEND="mujoco",
        M2A_DATA_DIR=str(package),
        M2A_MJCF_DIR=str(models),
        M2A_CELL=cell,
        M2A_INSTANCE_ID=instance,
        M2A_PYTHON=sys.executable,
        M2A_TOKEN=token,
        M2A_HOST="127.0.0.1",
        M2A_PORT=str(port),
        M2A_LOG_DIR=str(folder / "logs"),
        M2A_OUTPUT=str(output),
    )

    def request(path, payload=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=320)
        try:
            conn.request(
                "POST" if payload else "GET",
                path,
                json.dumps(payload) if payload else None,
                headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def wait_for(predicate):
        end = time.monotonic() + 360
        while not predicate():
            if process.poll() is not None or time.monotonic() >= end:
                raise RuntimeError("Simulator stopped or timed out")
            time.sleep(0.1)

    def ready():
        if (output / "outcome.json").exists():
            raise RuntimeError(json.loads((output / "outcome.json").read_bytes()).get("error"))
        try:
            return request("/healthz")[0] == 200
        except ConnectionRefusedError:
            return False

    process = subprocess.Popen(["bash", str(root / "docker/sim/run.sh")], env=env, stdout=subprocess.DEVNULL)
    try:
        wait_for(ready)
        for name in ("head", "left_wrist", "right_wrist"):
            status, raw = request("/camera/" + name)
            with Image.open(BytesIO(raw)) as image:
                if (status, image.size, image.mode, image.format) != (200, (640, 480), "RGB", "PNG"):
                    raise RuntimeError("Invalid camera response: " + name)
                image.verify()
        status, payload = request("/robot/state")
        if status != 200:
            raise RuntimeError("Missing X5 state")
        state = json.loads(payload)
        row = [state[side + "_gripper"] for side in ("left", "right")]
        if request("/robot/trajectory", dict(arm="both", gripper=[row]))[0] != 200:
            raise RuntimeError("Hold rejected")
        (output / "finalize.request").touch()
        wait_for((output / "finalized").exists)
        result = json.loads((output / "outcome.json").read_bytes())
        if (
            not result["valid"]
            or (instance and result["instance_id"] != instance)
            or result["ticks"] != 4
            or result["score"] is None
            or result["backend"] != "mujoco-4.2.0-cycles-experimental"
        ):
            raise RuntimeError(result.get("error") or "Invalid episode")
        print(f"{cell}: three RGB views, four ticks, valid result", flush=True)
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=330)


def indexed_cells(package, models, *, cell=None):
    """Check the full model inventory for --all, or select a single cell from a partial package."""
    entries = json.loads((models / "index.json").read_bytes())
    if not entries:
        raise ValueError("Empty conversion index")
    found = set()
    cells = []
    for row in json.loads((package / "INSTANCE-MAP.json").read_bytes()):
        instance = row["instance_id"]
        if instance not in entries:
            continue
        task = row.get("task") or row["task_id"]
        name = f"{task}/{row['difficulty']}"
        if cell is not None and name != cell:
            continue
        if instance in found:
            raise ValueError("Duplicate indexed instance")
        found.add(instance)
        cells.append((name, instance))
    if cell is None and found != entries.keys():
        raise ValueError("A model is missing from the package")
    return sorted(cells)


def check_all(package, models, cells):
    failed = 0
    for cell, instance in cells:
        try:
            with tempfile.TemporaryDirectory() as folder:
                check_server(package, models, cell, Path(folder), instance)
        except Exception as exc:
            failed += 1
            print(f"{cell} failed ({instance}) {exc}", file=sys.stderr, flush=True)
    print(f"{len(cells) - failed}/{len(cells)} completed")
    if failed:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cell")
    mode.add_argument("--all", action="store_true")
    args = parser.parse_args()
    if args.all or args.cell:
        package, models = args.package.resolve(), args.models.resolve()
        cells = indexed_cells(package, models, cell=args.cell)
        if not cells:
            parser.error("No prepared model matches this task and difficulty")
        check_all(package, models, cells)
    else:
        check_models(args.package, args.models)


if __name__ == "__main__":
    main()
