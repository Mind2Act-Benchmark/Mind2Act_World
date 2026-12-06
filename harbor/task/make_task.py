"""Make one Harbor task out of one layout of the data package.

    python3 harbor/task/make_task.py --layout <package>/easy/train/layouts/<id>.json [--rows rows.json] [--agent-timeout-s 1800]
                                [--client-image m2a-client:latest]

The task directory is what Harbor runs (`harbor run -p harbor/tasks/<id>`): instruction.md, task.toml,
environment/ (the simulator's compose file), tests/ (the verifier) and,
with --rows, solution/ (the demonstration as joint rows, for Harbor's `oracle` agent; make the
rows with harbor/tools/h5_to_rows.py). It is written to harbor/tasks/<instance id>.

The layout is referenced, not copied: the data package is mounted into the simulator at /data,
so the layout's path inside the package becomes its path in the container. A data package is a
directory with code/mind2act_eval and either INSTANCE-MAP.json (made by make_package.py from the
released assets; each layout's asset root is read from it) or scene/ (the asset root of every
layout in it).

The agent's container runs one image shared by every task (harbor/task/build_client_image.sh), named
in task.toml, so Harbor builds nothing per task. The simulator's image is shared the same way.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TEMPLATE = HERE / "template"


def is_package(folder):
    return (folder / "code" / "mind2act_eval").is_dir() and (
        (folder / "INSTANCE-MAP.json").is_file() or (folder / "scene").is_dir())


def asset_root(package, layout):
    index = package / "INSTANCE-MAP.json"
    if not index.is_file():
        return "/data/scene"
    spec = layout.relative_to(package).as_posix()
    roots = [row["asset_root"] for row in json.loads(index.read_text()) if row["spec"] == spec]
    if not roots:
        raise SystemExit(f"{spec} is not listed in {index}")
    return "/data/" + roots[0]


def render(text, values):
    for name, value in values.items():
        text = text.replace("{{" + name + "}}", str(value))
    leftover = [part for part in text.split("{{")[1:] if "}}" in part]
    if leftover:
        raise SystemExit("template placeholder without a value: " + ", ".join("{{" + part.split("}}")[0] + "}}" for part in leftover))
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make one Harbor task from one layout.")
    parser.add_argument("--layout", required=True, type=Path, help="a layout json of the data package")
    parser.add_argument("--package", type=Path, help="the data package; default: the nearest ancestor that is one")
    parser.add_argument("--out", type=Path, help="default: tasks/<instance id>")
    parser.add_argument("--rows", type=Path, help="the demonstration as joint rows, for the oracle agent")
    parser.add_argument("--agent-timeout-s", type=float, default=1800.)
    parser.add_argument("--client-image", default="m2a-client:latest",
                        help="the agent's image, built by harbor/task/build_client_image.sh")
    args = parser.parse_args(argv)

    layout = args.layout.resolve(strict=True)
    package = args.package or next((parent for parent in layout.parents if is_package(parent)), None)
    if package is None:
        raise SystemExit("--layout is not inside a data package: give --package")
    package = package.resolve()
    spec = json.loads(layout.read_text())
    inside = "/data/" + layout.relative_to(package).as_posix()
    out = args.out or ROOT / "tasks" / spec["instance_id"]
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty")

    values = {"TASK_ID": spec["task_id"], "INSTANCE_ID": spec["instance_id"], "DIFFICULTY": spec["difficulty"],
              "INSTRUCTION": spec["config"]["instruction"].strip(), "LAYOUT": inside,
              "ASSET_ROOT": asset_root(package, layout),
              "AGENT_TIMEOUT_S": args.agent_timeout_s, "CLIENT_IMAGE": args.client_image}
    for source in sorted(path for path in TEMPLATE.rglob("*") if path.is_file() and "__pycache__" not in path.parts):
        target = out / source.relative_to(TEMPLATE)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(source.read_text(), values))
    if args.rows is not None:
        shutil.copy2(args.rows, out / "solution" / "rows.json")
        (out / "solution" / "solve.sh").chmod(0o755)
    else:
        shutil.rmtree(out / "solution")
    (out / "tests" / "test.sh").chmod(0o755)
    print(out)
    if shutil.which("harbor"):
        subprocess.call(["harbor", "lint", str(out)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
