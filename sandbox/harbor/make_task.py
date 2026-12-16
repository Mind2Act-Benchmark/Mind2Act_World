"""Make one Harbor task out of one layout of the data package.

    python3 harbor/make_task.py --layout <package>/easy/train/layouts/<id>.json [--rows rows.json] [--agent-timeout-s 1800]
                                [--client-image m2a-client:latest]

The task directory is what Harbor runs (`harbor run -p tasks/<id>`): instruction.md, task.toml,
environment/ (the simulator's compose file), tests/ (the verifier) and,
with --rows, solution/ (the demonstration as joint rows, for Harbor's `oracle` agent; make the
rows with tools/h5_to_rows.py). It is written to tasks/<instance id>.

The layout is referenced, not copied: the data package is mounted into the simulator at /data,
so the layout's path inside the package becomes its path in the container. A data package is a
directory with code/mind2act_eval and either INSTANCE-MAP.json (made by make_package.py from the
released assets; each layout's asset root is read from it) or scene/ (the asset root of every
layout in it).

The agent's container runs one image shared by every task (bash docker/build.sh client), named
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
DYNAMIC_INSTRUCTION_FALLBACK = (
    "Read the live task instruction from GET /spec "
    "(device_sdk.get_spec()['instruction']) once the simulator is ready."
)


def default_task_name(spec):
    """Return a collision-free default directory name for one layout."""
    instance_id = str(spec["instance_id"])
    task_id = str(spec["task_id"])
    difficulty = str(spec["difficulty"])
    if task_id in instance_id and difficulty in instance_id:
        base = instance_id
    else:
        base = f"{task_id}_{difficulty}_{instance_id}"
    mode = str(((spec.get("variation") or {}).get("mode")) or "").strip()
    if (spec.get("config") or {}).get("layout_split") == "mini" or mode == "random":
        return f"{mode or 'clean'}_{base}"
    return base


def is_package(folder):
    return (folder / "code" / "mind2act_eval").is_dir() and (
        (folder / "INSTANCE-MAP.json").is_file()
        or (folder / "SCENES.json").is_file()
        or (folder / "scene").is_dir()
    )


def asset_root(package, layout):
    index = next((package / name for name in ("INSTANCE-MAP.json", "SCENES.json") if (package / name).is_file()), None)
    if index is None:
        return "/data/scene"
    spec = layout.relative_to(package).as_posix()
    roots = [row["asset_root"] for row in json.loads(index.read_text()) if row["spec"] == spec]
    if not roots:
        raise SystemExit(f"{spec} is not listed in {index}")
    rel = roots[0].strip("/")
    return "/data" if rel in ("", ".") else "/data/" + rel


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
                        help="the agent's image, built by bash docker/build.sh client")
    args = parser.parse_args(argv)

    layout = args.layout.resolve(strict=True)
    package = args.package or next((parent for parent in layout.parents if is_package(parent)), None)
    if package is None:
        raise SystemExit("--layout is not inside a data package: give --package")
    package = package.resolve()
    spec = json.loads(layout.read_text())
    inside = "/data/" + layout.relative_to(package).as_posix()
    out = args.out or ROOT / "tasks" / default_task_name(spec)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already exists and is not empty")

    instruction = str((spec.get("config") or {}).get("instruction") or "").strip() or DYNAMIC_INSTRUCTION_FALLBACK
    values = {"TASK_ID": spec["task_id"], "INSTANCE_ID": spec["instance_id"], "DIFFICULTY": spec["difficulty"],
              "INSTRUCTION": instruction, "LAYOUT": inside,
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
