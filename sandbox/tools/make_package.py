"""Make a data package out of Mind2Act's released assets, for make_task.py.

    python3 tools/make_package.py --release <release dir> --wheel <mind2act_dev-*.whl> --out <package>
                                   [--task PR5 ...] [--split train|validation|mini ...]
                                   [--difficulty easy ...] [--mode clean|random ...] [--mujoco-models <dir>]

--release is either a mind2act-dev-assets release directory (with INSTANCE-MAP.json and SHA256SUMS)
or a Mind2Act-Mini-Assets release directory (with SCENES.json and SHA256SUMS), with the needed
archives under archives/. Only selected archives have to be downloaded; a missing one is named and
nothing is written. --wheel is the official evaluator wheel.

The package keeps the release's own tree: each archive is unpacked into it as it is, the
wheel's mind2act_eval goes to code/, and INSTANCE-MAP.json lists the instances the package
holds, each with its own asset root, which make_task.py reads. Unpacking into an existing
package adds to it; code/ is replaced by the given wheel.

Every archive is checked against SHA256SUMS before it is unpacked, and afterwards every selected
layout is checked against its asset root (plus spec_file_sha256 and variation_manifest when present).
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checksums(release):
    table = {}
    for line in (release / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            table[name.strip().lstrip("*")] = digest
    return table


def _row_task(row):
    return str(row.get("task") or row.get("task_id") or "")


def release_index_name(release):
    for name in ("INSTANCE-MAP.json", "SCENES.json"):
        if (release / name).is_file():
            return name
    raise SystemExit(f"{release} has neither INSTANCE-MAP.json nor SCENES.json")


def select(rows, tasks, splits, difficulties, modes=()):
    return [
        row for row in rows
        if (not tasks or _row_task(row) in tasks)
        and (not splits or row.get("split") in splits)
        and (not difficulties or row.get("difficulty") in difficulties)
        and (not modes or (row.get("mode") or "clean") in modes)
    ]


def matching_models(rows, models):
    """Select the exact clean seeds in a prepared model index before unpacking any archives."""
    entries = json.loads((models / "index.json").read_bytes())
    return [
        row for row in rows
        if (row.get("mode") or "clean") == "clean"
        and row["instance_id"] in entries
        and row.get("spec_file_sha256") == entries[row["instance_id"]]["spec_sha256"]
    ]


def required_archives(rows):
    if all("archive" in row for row in rows):
        return sorted({row["archive"] for row in rows})
    return ["shared-common.tar.zst", *sorted({f"mini-{_row_task(row)}.tar.zst" for row in rows})]


def unpack_archive(archive_path, out):
    """Extract a release archive into ``out`` according to its filename suffix."""
    name = archive_path.name
    if name.endswith((".tar.zst", ".tzst")):
        command = ["tar", "--zstd", "-xf", str(archive_path), "-C", str(out)]
    elif name.endswith((".tar.gz", ".tgz")):
        command = ["tar", "-xzf", str(archive_path), "-C", str(out)]
    else:
        raise SystemExit(f"unsupported archive format: {name}")
    subprocess.run(command, check=True)


def unpack_code(wheel, out):
    with zipfile.ZipFile(wheel) as archive:
        members = [name for name in archive.namelist() if name.startswith("mind2act_eval/")]
        if not members:
            raise SystemExit(f"{wheel} has no mind2act_eval/")
        shutil.rmtree(out / "code" / "mind2act_eval", ignore_errors=True)
        archive.extractall(out / "code", members)


def problems(out, row):
    layout = out / row["spec"]
    if not layout.is_file():
        return [f"{row['instance_id']}: no layout at {row['spec']}"]
    expected_sha = row.get("spec_file_sha256")
    if expected_sha and sha256(layout) != expected_sha:
        return [f"{row['instance_id']}: {row['spec']} does not match spec_file_sha256"]
    root = out / row["asset_root"]
    found = [
        f"{row['instance_id']}: asset {name} ({path}) is not under {row['asset_root']}"
        for name, path in json.loads(layout.read_text()).get("assets", {}).items()
        if not (root / path).exists()
    ]
    variation_manifest = row.get("variation_manifest")
    if variation_manifest and not (root / variation_manifest).is_file():
        found.append(f"{row['instance_id']}: variation manifest ({variation_manifest}) is not under {row['asset_root']}")
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make a data package from Mind2Act's released assets.")
    parser.add_argument("--release", required=True, type=Path, help="the downloaded release directory")
    parser.add_argument("--wheel", required=True, type=Path, help="the official evaluator wheel")
    parser.add_argument("--out", required=True, type=Path, help="the package directory; created or added to")
    parser.add_argument("--task", action="append", default=[], help="e.g. PR5 or PR1; repeat for more; default: all")
    parser.add_argument("--split", action="append", default=[], choices=("train", "validation", "mini"))
    parser.add_argument("--difficulty", action="append", default=[], choices=("easy", "medium", "hard"))
    parser.add_argument("--mode", action="append", default=[], choices=("clean", "random"),
                        help="Mini World mode filter; default: all")
    parser.add_argument("--mujoco-models", type=Path, help="restrict the release to clean layouts matching the prepared model index")
    args = parser.parse_args(argv)

    release = args.release.resolve(strict=True)
    table = checksums(release)
    index_name = release_index_name(release)
    if table.get(index_name) != sha256(release / index_name):
        raise SystemExit(f"{index_name} does not match SHA256SUMS")
    rows = select(json.loads((release / index_name).read_text()), args.task, args.split, args.difficulty, args.mode)
    if args.mujoco_models:
        rows = matching_models(rows, args.mujoco_models)
    if not rows:
        raise SystemExit(f"no instance in {index_name} matches")
    archives = required_archives(rows)
    missing = [name for name in archives if not (release / "archives" / name).is_file()]
    if missing:
        raise SystemExit(f"download these into {release / 'archives'} first: " + " ".join(missing))
    for name in archives:
        if table.get(f"archives/{name}") != sha256(release / "archives" / name):
            raise SystemExit(f"archives/{name} does not match SHA256SUMS")

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in archives:
        print(f"unpacking {name}", flush=True)
        unpack_archive(release / "archives" / name, out)
    unpack_code(args.wheel, out)
    found = [problem for row in rows for problem in problems(out, row)]
    if found:
        print("\n".join(found))
        return 1
    index = out / "INSTANCE-MAP.json"
    held = {row["spec"]: row for row in json.loads(index.read_text())} if index.is_file() else {}
    held.update({row["spec"]: row for row in rows})
    ordered = sorted(held.values(), key=lambda row: (row.get("mode", ""), row["instance_id"], row["spec"]))
    index.write_text(json.dumps(ordered, indent=1) + "\n")
    print(f"{out}: {len(rows)} instances from {len(archives)} archives, code from {args.wheel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
