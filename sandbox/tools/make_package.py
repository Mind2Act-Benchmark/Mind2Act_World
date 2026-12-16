"""Make a data package out of Mind2Act's released development assets, for make_task.py.

    python3 tools/make_package.py --release <release dir> --wheel <mind2act_dev-*.whl> --out <package>
                                   [--task PR5 ...] [--split train|validation ...] [--difficulty easy ...]

--release is the downloaded release directory (for example release-v1.0.2 of
Mind2Act-World/mind2act-dev-assets on Hugging Face) with INSTANCE-MAP.json, SHA256SUMS and,
under archives/, the archives the selected instances need. Only those have to be downloaded;
a missing one is named and nothing is written. --wheel is the official evaluator wheel.

The package keeps the release's own tree: each archive is unpacked into it as it is, the
wheel's mind2act_eval goes to code/, and INSTANCE-MAP.json lists the instances the package
holds, each with its own asset root, which make_task.py reads. Unpacking into an existing
package adds to it; code/ is replaced by the given wheel.

Every archive is checked against SHA256SUMS before it is unpacked, and afterwards every selected
layout against its spec_file_sha256 and every asset it names against its asset root.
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


def select(rows, tasks, splits, difficulties):
    return [row for row in rows if (not tasks or row["task"] in tasks) and (not splits or row["split"] in splits)
            and (not difficulties or row["difficulty"] in difficulties)]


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
    if sha256(layout) != row["spec_file_sha256"]:
        return [f"{row['instance_id']}: {row['spec']} does not match spec_file_sha256"]
    root = out / row["asset_root"]
    return [f"{row['instance_id']}: asset {name} ({path}) is not under {row['asset_root']}"
            for name, path in json.loads(layout.read_text()).get("assets", {}).items() if not (root / path).exists()]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Make a data package from Mind2Act's development assets.")
    parser.add_argument("--release", required=True, type=Path, help="the downloaded release directory")
    parser.add_argument("--wheel", required=True, type=Path, help="the official evaluator wheel")
    parser.add_argument("--out", required=True, type=Path, help="the package directory; created or added to")
    parser.add_argument("--task", action="append", default=[], help="e.g. PR5; repeat for more; default: all")
    parser.add_argument("--split", action="append", default=[], choices=("train", "validation"))
    parser.add_argument("--difficulty", action="append", default=[], choices=("easy", "medium", "hard"))
    args = parser.parse_args(argv)

    release = args.release.resolve(strict=True)
    table = checksums(release)
    if table.get("INSTANCE-MAP.json") != sha256(release / "INSTANCE-MAP.json"):
        raise SystemExit("INSTANCE-MAP.json does not match SHA256SUMS")
    rows = select(json.loads((release / "INSTANCE-MAP.json").read_text()), args.task, args.split, args.difficulty)
    if not rows:
        raise SystemExit("no instance in INSTANCE-MAP.json matches")
    archives = sorted({row["archive"] for row in rows})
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
    ordered = sorted(held.values(), key=lambda row: (row["instance_id"], row["spec"]))
    index.write_text(json.dumps(ordered, indent=1) + "\n")
    print(f"{out}: {len(rows)} instances from {len(archives)} archives, code from {args.wheel.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
