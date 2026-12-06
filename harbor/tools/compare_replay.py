#!/usr/bin/env python3
"""Compare the official replay and the server replay of one demonstration. Reads files only; no GPU.

    python harbor/tools/compare_replay.py --official <episode dir> [--official <second episode dir>] --served <episode dir> [--report out.json]

Each <episode dir> holds result.json, score.json, evidence.json and action-execution.json.
- Must be identical: validity, score and its components, ticks, the action execution record, and the integers,
  booleans and strings in the evidence.
- Evidence that is a file (PR5 and others) differs in path and checksum anyway: jsonl traces compare frame count
  and last frame (not contact forces), anything else only the file name.
- Floats (poses, joints): the largest server-vs-official difference is capped at the larger of 1e-3 and twice the
  largest difference between the two official runs. Official runs more than 1e-2 apart cannot be judged.
  Angles are compared in radians. These numbers are ours, not official.
- Videos only report the mean difference and do not count.
Exit code: 0 consistent; 1 inconsistent; 2 the two official runs disagree, cannot judge.
"""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

FLOOR, CEILING = 1e-3, 1e-2


def leaves(value, path=""):
    if isinstance(value, dict):
        for key in sorted(value):
            yield from leaves(value[key], f"{path}.{key}" if path else key)
    elif isinstance(value, list):
        yield path + "#", len(value)
        for index, item in enumerate(value):
            yield from leaves(item, f"{path}[{index}]")
    else:
        yield path, value


def open_traces(value, folder):
    """Replace references to a trace file by its frame count and last frame."""
    if isinstance(value, dict):
        if {"path", "sha256"} <= set(value):
            if not value["path"].endswith(".jsonl"):
                return {"file": Path(value["path"]).name}
            lines = (folder / value["path"].split("/" + folder.name + "/")[-1]).read_text().splitlines()
            last = json.loads(lines[-1])
            last.pop("contacts", None)
            return {"frames": len(lines), "last": last}
        return {key: open_traces(item, folder) for key, item in value.items()}
    return [open_traces(item, folder) for item in value] if isinstance(value, list) else value


def load(folder):
    folder = Path(folder).resolve()
    read = lambda name: json.loads((folder / name).read_text())     # noqa: E731
    result = read("result.json")
    values = {"valid": result["infra_valid"], "score": result["score"], "tick": result["ticks"]}
    values.update({"action." + name: value for name, value in leaves(read("action-execution.json"))})
    values.update({"score." + name: value for name, value in leaves(read("score.json"))})
    values.update({"evidence." + name: value for name, value in leaves(open_traces(read("evidence.json"), folder))})
    if (folder / "robot-receipt.json").is_file():
        final = read("robot-receipt.json").get("motion_readback", {}).get("final", {})
        values.update({"final_joints." + name: value for name, value in leaves(final.get("positions", {}))})
    return {"folder": str(folder), "termination": result["termination"], "values": values}


def difference(a, b):
    """(items that must match but do not, largest difference between two floats)"""
    missing, exact, worst = "<missing>", [], (0., "")
    for name in sorted(set(a["values"]) | set(b["values"])):
        x, y = a["values"].get(name, missing), b["values"].get(name, missing)
        if type(x) is float and type(y) is float and name != "score":
            gap = abs(x - y)
            worst = max(worst, (math.radians(gap) if name.endswith("_deg") else gap, name))
        elif type(x) is not type(y) or x != y:
            exact.append((name, x, y))
    return exact, worst


def video(folder):
    path = Path(folder) / "head.mp4"
    if not path.is_file():
        return None
    import numpy
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=160:120", "-f", "rawvideo", "-pix_fmt",
                          "gray", "-"], capture_output=True, check=True).stdout
    return numpy.frombuffer(raw, numpy.uint8).reshape(-1, 120, 160).astype(numpy.float32)


def video_text(a, b):
    try:
        x, y = video(a["folder"]), video(b["folder"])
    except (OSError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        return f"not compared ({type(error).__name__})"
    if x is None or y is None:
        return "not compared (no head.mp4)"
    n = min(len(x), len(y))
    per_frame = abs(x[:n] - y[:n]).mean(axis=(1, 2))
    return f"{len(x)} / {len(y)} frames, mean difference {per_frame.mean():.2f}, worst frame {per_frame.max():.2f} (0-255)"


def describe(title, a, b):
    exact, worst = difference(a, b)
    print(f"\n{title}")
    print(f"  termination  {a['termination']} / {b['termination']}")
    print(f"  must match  {'all identical' if not exact else f'{len(exact)} differ'}")
    for name, x, y in exact[:10]:
        print(f"    {name}: {x} / {y}")
    print(f"  largest float difference  {worst[0]:.3g}  {worst[1]}")
    print(f"  video  {video_text(a, b)}")
    return exact, worst


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--official", action="append", required=True)
    parser.add_argument("--served", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    official, served = [load(path) for path in args.official[:2]], load(args.served)
    for name, run in [*((f"official{i + 1}", r) for i, r in enumerate(official)), ("server", served)]:
        print(f"{name}: valid {run['values']['valid']}  score {run['values']['score']}  ticks {run['values']['tick']}  {run['folder']}")
    limit, base = FLOOR, None
    if len(official) == 2:
        base = describe("official1 vs official2 (the environment's own variation)", *official)
        limit = max(FLOOR, 2 * base[1][0])
    exact, worst = describe("official1 vs server", official[0], served)
    usable = all(run["values"]["valid"] is True for run in official)
    if not usable or base and (base[0] or base[1][0] > CEILING):
        verdict, code = "cannot judge: an official replay is invalid, or the two disagree", 2
    elif exact or worst[0] > limit:
        verdict, code = f"inconsistent (float limit {limit:.3g})", 1
    else:
        verdict, code = f"consistent (float limit {limit:.3g})", 0
    print(f"\nverdict: {verdict}")
    if args.report:
        Path(args.report).write_text(json.dumps({
            "verdict": verdict, "exit": code, "limit": limit, "different": [list(map(str, row)) for row in exact],
            "max_float_difference": worst, "official_pair": base and {"different": len(base[0]), "max_float_difference": base[1]},
            "runs": [{k: r[k] for k in ("folder", "termination")} | {"score": r["values"]["score"], "ticks": r["values"]["tick"]}
                     for r in (*official, served)]}, indent=2, ensure_ascii=False) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
