#!/usr/bin/env python3
"""比较同一条示教的官方回放和 server 回放。只读文件，不要 GPU。

    python tools/compare_replay.py --official <局目录> [--official <第二次的局目录>] --served <局目录> [--report out.json]

<局目录> 里要有 result.json、score.json、evidence.json、action-execution.json。
- 必须完全相同：有效性、分数和评分细项、tick、动作执行记录、证据里的整数 / 布尔 / 文字。
- 证据里如果是一个文件（PR5 等），路径和校验和本来就会不同：jsonl 轨迹比帧数和末帧（不比接触力），别的只比文件名。
- 小数（位姿、关节）：server 和官方的最大差有上限，取 1e-3 和“两次官方之间最大差的 2 倍”里大的那个。
  官方两次之间超过 1e-2 就算没法判断。角度统一按弧度比。这几个数是我们自己定的，不是官方规定。
- 录像只报告平均差，不参与判定。
退出码：0 一致；1 不一致；2 官方自己两次就不一致，没法判断。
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
    values = {"有效": result["infra_valid"], "分数": result["score"], "tick": result["ticks"]}
    values.update({"动作." + name: value for name, value in leaves(read("action-execution.json"))})
    values.update({"评分." + name: value for name, value in leaves(read("score.json"))})
    values.update({"证据." + name: value for name, value in leaves(open_traces(read("evidence.json"), folder))})
    if (folder / "robot-receipt.json").is_file():
        final = read("robot-receipt.json").get("motion_readback", {}).get("final", {})
        values.update({"末态关节." + name: value for name, value in leaves(final.get("positions", {}))})
    return {"folder": str(folder), "termination": result["termination"], "values": values}


def difference(a, b):
    """(items that must match but do not, largest difference between two floats)"""
    missing, exact, worst = "缺", [], (0., "")
    for name in sorted(set(a["values"]) | set(b["values"])):
        x, y = a["values"].get(name, missing), b["values"].get(name, missing)
        if type(x) is float and type(y) is float and name != "分数":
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
        return f"没比（{type(error).__name__}）"
    if x is None or y is None:
        return "没比（缺 head.mp4）"
    n = min(len(x), len(y))
    per_frame = abs(x[:n] - y[:n]).mean(axis=(1, 2))
    return f"{len(x)} / {len(y)} 帧，平均差 {per_frame.mean():.2f}，最差一帧 {per_frame.max():.2f}（0~255）"


def describe(title, a, b):
    exact, worst = difference(a, b)
    print(f"\n{title}")
    print(f"  结束方式  {a['termination']} / {b['termination']}")
    print(f"  必须相同的项  {'全部相同' if not exact else f'有 {len(exact)} 项不同'}")
    for name, x, y in exact[:10]:
        print(f"    {name}: {x} / {y}")
    print(f"  小数最大差  {worst[0]:.3g}  {worst[1]}")
    print(f"  录像  {video_text(a, b)}")
    return exact, worst


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--official", action="append", required=True)
    parser.add_argument("--served", required=True)
    parser.add_argument("--report")
    args = parser.parse_args(argv)
    official, served = [load(path) for path in args.official[:2]], load(args.served)
    for name, run in [*((f"官方{i + 1}", r) for i, r in enumerate(official)), ("server", served)]:
        print(f"{name}: 有效 {run['values']['有效']}  分数 {run['values']['分数']}  tick {run['values']['tick']}  {run['folder']}")
    limit, base = FLOOR, None
    if len(official) == 2:
        base = describe("官方1 对 官方2（环境自己的波动）", *official)
        limit = max(FLOOR, 2 * base[1][0])
    exact, worst = describe("官方1 对 server", official[0], served)
    usable = all(run["values"]["有效"] is True for run in official)
    if not usable or base and (base[0] or base[1][0] > CEILING):
        verdict, code = "没法判断：官方回放自己无效，或者两次之间就不一致", 2
    elif exact or worst[0] > limit:
        verdict, code = f"不一致（小数上限 {limit:.3g}）", 1
    else:
        verdict, code = f"一致（小数上限 {limit:.3g}）", 0
    print(f"\n结论：{verdict}")
    if args.report:
        Path(args.report).write_text(json.dumps({
            "verdict": verdict, "exit": code, "limit": limit, "different": [list(map(str, row)) for row in exact],
            "max_float_difference": worst, "official_pair": base and {"different": len(base[0]), "max_float_difference": base[1]},
            "runs": [{k: r[k] for k in ("folder", "termination")} | {"score": r["values"]["分数"], "ticks": r["values"]["tick"]}
                     for r in (*official, served)]}, indent=2, ensure_ascii=False) + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
