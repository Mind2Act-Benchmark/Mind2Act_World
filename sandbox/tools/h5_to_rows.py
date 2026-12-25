#!/usr/bin/env python3
"""把一条示教转成 m2a joints 用的动作文件。读取和换算都用官方的 H5Replay。

    python tools/h5_to_rows.py <episode.hdf5> <回放元数据.json> <输出 rows.json> [期望的 sha256]

最多 MAX_ROWS 行，和 server 的 protocol.MAX_JOINT_ROWS 一致；整条要一次发完。
"""
import json
from pathlib import Path
import sys

from mind2act_eval.replay import H5Replay, ReplayMetadata

MAX_ROWS = 4096


def main(h5, metadata, output, sha256=None):
    replay = H5Replay(Path(h5), ReplayMetadata(**json.loads(Path(metadata).read_text())), expected_sha256=sha256)
    try:
        clock = replay.metadata.clock
        if (clock.physics_hz, clock.control_hz) != (120, 30):
            raise SystemExit("示教不是 120Hz 物理 / 30Hz 控制")
        if replay.rows > MAX_ROWS:
            raise SystemExit(f"示教有 {replay.rows} 行，超过一次能发的 {MAX_ROWS} 行")
        actions = [replay._action_at(index) for index in range(replay.rows)]
    finally:
        replay.close()
    rows = [[*a.left_arm, a.left_gripper, *a.right_arm, a.right_gripper] for a in actions]
    Path(output).write_text(json.dumps(rows, allow_nan=False))
    print(f"{len(rows)} 行，{len(rows) * 4} tick -> {output}")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
