#!/usr/bin/env python3
"""Turn one demonstration into the action file m2a joints takes. Reading and conversion use the official H5Replay.

    python harbor/tools/h5_to_rows.py <episode.hdf5> <replay metadata.json> <output rows.json> [expected sha256]

At most MAX_ROWS rows, the server's protocol.MAX_JOINT_ROWS; the whole episode must be sent at once.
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
            raise SystemExit("the demonstration is not 120 Hz physics / 30 Hz control")
        if replay.rows > MAX_ROWS:
            raise SystemExit(f"the demonstration has {replay.rows} rows, more than the {MAX_ROWS} one request takes")
        actions = [replay._action_at(index) for index in range(replay.rows)]
    finally:
        replay.close()
    rows = [[*a.left_arm, a.left_gripper, *a.right_arm, a.right_gripper] for a in actions]
    Path(output).write_text(json.dumps(rows, allow_nan=False))
    print(f"{len(rows)} rows, {len(rows) * 4} ticks -> {output}")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    main(*sys.argv[1:])
