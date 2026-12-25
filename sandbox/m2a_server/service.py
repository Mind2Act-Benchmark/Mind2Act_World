"""Device HTTP service bridging /spec, /devices.tar.gz, /camera/*, and /robot/* to ActionPort."""
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

from .port import TICKS_PER_ROW, action_from_row
from .protocol import (
    CAMERAS,
    DEVICE_FILES,
    BadRequest,
    check_joints,
    expand_trajectory_rows,
    public_spec,
)

DEFAULT_DEVICES_DIR = Path(__file__).resolve().parent / "devices"


class Conflict(Exception):
    """Well-formed request that cannot be fulfilled in the current state."""

    def __init__(self, code, message, *, done=False):
        self.code = code
        self.done = done
        super().__init__(message)


def load_device_bundle(devices_dir=None):
    """Load the static allowlist of public device files and build a deterministic tar.gz."""
    root = Path(devices_dir) if devices_dir is not None else DEFAULT_DEVICES_DIR
    resolved_root = root.resolve()
    manifest_files = []
    tar_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=tar_buf, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as archive:
            for rel in DEVICE_FILES:
                candidate = root / rel
                if not candidate.is_file() or candidate.is_symlink():
                    raise FileNotFoundError(f"missing public device file: {candidate}")
                resolved = candidate.resolve()
                if not resolved.is_relative_to(resolved_root):
                    raise ValueError(f"device file escapes root: {rel}")
                raw = resolved.read_bytes()
                manifest_files.append({
                    "path": rel,
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                })
                info = tarfile.TarInfo(name=rel)
                info.size = len(raw)
                info.mode = 0o644
                info.mtime = 0
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                archive.addfile(info, io.BytesIO(raw))
    archive_bytes = tar_buf.getvalue()
    manifest = {
        "archive": "/devices.tar.gz",
        "archive_bytes": len(archive_bytes),
        "archive_sha256": hashlib.sha256(archive_bytes).hexdigest(),
        "files": manifest_files,
    }
    return {"manifest": manifest, "archive": archive_bytes}


def encode_png(image):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


class Service:
    """Episode device API invoked from HTTP handler threads."""

    def __init__(
        self,
        port,
        *,
        pose_reader,
        camera_calibration_reader=None,
        devices_dir=None,
        allow_joints=False,
        journal=None,
        log=lambda text: None,
    ):
        self.port = port
        self.pose_reader = pose_reader
        self.camera_calibration_reader = camera_calibration_reader
        self._devices = load_device_bundle(devices_dir)
        self.allow_joints = allow_joints
        self.journal = journal or (lambda kind, data: None)
        self.log = log
        self._running = False
        self._held_targets = None
        self._png_cache = (None, None)

    def ready(self):
        with self.port.cv:
            return self.port.observation is not None

    def _state_dict(self, obs):
        base_poses, ee_poses = self.pose_reader(obs)
        held = self._held_targets
        left_arm = [float(v) for v in obs.left_arm]
        right_arm = [float(v) for v in obs.right_arm]
        left_gripper = float(obs.left_gripper)
        right_gripper = float(obs.right_gripper)
        return {
            "left_arm": left_arm,
            "right_arm": right_arm,
            "left_gripper": left_gripper,
            "right_gripper": right_gripper,
            "left_base_pose": [float(v) for v in base_poses["left"]],
            "right_base_pose": [float(v) for v in base_poses["right"]],
            "left_ee_pose": [float(v) for v in ee_poses["left"]],
            "right_ee_pose": [float(v) for v in ee_poses["right"]],
            "left_command": list(held[:6]) if held is not None else list(left_arm),
            "right_command": list(held[7:13]) if held is not None else list(right_arm),
            "left_gripper_command": float(held[6]) if held is not None else left_gripper,
            "right_gripper_command": float(held[13]) if held is not None else right_gripper,
        }

    def spec(self):
        with self.port.cv:
            obs = self.port.observation
            if obs is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            calibration = self.camera_calibration_reader(obs) if self.camera_calibration_reader is not None else None
            return public_spec(
                instruction=getattr(obs, "instruction", None),
                camera_calibration=calibration,
                devices=self._devices["manifest"],
            )

    def devices_archive(self):
        with self.port.cv:
            if self.port.observation is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
        return self._devices["archive"], "application/gzip"

    def state(self):
        with self.port.cv:
            if self.port.observation is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            return self._state_dict(self.port.observation)

    def camera(self, name):
        if name not in CAMERAS:
            raise BadRequest("unknown camera: " + name)
        with self.port.cv:
            obs = self.port.observation
            if obs is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            if self._png_cache[0] is not obs:
                self._png_cache = (obs, {k: encode_png(v) for k, v in obs.rgb.items()})
            raw = self._png_cache[1].get(name)
            if raw is None:
                raise Conflict("unavailable", f"camera {name} is unavailable")
            return raw

    def _run_rows(self, kind, body, builder):
        with self.port.cv:
            if self.port.observation is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            if self._running:
                raise Conflict("busy", "another action is running")
            if self.port.ended or not self.port.waiting:
                if self.port.ended:
                    raise Conflict("ended", "The episode has ended.", done=True)
                raise Conflict("busy", "simulator is not ready for an action")
            cur_state = self._state_dict(self.port.observation)
            rows = builder(body, cur_state, self._held_targets)
            self._running = True
            before = self.port.executed_ticks
            self.journal("requested", {"type": kind, "rows": len(rows)})
        try:
            action_rows = [(action_from_row(r), TICKS_PER_ROW) for r in rows]
            with self.port.cv:
                if self.port.ended or not self.port.waiting:
                    self.port.wait_parked()
                    raise Conflict("ended", "The episode has ended.", done=True)
                self._held_targets = list(rows[-1])
                self.port.submit(action_rows)
                self.port.wait_parked()
                executed = self.port.executed_ticks - before
                reply = self._state_dict(self.port.observation)
                self.journal("completed", {
                    "type": kind,
                    "executed_ticks": executed,
                    "tick": self.port.executed_ticks,
                    "done": self.port.ended,
                })
                return reply
        finally:
            with self.port.cv:
                self._running = False
                self.port.touch()

    def trajectory(self, body):
        return self._run_rows("trajectory", body, expand_trajectory_rows)

    def joints(self, body):
        return self._run_rows(
            "joints",
            body,
            lambda payload, _state, _held: check_joints(payload, allow_joints=self.allow_joints),
        )
