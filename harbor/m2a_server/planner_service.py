"""cuRobo behind the official planner protocol, as its own process on 127.0.0.1.

    python -m m2a_server.planner_service --robot-dir <cuRobo robot dir> --public-config <json> \\
        --output <new dir> [--port 0] [--parent-pid N]

Request and reply are those of the official planner service
(mind2act_eval/adapters/roboprobe/planner_service.py):

    {"arm": "left" | "right", "q": [6 joint radians], "target_pose": [x, y, z, qw, qx, qy, qz]}
    {"status": "Success", "position": [[6 radians] ...], "velocity": [[6] ...]}
    {"status": "Fail"}                       the pose cannot be reached
    {"status": "Error", "error_type": "..."} the planner itself broke

The public config holds the two arm mounts and the table height in the world, as there.

It differs from the official service in one thing: the robot description is cuRobo's own X5
files (robot/x5_v2: the same URDF and meshes, its own curobo_tmp.yml) instead of the two files
Mind2Act pins, which are not public. The planning itself is RoboDojo's CuroboPlanner.plan_path
(f57e1633) call for call, minus the batch planner and the IK solver a single arm never uses:
one table cuboid, robot self-collision with the fixed base excluded, 32 IK seeds, 4 TrajOpt
seeds, 5 attempts, interpolation every 4 ms.
"""
import argparse
import copy
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.metadata
import json
import math
import os
from pathlib import Path
import threading
import time

import numpy as np

from . import eef_pose

ACTIVE_JOINTS = [f"joint{index}" for index in range(1, 7)]
CS_SPACE_KEYS = {"joint_names", "default_joint_position", "cspace_distance_weight", "null_space_weight",
                 "null_space_maximum_distance", "max_acceleration", "max_jerk", "velocity_scale",
                 "acceleration_scale", "jerk_scale", "position_limit_clip"}
KINEMATICS_KEYS = {"format_version", "base_link", "tool_frames", "collision_link_names", "collision_spheres",
                   "collision_sphere_buffer", "extra_collision_spheres", "self_collision_ignore",
                   "self_collision_buffer", "asset_root_path", "mesh_link_names", "lock_joints", "extra_links",
                   "cspace", "urdf_path", "use_global_cumul", "grasp_contact_link_names"}


def robot_config(kinematics, robot_dir, table_height):
    """cuRobo's kinematics file as RoboDojo's CuroboPlanner reads it, plus its table cuboid.

    table_height is the table top in the robot's base frame. The cuboid is 5 cm thick, so its
    centre sits 2.5 cm below the top. The mounted base's spheres intersect the tabletop, so the
    fixed base leaves the collision links; every moving link stays.
    """
    kinematics = copy.deepcopy(kinematics)
    kinematics["tool_frames"] = list(kinematics.get("tool_frames") or [kinematics["ee_link"]])
    kinematics["format_version"] = 2.0
    cspace = copy.deepcopy(kinematics.get("cspace", {}))
    if "default_joint_position" not in cspace and "retract_config" in cspace:
        cspace["default_joint_position"] = cspace["retract_config"]
    cspace.pop("retract_config", None)
    cspace = {key: value for key, value in cspace.items() if key in CS_SPACE_KEYS}
    cspace.setdefault("joint_names", list(ACTIVE_JOINTS))
    cspace.setdefault("default_joint_position", [0.0] * len(cspace["joint_names"]))
    kinematics["cspace"] = cspace
    kinematics = {key: value for key, value in kinematics.items() if key in KINEMATICS_KEYS}
    kinematics["collision_link_names"] = [name for name in kinematics["collision_link_names"]
                                          if name != kinematics["base_link"]]
    kinematics["urdf_path"] = str(robot_dir / "X5A.urdf")
    kinematics["asset_root_path"] = str(robot_dir)
    robot = {"robot_cfg": {"kinematics": kinematics}, "load_dynamics": False}
    scene = {"cuboid": {"table": {"dims": [3.0, 3.0, 0.05],
                                  "pose": [0.0, 0.0, float(table_height) - 0.025, 1.0, 0.0, 0.0, 0.0]}}}
    return robot, scene, cspace


class Engine:
    """plan_path of RoboDojo's CuroboPlanner, with the robot's origin pose at the identity.

    Joints that are not active (the fingers) take the file's default position as their start.
    """

    def __init__(self, robot_dir, mounts, table_height, dt):
        import torch
        import yaml

        import curobo.runtime as curobo_runtime

        curobo_runtime.cuda_graph_reset = True
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

        self._torch, self._GoalToolPose, self._JointState, self._Pose = torch, GoalToolPose, JointState, Pose
        self.mounts = {arm: np.asarray(pose, dtype=np.float64) for arm, pose in mounts.items()}
        kinematics = yaml.safe_load((robot_dir / "curobo_tmp.yml").read_text())["kinematics"]
        robot, scene, cspace = robot_config(kinematics, robot_dir, table_height)
        device = DeviceCfg()
        config = MotionPlannerCfg.create(robot=robot, scene_model=scene, device_cfg=device, num_ik_seeds=32,
                                         num_trajopt_seeds=4, self_collision_check=True, use_cuda_graph=True,
                                         max_batch_size=1, multi_env=False, max_goalset=1)
        config.trajopt_solver_config.interpolation_dt = float(dt)
        config.graph_planner_config = None
        self._device = device.device
        self.planner = MotionPlanner(config)
        self.planner.warmup(enable_graph=False, num_warmup_iterations=5)
        self.joint_names = list(self.planner.joint_names)
        self.tool_frame = list(self.planner.tool_frames)[0]
        self._start = np.zeros(len(self.joint_names), dtype=np.float32)
        for index, name in enumerate(self.joint_names):
            if name in cspace["joint_names"]:
                self._start[index] = cspace["default_joint_position"][cspace["joint_names"].index(name)]
        self._active = [self.joint_names.index(name) for name in ACTIVE_JOINTS]

    def plan(self, arm, joints, target_pose):
        """Joint path of one arm to a flange pose in the world, or None when refused."""
        torch = self._torch
        mount = self.mounts[arm]
        inverse = eef_pose.quat_conjugate(mount[3:])
        position = eef_pose.quat_to_matrix(inverse) @ (target_pose[:3] - mount[:3])
        quaternion = eef_pose.quat_multiply(inverse, target_pose[3:])
        goal = self._GoalToolPose.from_poses(
            {self.tool_frame: self._Pose(
                position=torch.as_tensor(position, dtype=torch.float32, device=self._device).reshape(1, 3),
                quaternion=torch.as_tensor(quaternion, dtype=torch.float32, device=self._device).reshape(1, 4))},
            ordered_tool_frames=[self.tool_frame], num_goalset=1)
        start = self._start.copy()
        start[self._active] = joints
        state = self._JointState.from_position(
            torch.as_tensor(start, dtype=torch.float32, device=self._device).reshape(1, -1),
            joint_names=self.joint_names)
        result = self.planner.plan_pose(goal_tool_poses=goal, current_state=state, max_attempts=5,
                                        enable_graph_attempt=5)
        if result is None or not bool(result.success.any().item()):
            return None
        trajectory = result.get_interpolated_plan()
        columns = [list(trajectory.joint_names).index(name) for name in ACTIVE_JOINTS]
        reply = {"status": "Success"}
        for key in ("position", "velocity"):
            array = getattr(trajectory, key).detach().cpu().numpy()
            while array.ndim > 2:
                array = array[0]
            reply[key] = array[:, columns].tolist()
        return reply


def _reject_constant(name):
    raise ValueError(f"{name} is not a number a planner request may hold")


def check_public_config(config):
    if not isinstance(config, dict) or set(config) != {"mounts", "table_height_world"} or set(config["mounts"]) != set(eef_pose.ARMS):
        raise ValueError("public config needs exactly mounts {left, right} and table_height_world")
    mounts = {}
    for arm, pose in config["mounts"].items():
        pose = np.asarray(pose, dtype=float)
        if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6:
            raise ValueError("a mount is xyz and a unit wxyz quaternion: " + arm)
        mounts[arm] = pose.tolist()
    height = config["table_height_world"]
    if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height):
        raise ValueError("table_height_world must be a finite number")
    if mounts["left"][2] != mounts["right"][2]:
        raise ValueError("both arms must be mounted at the same height: the table is modelled once")
    return mounts, float(height)


def serve(robot_dir, config, output, port=0, parent_pid=None, dt=0.004):
    """Start the planner, write ready.json, then answer requests until killed.

    With ``parent_pid`` the process also ends by itself once the parent is gone: the server exits
    with os._exit and may crash, so nobody would be left to stop it.
    """
    output = Path(output)
    mounts, height = check_public_config(config)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    engine = Engine(robot_dir, mounts, height - mounts["left"][2], dt)

    class Handler(BaseHTTPRequestHandler):
        timeout = 300

        def log_message(self, *args):
            pass

        def do_POST(self):
            began, request = time.monotonic(), None
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 65536:
                    raise ValueError("invalid planner request length")
                request = json.loads(self.rfile.read(size), parse_constant=_reject_constant)
                if (not isinstance(request, dict) or set(request) != {"arm", "q", "target_pose"}
                        or request["arm"] not in mounts):
                    raise ValueError("a request is exactly arm, q and target_pose")
                joints = np.asarray(request["q"], dtype=float)
                target = np.asarray(request["target_pose"], dtype=float)
                if joints.shape != (6,) or target.shape != (7,) or not np.isfinite(np.r_[joints, target]).all():
                    raise ValueError("q needs six and target_pose seven finite numbers")
                result = engine.plan(request["arm"], joints, target) or {"status": "Fail"}
            except Exception as error:
                result = {"status": "Error", "error_type": type(error).__name__}
            with (output / "requests.jsonl").open("a") as stream:
                stream.write(json.dumps({"request": request, "result": result,
                                         "wall_s": time.monotonic() - began}, allow_nan=False) + "\n")
            raw = json.dumps(result, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(("127.0.0.1", port), Handler)
    try:
        version = importlib.metadata.version("nvidia-curobo")
    except importlib.metadata.PackageNotFoundError:
        version = None
    ready = {"url": f"http://127.0.0.1:{server.server_port}", "pid": os.getpid(),
             "robot_dir": str(robot_dir), "curobo_version": version,
             "robot_sha256": {name: hashlib.sha256((robot_dir / name).read_bytes()).hexdigest()
                              for name in ("curobo_tmp.yml", "X5A.urdf")},
             "mounts": mounts, "table_height_world": height, "interpolation_dt": dt,
             "start_s": round(time.monotonic() - started, 3)}
    (output / "ready.json").write_text(json.dumps(ready, indent=2) + "\n")
    print(json.dumps(ready), flush=True)
    if parent_pid is not None:
        def watch():
            while os.getppid() == parent_pid:
                time.sleep(0.5)
            os._exit(0)

        threading.Thread(target=watch, daemon=True).start()
    server.serve_forever()


def main(argv=None):
    parser = argparse.ArgumentParser(description="cuRobo planner on 127.0.0.1 for move_eef")
    parser.add_argument("--robot-dir", required=True, help="cuRobo's robot/x5_v2")
    parser.add_argument("--public-config", required=True, help="JSON with mounts and table_height_world")
    parser.add_argument("--output", required=True, help="new directory for ready.json and requests.jsonl")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--parent-pid", type=int, help="exit when this process is gone")
    parser.add_argument("--dt", type=float, default=0.004, help="interpolation step of the joint path in s")
    args = parser.parse_args(argv)
    serve(Path(args.robot_dir).resolve(strict=True), json.loads(Path(args.public_config).read_text()),
          args.output, args.port, args.parent_pid, args.dt)


if __name__ == "__main__":
    main()
