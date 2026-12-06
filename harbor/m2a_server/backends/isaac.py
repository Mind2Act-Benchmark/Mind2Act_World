"""Isaac Sim backend: the setup half of the official worker.

Follows mind2act_eval.internal._worker up to run_episode, minus its command
line, policy adapter, parent process and sealing. Everything that defines the
benchmark (assets, scene, robot, scoring) is the installed official package.
How the process is launched (GPU, caches, EULA) belongs to the container or script.

move_eef is on when the backend config has "planner" (an object; every key optional):

    robot_dir           cuRobo's robot/x5_v2 (X5A.urdf, meshes, curobo_tmp.yml); default /opt/curobo/robot/x5_v2
    table_prim          prim whose top face is the table; default /World/Worktable
    table_height_world  only when the stage has no such prim
    base_origins        {left: [x, y, z], right: [x, y, z]}. Only for the bounds published to the agent;
                        the default is the RoboDojo rig, and the stage must agree with it within 1 cm.
    timeout_s, start_s  planner request timeout, wait for the planner to start; 120, 300

The arm mounts and the table height are read from the stage once it is open. The planner
itself is cuRobo in a process of its own (planner_service.py), started here and gone when
this process is gone.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from mind2act_eval import internal
from mind2act_eval.budgets import task_policy_limits
from mind2act_eval.contracts import BuildContext

from .. import agent_text
from ..eef_pose import orientation_error_deg
from ..motion import EefMotion
from ..protocol import MAX_WAIT_TICKS

ROBOT_ROOTS = {"left": "/World/RobotLeft", "right": "/World/RobotRight"}
ROBODOJO_BASE_ORIGINS = {"left": (-0.3, -0.45, 0.765), "right": (0.3, -0.45, 0.765)}
PLANNER_DEFAULTS = {"robot_dir": "/opt/curobo/robot/x5_v2", "table_prim": "/World/Worktable",
                    "timeout_s": 120., "start_s": 300.}


class PlannerClient:
    """The official RemotePlanner, once the service has written its ready.json."""

    def __init__(self, ready, process, timeout_s, start_s):
        self._ready, self._process, self._timeout, self._start = Path(ready), process, timeout_s, start_s
        self._remote = None

    def __call__(self, **request):
        if self._remote is None:
            from mind2act_eval.adapters.roboprobe.planner import RemotePlanner
            self._remote = RemotePlanner(self._url(), self._timeout)
        return self._remote(**request)

    def _url(self):
        deadline = time.monotonic() + self._start
        while not self._ready.exists():
            code = self._process.poll()
            if code is not None:
                raise RuntimeError(f"planner service exited with code {code}")
            if time.monotonic() > deadline:
                raise RuntimeError("planner service is not ready")
            time.sleep(0.2)
        return json.loads(self._ready.read_text())["url"]


def station_geometry(stage, table_prim):
    """Arm mounts (xyz + wxyz) and the table top's height in the world, read from the stage."""
    from pxr import Gf, Usd, UsdGeom
    if UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
        raise ValueError("the stage is not in metres")
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mounts = {}
    for arm, path in ROBOT_ROOTS.items():
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError("robot root is missing from the stage: " + path)
        pose = Gf.Transform(cache.GetLocalToWorldTransform(prim))
        position, rotation = pose.GetTranslation(), pose.GetRotation().GetQuat()
        mounts[arm] = [position[0], position[1], position[2], rotation.GetReal(), *rotation.GetImaginary()]
    prim = stage.GetPrimAtPath(table_prim)
    if not prim:
        return mounts, None
    top = UsdGeom.Boundable(prim).ComputeWorldBound(Usd.TimeCode.Default(), UsdGeom.Tokens.default_)
    return mounts, float(top.ComputeAlignedBox().GetMax()[2])


class IsaacBackend:
    planner = None
    public = {"robot": "Two ARX X5 arms, six joints and one parallel gripper each."}

    def __init__(self, *, spec, asset_root, planner=None):
        """Read the spec, which also runs the official layout check, and fix the simulated-time
        budget at the official agent allowance for this task and difficulty."""
        self.spec = internal.read_spec(spec)
        self.public = {**self.public, "task_id": self.spec.task_id, "difficulty": self.spec.difficulty}
        self.inputs = SimpleNamespace(spec=str(Path(spec).resolve()), asset_root=str(Path(asset_root).resolve()),
                                      variation_manifest=None)
        self.physics_ticks = task_policy_limits(self.spec, "agent")[0]["physics_ticks"]
        self._planner_options, self._base_origins = None, {}
        if planner is not None:
            if not isinstance(planner, dict) or set(planner) - {*PLANNER_DEFAULTS, "table_height_world", "base_origins"}:
                raise ValueError("planner options are: " + ", ".join(sorted([*PLANNER_DEFAULTS, "table_height_world", "base_origins"])))
            self._planner_options = {**PLANNER_DEFAULTS, **planner}
            self._base_origins = {arm: np.asarray([float(value) for value in planner.get("base_origins", ROBODOJO_BASE_ORIGINS)[arm]])
                                  for arm in ROBOT_ROOTS}
            self.planner = EefMotion({arm: tuple(origin) for arm, origin in self._base_origins.items()})

    def prepare(self, output):
        """Start Isaac and return what run_episode needs. Main thread only; slow.

        Assets are resolved before Isaac starts, so that a missing one fails early. The simulator
        gets the one visible GPU, the index the launcher picked, and observes the wrist cameras
        even in layouts that list only the head camera. It reads sys.argv, so the server's own
        options are hidden from it while it is built. The planner service starts while the scene
        is opened, so that both load at once.
        """
        from mind2act_eval.robot import X5Robot
        from mind2act_eval.runner import write_json
        from mind2act_eval.runtime_release import validate_release_inputs
        from mind2act_eval.sim import IsaacSimulator
        from mind2act_eval.sim.material_closure import configure_mdl_search, verify_native_mdl_search
        from mind2act_eval.sim.station_deployment import prepare_open_station
        from mind2act_eval.tasks.catalog import load_task

        spec = self.spec
        validate_release_inputs(spec, self.inputs)
        assets = internal._episode_assets(spec, self.inputs)
        x5_path = assets.resolve("x5")
        has_station = "station" in spec.assets
        if has_station:
            assets.resolve("station")

        materials = None
        material_ids = internal._material_search_asset_ids(spec)
        if material_ids:
            materials = configure_mdl_search(assets, material_ids)
        if spec.variation.mode == "random":
            from mind2act_eval.variations import configure_material_search
            materials = configure_material_search(spec, assets, material_ids) or materials

        argv, sys.argv = sys.argv, sys.argv[:1]
        try:
            sim = IsaacSimulator(spec.clock, output, physical_gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]),
                                 cameras=spec.config.get("cameras"), ffmpeg=spec.config.get("ffmpeg", "ffmpeg"),
                                 observe_wrist_cameras=True)
        finally:
            sys.argv = argv
        if materials is not None:
            write_json(output / "material-resolver.json", verify_native_mdl_search(materials))
        robot = X5Robot(rgb_reader=sim.rgb, usd_path=x5_path, rest=spec.config.get("robot_rest"),
                        physics_hz=spec.clock.physics_hz)
        if has_station:
            sim.open_stage(prepare_open_station(spec, assets, output))
        if self.planner is not None:
            self._start_planner(sim.stage, Path(output).parent)
        return spec, load_task(spec.task_id), BuildContext(sim, robot, assets, output)

    def _start_planner(self, stage, server_output):
        """Read the mounts and the table top from the stage, render the official texts for them,
        start the planner service, and attach kinematics and client to the planner.

        The bounds published to the agent are a box around each base origin, so the stage must
        agree with those origins within 1 cm. The service runs under the bare interpreter, which
        is enough for torch and cuRobo, with this process's environment minus LD_PRELOAD.
        """
        options = self._planner_options
        mounts, height = station_geometry(stage, options["table_prim"])
        if height is None:
            if "table_height_world" not in options:
                raise ValueError(f"the stage has no {options['table_prim']}: give planner.table_height_world")
            height = float(options["table_height_world"])
        for arm in ROBOT_ROOTS:
            origin = np.asarray(mounts[arm][:3])
            if np.linalg.norm(origin - self._base_origins[arm]) > 0.01:
                raise ValueError(f"the {arm} arm is mounted at {origin.round(4).tolist()}, not "
                                 f"{self._base_origins[arm].tolist()}: give planner.base_origins")
        self.planner.texts = agent_text.render(self.planner.bounds, self.planner.max_duration_s, mounts, height,
                                               wait_ticks=(1, MAX_WAIT_TICKS))
        folder = server_output / "planner"
        folder.mkdir()
        (folder / "public-config.json").write_text(json.dumps({"mounts": mounts, "table_height_world": height}, indent=2) + "\n")
        robot_dir = Path(options["robot_dir"])
        service = folder / "service"
        with (folder / "service.log").open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "m2a_server.planner_service", "--robot-dir", str(robot_dir),
                 "--public-config", str(folder / "public-config.json"), "--output", str(service),
                 "--port", "0", "--parent-pid", str(os.getpid())],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd="/tmp",
                env={name: value for name, value in os.environ.items() if name != "LD_PRELOAD"})
        from mind2act_eval.adapters.roboprobe.kinematics import X5Kinematics
        self.planner.attach(X5Kinematics(robot_dir / "X5A.urdf", mounts, strict=True),
                            PlannerClient(service / "ready.json", process, options["timeout_s"], options["start_s"]))
        self.planner.verifier = lambda observation: self._check_flange(stage, server_output, observation)

    def _check_flange(self, stage, server_output, observation):
        """Forward kinematics against the simulator's link6, once, on the first observation.

        The first observation is taken after reset, when the simulator has just published the
        link transforms, so the stage is current here and need not be afterwards.
        """
        from mind2act_eval.runner import write_json
        from pxr import Gf, Usd, UsdGeom
        receipt = {"tick": observation.tick}
        try:
            cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            for arm, root in ROBOT_ROOTS.items():
                pose = Gf.Transform(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root + "/Asset/link6")))
                position, rotation = pose.GetTranslation(), pose.GetRotation().GetQuat()
                simulated = np.array([position[0], position[1], position[2], rotation.GetReal(), *rotation.GetImaginary()])
                forward = np.asarray(self.planner.kinematics.flange_pose(arm, getattr(observation, arm + "_arm")))
                receipt[arm] = {"position_error_m": float(np.linalg.norm(simulated[:3] - forward[:3])),
                                "orientation_error_deg": float(orientation_error_deg(simulated[3:], forward[3:]))}
        except Exception as error:
            receipt["error"] = f"{type(error).__name__}: {error}"
        write_json(server_output / "planner-check.json", receipt)
        print("m2a: flange from the stage against forward kinematics " + json.dumps(receipt), flush=True)


def create(config):
    return IsaacBackend(**config)
