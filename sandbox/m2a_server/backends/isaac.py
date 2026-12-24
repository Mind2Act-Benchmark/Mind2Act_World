"""Isaac Sim backend: official mind2act_eval setup without cuRobo.

Follows mind2act_eval.internal._worker up to run_episode, minus its command line,
policy adapter, parent process, and sealing. Everything that defines the benchmark
(assets, scene, robot, physics, scoring) comes from the installed official package.
"""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from mind2act_eval import internal
from mind2act_eval.budgets import task_policy_limits
from mind2act_eval.contracts import BuildContext

from ..protocol import (
    CAMERA_RESOLUTION,
    CAMERAS,
    cam2world_gl_to_cv,
    extrinsic_cv_from_cam2world_gl,
    intrinsic_matrix,
    invert_se3,
    matmul4,
    pose7_to_matrix,
)

ROBOT_ROOTS = {"left": "/World/RobotLeft", "right": "/World/RobotRight"}
FLANGE_SUFFIX = "/Asset/link6"
DEFAULT_CAMERA_PATHS = {
    "head": "/World/HeadCamera",
    "left_wrist": "/World/RobotLeft/Asset/camera/PhysCoWristCamera",
    "right_wrist": "/World/RobotRight/Asset/camera/PhysCoWristCamera",
}
WRIST_ARMS = {"left_wrist": "left", "right_wrist": "right"}
IDENTITY_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]


def _prim_pose7(stage, path):
    """World [x, y, z, qw, qx, qy, qz] of a USD prim, or identity if absent."""
    from pxr import Gf, Usd, UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return list(IDENTITY_POSE)
    pose = Gf.Transform(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim))
    position = pose.GetTranslation()
    rotation = pose.GetRotation().GetQuat()
    return [
        float(position[0]),
        float(position[1]),
        float(position[2]),
        float(rotation.GetReal()),
        *[float(v) for v in rotation.GetImaginary()],
    ]


def _camera_intrinsic_cv(stage, path, resolution):
    """Read the 3x3 OpenCV pinhole intrinsic matrix from a USD camera prim."""
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return None
    camera = UsdGeom.Camera(prim)
    focal_length = camera.GetFocalLengthAttr().Get()
    horizontal_aperture = camera.GetHorizontalApertureAttr().Get()
    if not focal_length or not horizontal_aperture:
        return None
    vertical_aperture = camera.GetVerticalApertureAttr().Get()
    h_offset = camera.GetHorizontalApertureOffsetAttr().Get() or 0.0
    v_offset = camera.GetVerticalApertureOffsetAttr().Get() or 0.0
    return intrinsic_matrix(
        resolution[0],
        resolution[1],
        focal_length,
        horizontal_aperture,
        vertical_aperture=vertical_aperture,
        horizontal_offset=h_offset,
        vertical_offset=v_offset,
    )


class IsaacBackend:
    """Zero-cuRobo Isaac Sim backend exposing live poses and camera calibration."""

    public = {"robot": "Two ARX X5 arms, six joints and one parallel gripper each."}

    def __init__(self, *, spec, asset_root, variation_manifest=None):
        """Read the official layout spec and fix the simulated-time budget."""
        self.spec = internal.read_spec(spec)
        self.public = {**self.public, "task_id": self.spec.task_id, "difficulty": self.spec.difficulty}
        self.inputs = SimpleNamespace(
            spec=str(Path(spec).resolve()),
            asset_root=str(Path(asset_root).resolve()),
            variation_manifest=variation_manifest,
        )
        limits, budget_source = task_policy_limits(self.spec, "coding_agent")
        self.physics_ticks = limits["physics_ticks"]
        self.policy_kind = "coding_agent"
        self.budget_version = budget_source["budget_version"]
        self.policy_wall_s = limits["wall_s"]
        self.budget_source = budget_source
        self._sim = None

    def poses(self, _obs):
        """Measured world base and flange (link6) poses for left and right arms."""
        stage = getattr(self._sim, "stage", None)
        if stage is None:
            empty = {"left": list(IDENTITY_POSE), "right": list(IDENTITY_POSE)}
            return empty, dict(empty)
        base = {arm: _prim_pose7(stage, root) for arm, root in ROBOT_ROOTS.items()}
        ee = {arm: _prim_pose7(stage, root + FLANGE_SUFFIX) for arm, root in ROBOT_ROOTS.items()}
        return base, ee

    def camera_calibration(self, _obs=None):
        """Hardware intrinsics, live extrinsics, and mount metadata for all cameras."""
        stage = getattr(self._sim, "stage", None)
        if stage is None:
            return {}
        configs = getattr(self._sim, "_camera_config", None) or {}
        calibration = {}
        for name in CAMERAS:
            cfg = configs.get(name) or {}
            path = cfg.get("path") or DEFAULT_CAMERA_PATHS[name]
            resolution = [int(v) for v in cfg.get("resolution", CAMERA_RESOLUTION)]
            intrinsic = _camera_intrinsic_cv(stage, path, resolution)
            if intrinsic is None:
                continue
            cam2world_gl = pose7_to_matrix(_prim_pose7(stage, path))
            entry = {
                "resolution": resolution,
                "intrinsic_cv": intrinsic,
                "extrinsic_cv": extrinsic_cv_from_cam2world_gl(cam2world_gl),
                "cam2world_gl": cam2world_gl,
            }
            if name in WRIST_ARMS:
                arm = WRIST_ARMS[name]
                world_t_link = pose7_to_matrix(_prim_pose7(stage, ROBOT_ROOTS[arm] + FLANGE_SUFFIX))
                link_t_cam_cv = matmul4(invert_se3(world_t_link), cam2world_gl_to_cv(cam2world_gl))
                entry["mount"] = {
                    "type": "link",
                    "arm": arm,
                    "parent_link": "link6",
                    "link_T_cam_cv": link_t_cam_cv,
                }
            else:
                entry["mount"] = {"type": "static"}
            calibration[name] = entry
        return calibration

    def prepare(self, output):
        """Start Isaac Sim and return (spec, task, BuildContext) for run_episode."""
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
            sim = IsaacSimulator(
                spec.clock,
                output,
                physical_gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]),
                cameras=spec.config.get("cameras"),
                ffmpeg=spec.config.get("ffmpeg", "ffmpeg"),
                observe_wrist_cameras=True,
            )
        finally:
            sys.argv = argv
        self._sim = sim
        if materials is not None:
            write_json(output / "material-resolver.json", verify_native_mdl_search(materials))
        robot = X5Robot(
            rgb_reader=sim.rgb,
            usd_path=x5_path,
            rest=spec.config.get("robot_rest"),
            physics_hz=spec.clock.physics_hz,
        )
        if has_station:
            sim.open_stage(prepare_open_station(spec, assets, output))
        return spec, load_task(spec.task_id), BuildContext(sim, robot, assets, output)


def create(config):
    return IsaacBackend(**config)
