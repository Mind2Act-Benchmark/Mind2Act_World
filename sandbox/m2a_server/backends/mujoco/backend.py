"""Use Harbor's episode boundaries, budget, calibration conventions and official task scorer."""

from mind2act_eval import internal
from mind2act_eval.contracts import BuildContext
from mind2act_eval.robot import X5Robot
from mind2act_eval.runtime_release import validate_release_inputs
from mind2act_eval.tasks import TaskDefinition
from mind2act_eval.tasks.catalog import load_task
import numpy as np
from pxr import Usd, UsdGeom

from ...protocol import cam2world_gl_to_cv, extrinsic_cv_from_cam2world_gl, invert_se3, matmul4
from ..isaac import DEFAULT_CAMERA_PATHS, IsaacBackend, WRIST_ARMS
from .assets import checked_model
from .physics import Simulation, SIDES
from .scenes import BUILDERS


class Backend(IsaacBackend):
    def __init__(self, *, spec, asset_root, mjcf_dir, samples=4, threads=8):
        super().__init__(spec=spec, asset_root=asset_root)
        self.root = mjcf_dir
        self.samples, self.threads = int(samples), int(threads)
        if min(self.samples, self.threads) < 1:
            raise ValueError("Expected positive Cycles samples and CPU threads")

    def poses(self, _obs):
        d = self._sim.data

        def pose(part):
            result = {}
            for side in SIDES:
                body = d.body(side + "_" + part)
                result[side] = [*body.xpos.tolist(), *body.xquat.tolist()]
            return result

        return pose("base_link"), pose("link6")

    def camera_calibration(self, _obs=None):
        transforms = self._sim.transforms()
        result = dict(self.calibration)
        for camera, side in WRIST_ARMS.items():
            flange = transforms[self._sim.model.body(side + "_link6").id].tolist()
            world = self._wrist(camera, side, transforms)
            mount = dict(
                type="link",
                arm=side,
                parent_link="link6",
                link_T_cam_cv=matmul4(invert_se3(flange), cam2world_gl_to_cv(world)),
            )
            result[camera] = dict(
                self.calibration[camera],
                mount=mount,
                cam2world_gl=world,
                extrinsic_cv=extrinsic_cv_from_cam2world_gl(world),
            )
        return result

    def _wrist(self, camera, side, transforms):
        return (transforms[self._sim.model.body(side + "_camera").id] @ self.offsets[camera]).tolist()

    def prepare(self, output):
        spec = self.spec
        if spec.task_id not in BUILDERS or spec.variation.mode != "clean":
            raise ValueError(f"Unsupported MuJoCo task or variation: {spec.task_id}/{spec.variation.mode}")
        validate_release_inputs(spec, self.inputs)
        xml = checked_model(self.root, spec.instance_id, self.inputs.spec)
        assets = internal._episode_assets(spec, self.inputs)
        stage = Usd.Stage.Open(str(assets.resolve("station" if "station" in spec.assets else "scene")))
        stage.SetEditTarget(stage.GetSessionLayer())
        X5Robot(usd_path=assets.resolve("x5"), rest=spec.config["robot_rest"]).attach_cameras(stage)
        sim = self._sim = Simulation(xml, spec, stage)
        self.calibration = super().camera_calibration()
        self.offsets = {
            name: np.asarray(
                UsdGeom.Xformable(stage.GetPrimAtPath(DEFAULT_CAMERA_PATHS[name])).GetLocalTransformation()
            ).T
            for name in WRIST_ARMS
        }
        if set(self.calibration) != set(DEFAULT_CAMERA_PATHS):
            raise ValueError("Station is missing a camera")

        def build(request, ctx):
            from .render import Renderer

            scene = BUILDERS[request.task_id](request, ctx)
            try:
                sim.renderer = Renderer(sim, self.camera_calibration, self.samples, self.threads)
            except BaseException:
                scene.close()
                raise
            return scene

        task = TaskDefinition(spec.task_id, build, load_task(spec.task_id).scorer)
        return spec, task, BuildContext(sim, sim, assets, output)
